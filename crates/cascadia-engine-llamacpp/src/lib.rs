//! External llama.cpp engine — subprocess-backed.
//!
//! Cascadia's other engines load weights in-process. This one spawns a
//! `llama-server` child (GGUF, SYCL backend) and proxies its OpenAI API
//! through the [`Engine`] contract:
//!
//! - `Builder::load`   -> spawn child, poll `/health` until ready
//! - `Engine::submit`  -> queue the task
//! - `Engine::step`    -> drive one SSE completion stream, emit Chunks
//! - `Engine::cancel`  -> mark the active task dead; `close` kills the child
//!
//! Elastic posture (paper contract, obligations O1-O4):
//! `--elastic` on this engine maps to `GGML_STREAM_WEIGHTS=1` on the child —
//! device-side O1: weights are never resident on the GPU, they are pread from
//! the GGUF into a fixed slot pool per forward pass. This is NOT the
//! host-heap interposer (`cascadia-elastic`); that posture applies separately
//! when the parent is explicitly launched with the preload library. The
//! file-backed host pages and device streaming are independent mechanisms.
//!
//! Known bounds (measured 2026-10-03, experiments/2026-10-03-elasticity-matrix):
//! decode scales as ~8.1 GB/s / model_GB; KV is still reserved (O2 open);
//! fused ops and SYCL graphs are disabled while streaming; single-device.

pub mod gguf;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
use cascadia_metrics::{count_constraint_unenforced, UnenforcedReason};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, SamplingParams, ShardSpec,
    TaskId,
};
use futures::stream;

/// VRAM budget for `--elastic` partial weight streaming, mapped to the
/// child's `GGML_STREAM_VRAM_MB` env: `auto` = keep whatever fits resident,
/// a GiB number = that much resident weight budget, `0` = stream every
/// layer (the original all-or-nothing mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElasticVram {
    Auto,
    MiB(u64),
}

impl std::str::FromStr for ElasticVram {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let gib: f64 = raw.parse().map_err(|_| {
            format!("invalid --elastic-vram '{raw}' (expected 'auto' or a GiB number)")
        })?;
        if !gib.is_finite() || gib < 0.0 {
            return Err(format!(
                "invalid --elastic-vram '{raw}' (expected 'auto' or a GiB number)"
            ));
        }
        Ok(Self::MiB((gib * 1024.0).round() as u64))
    }
}

impl std::fmt::Display for ElasticVram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::MiB(v) => write!(f, "{v}"),
        }
    }
}

/// Configuration for the llama.cpp subprocess engine.
pub struct LlamaCppConfig {
    /// Path to a llama-server binary (a build with the stream-weights patch
    /// for elastic mode; a stock binary runs fine with elastic off).
    pub llama_bin: PathBuf,
    /// GGUF model file.
    pub model: PathBuf,
    /// SYCL device name passed to `--device` (e.g. "SYCL0", "SYCL1").
    pub device: String,
    /// Context size (-c).
    pub ctx: u32,
    /// GPU layers (-ngl). Default 99 = full offload.
    pub ngl: u32,
    /// Elastic posture: GGML_STREAM_WEIGHTS=1 on the child.
    pub elastic: bool,
    /// Resident-weight budget for elastic mode (GGML_STREAM_VRAM_MB).
    /// Only meaningful with `elastic`.
    pub elastic_vram: ElasticVram,
    /// Expected co-tenant count for elastic mode (GGML_STREAM_VRAM_SHARE):
    /// caps the child's automatic resident-weight budget at a 1/N share of
    /// the card. Only applies to `elastic_vram == Auto`; an explicit MiB
    /// budget or GGML_STREAM_RESIDENT_LAYERS wins on the child. This is a
    /// load-time cap, not a fairness guarantee: it does not account for
    /// KV, slot pools, expert caches, or already-running instances.
    pub elastic_share: Option<u32>,
    /// Experimental placement: layer tensors whose names match this regex
    /// live in the backend's pinned HOST buffer and the GPU computes on them
    /// in place (`-ot '<regex>=SYCL_Host'`, with mmap off so the loader
    /// honours the host buffer). Engine plumbing only — the
    /// `--llama-host-layers` flag and the llama.cpp host-buffer-compute
    /// patch it needs land with the stacked follow-up PR; a stock child
    /// ignores the override. On a discrete card this reads the overflow
    /// over the link every token with stable pointers (fused ops and
    /// graphs stay on) instead of streaming it through a staging copy;
    /// on a UMA iGPU it is slower than device placement and frees no
    /// device-pool memory.
    pub host_layers: Option<String>,
    /// Speculative decoding with the model's own MTP (nextn) head:
    /// `--spec-type draft-mtp` on the child. The target model verifies every
    /// drafted token, so one weight pass yields several tokens: this is the
    /// biggest decode lever when weights stream (each pass re-reads them).
    /// Needs a GGUF that carries nextn layers (e.g. Qwen3.8-27B).
    pub mtp: bool,
    /// Extra raw args appended verbatim to the server command line.
    pub extra_args: Vec<String>,
    /// Health deadline per load attempt. `None` = auto: 60 s + 8 s per GiB
    /// of model file (300 s when the file metadata is unreadable).
    pub load_timeout: Option<Duration>,
    /// Extra load attempts after the first fails (child exit or health
    /// timeout). xe copy-engine resets hang the load path intermittently;
    /// the next attempt on a fresh port nearly always succeeds. Default 1.
    pub load_retries: u32,
}

/// How long one `step()` waits for the child before handing the runtime
/// thread back with a progress marker.
const STEP_POLL: Duration = Duration::from_millis(50);
/// No chunk from the child for this long (wall clock since the last one, or
/// since the request started) fails the task.
const STALL_LIMIT: Duration = Duration::from_secs(300);
/// The request socket's read timeout. Longer than `STALL_LIMIT`, so a silent
/// child is always caught by `step()`'s stall check, which kills it: were the
/// reader's own timeout to fire first, it would end the task with a plain
/// "no response" and leave the wedged child to swallow the next task too.
const READ_TIMEOUT: Duration = Duration::from_secs(STALL_LIMIT.as_secs() + 60);

/// Tie the child's life to cascadia's: a cascadia that is SIGKILLed or
/// crashes must not leave a `llama-server` holding the model's VRAM and the
/// port (every later `--elastic-vram auto` load would then see less free
/// memory and silently keep fewer layers resident).
///
/// Linux: `PR_SET_PDEATHSIG` delivers SIGKILL when the *thread* that
/// spawned the child exits — not the process. Engine load/retry can run on
/// tokio blocking-pool threads that retire after seconds of idle, so a
/// naive pre_exec spawn would kill a healthy child whenever that caller
/// thread goes away. All Linux spawns therefore go through one
/// process-wide thread that never exits (`spawn_on_parent_thread`), making
/// the child's life track cascadia's own. Windows: a Job Object with
/// KILL_ON_JOB_CLOSE, closed by the OS with the last handle.
#[cfg(target_os = "linux")]
fn arm_death_guard(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: prctl is async-signal-safe and the closure touches no heap.
    // parent_pid is the process pid (same on every thread); the child
    // re-checks it post-fork because a subreaper (systemd --user) can
    // reparent us between fork and prctl — test `!=`, not `== 1`.
    let parent_pid = std::process::id() as i32;
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The parent may already have died between fork and prctl.
            if libc::getppid() != parent_pid {
                libc::_exit(1);
            }
            Ok(())
        });
    }
}

/// Spawn `cmd` on the process-wide spawner thread (see above). The thread
/// is created once and never exits: it is what makes PR_SET_PDEATHSIG mean
/// "when cascadia dies" instead of "when the calling thread dies".
#[cfg(target_os = "linux")]
fn spawn_on_parent_thread(cmd: Command) -> std::io::Result<Child> {
    use std::io::Error;
    use std::sync::mpsc::{channel, Sender};
    use std::sync::OnceLock;
    type Job = (Command, Sender<std::io::Result<Child>>);
    static TX: OnceLock<Sender<Job>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("llamacpp-child-spawner".into())
            .spawn(move || {
                while let Ok((mut cmd, reply)) = rx.recv() {
                    let r = cmd.spawn();
                    // caller went away; kill + reap the child, a bare kill
                    // would still leave a zombie
                    if let Err(std::sync::mpsc::SendError(Ok(mut c))) = reply.send(r) {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            })
            .expect("spawn llamacpp child spawner thread");
        tx
    });
    let (reply_tx, reply_rx) = channel();
    tx.send((cmd, reply_tx))
        .map_err(|_| Error::other("child spawner thread gone"))?;
    reply_rx
        .recv()
        .map_err(|_| Error::other("child spawner thread gone"))?
}

#[cfg(not(target_os = "linux"))]
fn arm_death_guard(_cmd: &mut Command) {
    // Windows ties the child to a kill-on-close Job Object after spawn
    // (ChildJob). Other unixes have no portable parent-death primitive, so
    // there is no guard there — warn once rather than orphan silently.
    #[cfg(not(windows))]
    {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "sycl-llama: no parent-death guard on this platform; a killed cascadia may orphan llama-server"
            );
        }
    }
}

/// Windows half of the death guard: the job the child is assigned to after
/// spawn. Keeping the handle in the engine ties the child's life to ours.
#[cfg(windows)]
struct ChildJob(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: a job object handle is a kernel object reference, valid from any
// thread; the engine moves it between runtime threads but never shares it.
#[cfg(windows)]
unsafe impl Send for ChildJob {}

#[cfg(windows)]
impl ChildJob {
    fn new_kill_on_close() -> Option<Self> {
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        // SAFETY: plain Win32 calls with a zeroed, correctly sized struct.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                windows_sys::Win32::Foundation::CloseHandle(job);
                return None;
            }
            Some(ChildJob(job))
        }
    }

    fn assign(&self, child: &Child) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        // SAFETY: both handles are live for the call.
        unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle() as _) != 0 }
    }
}

#[cfg(windows)]
impl Drop for ChildJob {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by CreateJobObjectW.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

/// Environment the host-side `--elastic` posture sets on cascadia itself
/// (#132) and must not reach the child: `llama-server` has its own device
/// side of the posture, its staging buffer must stay plain anonymous memory
/// (Level Zero cannot memcpy from file-mapped pages), and the interposer
/// would build a second retention pool in the child.
const HOST_ELASTIC_ENV: [&str; 6] = [
    "CASCADIA_ELASTIC_ACTIVE",
    "ELASTIC_ALLOW_TMPFS",
    "ELASTIC_DIR",
    "ELASTIC_MIN_MB",
    "ELASTIC_POOL_MB",
    "ELASTIC_SO_PATH",
];

/// Remove cascadia's interposer entries (`libcascadia_elastic.<pid>.so`,
/// written to TMPDIR by `cascadia_elastic::activate`) from an LD_PRELOAD
/// value; `None` when nothing else remains. glibc accepts both colons and
/// spaces as separators, so split on both — a space-joined list parsed as
/// one entry would match the filter and drop the user's own preloads too.
fn filter_ld_preload(v: &str) -> Option<String> {
    let kept: Vec<&str> = v
        .split([':', ' '])
        .filter(|e| {
            !e.is_empty()
                && !Path::new(e)
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("libcascadia_elastic."))
        })
        .collect();
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(":"))
    }
}

/// Scrub the child's environment: the host interposer's variables never
/// cross, and ambient `GGML_STREAM_WEIGHTS` / `GGML_STREAM_VRAM_MB` cannot
/// stream without `--elastic` (the engine sets both itself when it is on).
/// `GGML_STREAM_RESIDENT_LAYERS` is a documented child knob that overrides
/// the budget, so it passes through — with a warning when it will.
/// `elastic_share` is the `--elastic-share` value, if any: when it is set the
/// engine writes `GGML_STREAM_VRAM_SHARE` itself (after this scrub), so an
/// ambient value is overridden rather than merely warned about.
fn scrub_child_env(cmd: &mut Command, elastic: bool, elastic_share: Option<u32>) {
    for k in HOST_ELASTIC_ENV {
        cmd.env_remove(k);
    }
    // LD_PRELOAD: strip only cascadia's interposer entries (the private
    // libcascadia_elastic.<pid>.so activate() prepends); a user's own
    // preloads still reach the child, and the var drops only when nothing
    // remains.
    if let Some(v) = std::env::var_os("LD_PRELOAD") {
        match filter_ld_preload(&v.to_string_lossy()) {
            Some(kept) => {
                cmd.env("LD_PRELOAD", kept);
            }
            None => {
                cmd.env_remove("LD_PRELOAD");
            }
        }
    }
    if !elastic {
        cmd.env_remove("GGML_STREAM_WEIGHTS");
        cmd.env_remove("GGML_STREAM_VRAM_MB");
        cmd.env_remove("GGML_STREAM_RESIDENT_LAYERS");
        cmd.env_remove("GGML_STREAM_VRAM_SHARE");
        if std::env::var_os("GGML_STREAM_VRAM_SHARE").is_some() {
            tracing::warn!(
                "sycl-llama: GGML_STREAM_VRAM_SHARE is set but --elastic is off; dropping it from the child"
            );
        }
    } else {
        if let Ok(n) = std::env::var("GGML_STREAM_RESIDENT_LAYERS") {
            if !n.trim().is_empty() {
                tracing::warn!(
                    "sycl-llama: GGML_STREAM_RESIDENT_LAYERS={n} in the environment overrides --elastic-vram on the child"
                );
            }
        }
        // an ambient GGML_STREAM_VRAM_SHARE passes through like
        // RESIDENT_LAYERS does; --elastic-share overrides it when given, so
        // only warn when no explicit share will overwrite it
        if elastic_share.is_none()
            && std::env::var("GGML_STREAM_VRAM_SHARE").is_ok_and(|v| !v.trim().is_empty())
        {
            tracing::warn!(
                "sycl-llama: ambient GGML_STREAM_VRAM_SHARE reaches the child; --elastic-share sets it explicitly"
            );
        }
    }
}

/// Byte string whose presence in llama-server or libggml-base marks a build
/// with the weight-streaming patch (`GGML_STREAM_WEIGHTS` env gate).
const STREAM_MARKER: &[u8] = b"GGML_STREAM_WEIGHTS";

/// Marker for router-aware MoE expert streaming (0002 patch): MoE models
/// stream only the experts the router selects instead of every expert.
const EXPERT_MARKER: &[u8] = b"GGML_STREAM_EXPERT_CACHE_MB";

/// Resolve the llama-server binary.
///
/// Order: `--llama-bin` > `$CASCADIA_LLAMA_BIN` > `llama-server`
/// (`llama-server.exe` on Windows) found on `PATH`. An explicit path that
/// does not exist is an error, not a fall-through — a typo must not silently
/// pick up a different build.
pub fn resolve_llama_bin(
    flag: Option<&str>,
    env: Option<OsString>,
    path_var: Option<OsString>,
) -> Result<PathBuf, String> {
    if let Some(p) = flag {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return std::path::absolute(&pb)
                .map_err(|e| format!("--llama-bin {p}: cannot resolve absolute path: {e}"));
        }
        return Err(format!("--llama-bin {p}: no such file"));
    }
    if let Some(v) = env.filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(&v);
        if pb.is_file() {
            return std::path::absolute(&pb).map_err(|e| {
                format!(
                    "CASCADIA_LLAMA_BIN={}: cannot resolve absolute path: {e}",
                    pb.display()
                )
            });
        }
        return Err(format!("CASCADIA_LLAMA_BIN={}: no such file", pb.display()));
    }
    let name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    if let Some(paths) = path_var {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(name);
            if cand.is_file() {
                return std::path::absolute(&cand).map_err(|e| {
                    format!(
                        "PATH candidate {}: cannot resolve absolute path: {e}",
                        cand.display()
                    )
                });
            }
        }
    }
    Err(format!(
        "no llama-server binary found: pass --llama-bin <path>, set \
         CASCADIA_LLAMA_BIN, or put {name} on PATH; build one with \
         scripts/build-llama-stream.sh"
    ))
}

/// `-ot '<regex>=SYCL_Host' --load-mode none` for [`LlamaCppConfig::host_layers`],
/// or nothing. mmap must be off: with it on, the loader silently replaces a
/// host-buffer placement by the CPU buffer (llama-model-loader.cpp, "avoid
/// using a host buffer when using mmap") and the CPU backend computes the
/// layer. The regex is used as given; `=` and `,` are the override
/// syntax's separators, so they are rejected here rather than mis-parsed
/// by the child.
pub fn llama_host_layer_args(host_layers: Option<&str>) -> Vec<String> {
    match host_layers.map(str::trim).filter(|r| !r.is_empty()) {
        Some(re) if re.contains('=') || re.contains(',') => {
            eprintln!(
                "sycl-llama: --llama-host-layers {re:?} contains '=' or ',' (the -ot separators); ignored"
            );
            Vec::new()
        }
        // `--load-mode none` is what the deprecated `--no-mmap` maps to
        Some(re) => vec![
            "--load-mode".into(),
            "none".into(),
            "-ot".into(),
            format!("{re}=SYCL_Host"),
        ],
        None => Vec::new(),
    }
}

/// `--spec-type draft-mtp` for [`LlamaCppConfig::mtp`], or nothing. The
/// draft context runs against the same loaded weights, so no second model
/// is read. The target model decides every accepted token; its verification
/// runs as a small batch, so greedy text can differ from plain decoding at
/// near-ties (batched kernels round differently), as any batch-size change
/// does.
pub fn llama_spec_args(mtp: bool) -> Vec<String> {
    if mtp {
        vec!["--spec-type".into(), "draft-mtp".into()]
    } else {
        Vec::new()
    }
}

/// Map a cascadia `--device` value to llama.cpp `--device` args + the ngl
/// actually in force. `GPU` -> `SYCL0`, `GPU.N` -> `SYCLN`, `CPU` (any case)
/// -> `--device none` with ngl forced to 0; anything else (SYCL1, Vulkan0,
/// `SYCL0,SYCL1`, ...) passes verbatim.
pub fn llama_device_args(device: &str, ngl: u32) -> (Vec<String>, u32) {
    if device.eq_ignore_ascii_case("cpu") {
        return (vec!["--device".into(), "none".into()], 0);
    }
    let mapped = if device == "GPU" {
        Some("SYCL0".to_string())
    } else if let Some(idx) = device.strip_prefix("GPU.") {
        idx.parse::<u32>().ok().map(|n| format!("SYCL{n}"))
    } else {
        None
    };
    (
        vec!["--device".into(), mapped.unwrap_or_else(|| device.into())],
        ngl,
    )
}

/// Result of probing a llama-server build for weight-streaming support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamWeightsSupport {
    /// `GGML_STREAM_WEIGHTS` marker found in the binary or a libggml-base
    /// next to it — `--elastic` will do device-side streaming.
    Present,
    /// No libggml-base beside the binary and the binary lacks the marker —
    /// support could not be verified (static build? foreign layout?).
    Unknown,
}

/// Scan a file for a byte marker without reading it whole — the probe
/// targets are hundred-MB shared libraries. The tail of each block is
/// carried into the next scan window so a marker may straddle boundaries.
fn file_contains(path: &Path, needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let keep = needle.len() - 1;
    let mut buf = vec![0u8; keep + (1 << 20)];
    loop {
        let n = match f.read(&mut buf[keep..]) {
            Ok(0) | Err(_) => return false,
            Ok(n) => n,
        };
        let end = keep + n;
        if buf[..end].windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        buf.copy_within(end - keep..end, 0);
    }
}

/// Shared-library names that may carry the streaming markers beside the
/// binary, on any OS: Linux/macOS `libggml-{base,sycl}.*`, Windows
/// `ggml-{base,sycl}*.dll`.
fn is_ggml_stream_lib(name: &str) -> bool {
    name.starts_with("libggml-base")
        || name.starts_with("libggml-sycl")
        || ((name.starts_with("ggml-base") || name.starts_with("ggml-sycl"))
            && name.ends_with(".dll"))
}

/// Preflight: does this llama-server build understand GGML_STREAM_WEIGHTS?
/// Scans the binary itself plus `libggml-{base,sycl}*` / `ggml-*.dll` files
/// in the same directory (the env gate lives in libggml-base; distro builds
/// link it as a shared object).
///
/// - marker anywhere -> `Present`
/// - a ggml lib exists but nothing contains the marker -> `Err` (a stock
///   build: `--elastic` would silently not reduce VRAM)
/// - no ggml lib at all and the binary lacks the marker -> `Unknown`
///   (caller warns and continues)
pub fn probe_stream_weights(bin: &Path) -> Result<StreamWeightsSupport, String> {
    if file_contains(bin, STREAM_MARKER) {
        return Ok(StreamWeightsSupport::Present);
    }
    let dir = bin.parent().unwrap_or_else(|| Path::new("."));
    let mut found_lib = false;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if is_ggml_stream_lib(&name) {
                found_lib = true;
                if file_contains(&e.path(), STREAM_MARKER) {
                    return Ok(StreamWeightsSupport::Present);
                }
            }
        }
    }
    if found_lib {
        Err("this llama-server build has no weight-streaming support; \
             --elastic would not reduce VRAM. Build one with \
             scripts/build-llama-stream.sh (or drop --elastic)"
            .to_string())
    } else {
        Ok(StreamWeightsSupport::Unknown)
    }
}

/// Preflight: does this build also have router-aware MoE expert streaming
/// (the 0002 patch)? Purely informational — a 0001-only build still streams
/// correctly, it just reads every expert per token on MoE models.
pub fn probe_expert_streaming(bin: &Path) -> bool {
    if file_contains(bin, EXPERT_MARKER) {
        return true;
    }
    let dir = bin.parent().unwrap_or_else(|| Path::new("."));
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten().any(|e| {
                is_ggml_stream_lib(&e.file_name().to_string_lossy())
                    && file_contains(&e.path(), EXPERT_MARKER)
            })
        })
        .unwrap_or(false)
}

/// Auto load deadline: 60 s + 8 s per GiB of model file; 300 s when the
/// metadata is unreadable (a spawn error will surface the real cause).
fn auto_load_timeout(model: &Path) -> Duration {
    match std::fs::metadata(model) {
        Ok(m) => Duration::from_secs(60 + 8 * (m.len() >> 30)),
        Err(_) => Duration::from_secs(300),
    }
}

/// Minimal HTTP health probe — a GET /health against 127.0.0.1:port is a
/// success when the status line reads 200. Deliberately not reqwest: this
/// is called from `load()` on a tokio worker.
fn health_ok(port: u16) -> bool {
    let mut s = match TcpStream::connect(("127.0.0.1", port)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
    if s.write_all(b"GET /health HTTP/1.0\r\nHost: x\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 64];
    let n = s.read(&mut buf).unwrap_or(0);
    let status = String::from_utf8_lossy(&buf[..n]);
    status.starts_with("HTTP/1.1 200") || status.starts_with("HTTP/1.0 200")
}

/// Last lines of child stderr, kept for error messages. The forwarding
/// thread pushes every line; the engine reads it when a load attempt fails.
type StderrTail = Arc<Mutex<VecDeque<String>>>;

/// `stream-weights:` lines the patched child prints during load. Kept
/// separately from the stderr tail: the tail is only 40 lines, so an early
/// split line would scroll out before ready on chatty models.
type StreamLines = Arc<Mutex<Vec<String>>>;

/// llama-server arguments the engine owns: llama-server's parser is
/// last-wins, so a `--llama-args` token could silently rebind the host or
/// port the health checks never reach, or point at another model/device.
/// Each entry maps the reserved flag to the cascadia-side way to say it.
const RESERVED_LLAMA_ARGS: &[(&str, &str)] = &[
    ("-m", "the model comes from the positional MODEL argument"),
    (
        "--model",
        "the model comes from the positional MODEL argument",
    ),
    ("-mu", "the model comes from the positional MODEL argument"),
    (
        "--model-url",
        "the model comes from the positional MODEL argument",
    ),
    ("-hf", "the model comes from the positional MODEL argument"),
    ("-hfr", "the model comes from the positional MODEL argument"),
    (
        "--hf-repo",
        "the model comes from the positional MODEL argument",
    ),
    ("--host", "the engine binds 127.0.0.1 itself"),
    ("--port", "the engine picks a free loopback port itself"),
    ("--device", "use cascadia --device instead"),
    ("-dev", "use cascadia --device instead"),
    ("-ngl", "use --llama-ngl instead"),
    ("--gpu-layers", "use --llama-ngl instead"),
    ("--n-gpu-layers", "use --llama-ngl instead"),
    ("-c", "use --llama-ctx instead"),
    ("--ctx-size", "use --llama-ctx instead"),
];

/// Where llama-server puts a reply's reasoning, by its effective
/// `--reasoning-format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningPlacement {
    /// `auto` (the default) or `deepseek`: in `reasoning_content`, apart
    /// from the text the engine passes on.
    Separated,
    /// `none` or `deepseek-legacy` (or a value this engine does not know):
    /// `<think>…</think>` stays in the text.
    Inline,
}

/// The child's `--reasoning-format`, from `extra_args`
/// (`--reasoning-format X` or `--reasoning-format=X`, `_` for `-` as
/// llama-server allows; the last one wins),
/// else from its `LLAMA_ARG_THINK` environment value, else `auto`; and
/// where that puts the reasoning. Also returns a short note of where the
/// value came from, for the startup log.
pub fn reasoning_placement(
    extra_args: &[String],
    env_think: Option<&str>,
) -> (ReasoningPlacement, String) {
    const FLAG: &str = "--reasoning-format";
    let mut from_args: Option<String> = None;
    let mut it = extra_args.iter();
    while let Some(a) = it.next() {
        let a = long_flag(a);
        if a == FLAG {
            // a trailing flag with no value: llama-server would refuse it;
            // count it as unknown
            from_args = Some(it.next().cloned().unwrap_or_default());
        } else if let Some(v) = a.strip_prefix(FLAG).and_then(|r| r.strip_prefix('=')) {
            from_args = Some(v.to_string());
        }
    }
    let (value, from) = match (from_args.as_deref(), env_think) {
        (Some(v), _) => (v, "--llama-args"),
        (None, Some(v)) => (v, "LLAMA_ARG_THINK"),
        (None, None) => ("auto", "default"),
    };
    let placement = match value.trim() {
        "auto" | "deepseek" => ReasoningPlacement::Separated,
        _ => ReasoningPlacement::Inline,
    };
    (placement, format!("--reasoning-format {value:?} ({from})"))
}

/// Whether the child renders a chat template other than the GGUF's own:
/// `--chat-template` / `--chat-template-file` in `extra_args` (any spelling
/// llama-server accepts: `_` for `-`, with or without `=`), or their
/// environment values `LLAMA_ARG_CHAT_TEMPLATE` /
/// `LLAMA_ARG_CHAT_TEMPLATE_FILE` (llama.cpp `common/arg.cpp`). Returns
/// where the override comes from, for the startup log.
pub fn chat_template_override(
    extra_args: &[String],
    env: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    for a in extra_args {
        let flag = long_flag(a);
        let name = flag.split('=').next().unwrap_or_default();
        if matches!(name, "--chat-template" | "--chat-template-file") {
            return Some(format!("{name} in --llama-args"));
        }
    }
    ["LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE"]
        .into_iter()
        .find(|k| env(k).is_some())
        .map(|k| format!("{k} in the environment"))
}

/// A `--` flag as llama-server matches it: `_` read as `-` in its name
/// (llama.cpp `common/arg.cpp`), any `=value` kept as written. Other
/// tokens are returned as they are.
fn long_flag(arg: &str) -> String {
    match arg.strip_prefix("--") {
        Some(rest) => {
            let (name, value) = rest.split_at(rest.find('=').unwrap_or(rest.len()));
            format!("--{}{value}", name.replace('_', "-"))
        }
        None => arg.to_string(),
    }
}

/// Reject `extra_args` tokens that shadow engine-owned flags — a token equal
/// to a reserved flag or of the `<flag>=<value>` form.
pub fn validate_extra_args(extra_args: &[String], mtp: bool) -> Result<(), String> {
    for arg in extra_args {
        // llama-server rewrites '_' to '-' in long flags (`--ctx_size` is
        // `--ctx-size`), so compare in that form
        let norm = if arg.starts_with("--") {
            arg.replace('_', "-")
        } else {
            arg.clone()
        };
        for (reserved, hint) in RESERVED_LLAMA_ARGS {
            if norm == *reserved || norm.starts_with(&format!("{reserved}=")) {
                return Err(format!("--llama-args '{arg}' shadows '{reserved}': {hint}"));
            }
        }
        // llama-server appends every --spec-type value (it does not replace
        // the earlier one), so a raw spec type would run next to MTP
        if mtp && (norm == "--spec-type" || norm.starts_with("--spec-type=")) {
            return Err(format!(
                "--llama-args '{arg}' adds a speculative type next to --llama-mtp; \
                 llama-server would run both. Drop one of them"
            ));
        }
    }
    Ok(())
}

/// Whether llama-server runs without its jinja chat template: the engine
/// passes `--jinja`, and a later `--no-jinja` in `--llama-args` wins (the
/// last of the two applies).
pub fn llama_args_disable_jinja(extra_args: &[String]) -> bool {
    extra_args
        .iter()
        .rev()
        .map(|a| a.replace('_', "-"))
        .find(|a| a == "--jinja" || a == "--no-jinja")
        .is_some_and(|a| a == "--no-jinja")
}

/// Pick a free loopback port by binding :0 and dropping the listener.
fn pick_port() -> EngineResult<u16> {
    let l = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| EngineError::Backend(format!("port probe: {e}")))?;
    Ok(l.local_addr().unwrap().port())
}

/// A spawned llama-server child: the port it listens on, the drainer
/// thread consuming its stderr, and (Windows) the kill-on-close job.
/// Owns the process lifecycle — `kill` on drop. Shared by the builder's
/// first spawn and the engine's respawn after a mid-session crash.
struct SpawnedChild {
    port: u16,
    child: Child,
    stderr_drain: Option<std::thread::JoinHandle<()>>,
    /// Windows: the kill-on-close job the child is assigned to at spawn
    /// (see `ChildJob`). Held only so it closes, and kills the child, when
    /// this value drops.
    #[cfg(windows)]
    _job: Option<ChildJob>,
}

impl SpawnedChild {
    /// Spawn the llama-server child on a fresh loopback port. stderr is
    /// piped and a drainer thread forwards every line to our stderr while
    /// keeping the last 40 in `tail` for error messages — the drainer must
    /// run for the child's whole life or a full pipe would block the child.
    fn spawn(
        cfg: &LlamaCppConfig,
        tail: &StderrTail,
        slines: &StreamLines,
    ) -> Result<Self, String> {
        let port = pick_port().map_err(|e| e.to_string())?;
        let (dev_args, ngl) = llama_device_args(&cfg.device, cfg.ngl);
        let mut cmd = Command::new(&cfg.llama_bin);
        cmd.arg("-m")
            .arg(&cfg.model)
            .args(&dev_args)
            .arg("-ngl")
            .arg(ngl.to_string())
            .arg("-c")
            .arg(cfg.ctx.to_string())
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            // tool calls only render through the jinja chat template; a
            // --no-jinja in --llama-args still wins (last flag applies)
            .arg("--jinja")
            // the engine runs one task at a time; llama-server's default
            // (-1 = auto) opens 4 slots, and with --llama-mtp each slot's
            // draft state costs VRAM no request can use. --llama-args
            // "-np N" still wins (the last flag applies)
            .arg("--parallel")
            .arg("1")
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        scrub_child_env(&mut cmd, cfg.elastic, cfg.elastic_share);
        arm_death_guard(&mut cmd);
        if cfg.elastic {
            // Device-side O1: weights stay on disk, streamed per layer.
            cmd.env("GGML_STREAM_WEIGHTS", "1");
            cmd.env("GGML_STREAM_VRAM_MB", cfg.elastic_vram.to_string());
            // --elastic-share caps only the 'auto' budget; the child
            // applies it to nothing else (explicit MiB wins, and an
            // ambient share passes through untouched when no flag is set)
            if let Some(n) = cfg.elastic_share {
                if matches!(cfg.elastic_vram, ElasticVram::Auto) {
                    cmd.env("GGML_STREAM_VRAM_SHARE", n.to_string());
                } else {
                    tracing::warn!(
                        "sycl-llama: --elastic-share {n} ignored: it caps only the 'auto' VRAM budget"
                    );
                }
            }
        } else if cfg.elastic_share.is_some() {
            tracing::warn!("sycl-llama: --elastic-share has no effect without --elastic");
        }
        // Router-aware MoE streaming lives entirely in the child (0002
        // patch): selective expert loading is automatic when streaming; a
        // hot-expert cache is opt-in via env so --elastic-vram's
        // resident-layer semantics stay exact.
        if let Some(mb) = std::env::var("CASCADIA_EXPERT_CACHE_MB")
            .ok()
            .filter(|v| !v.is_empty())
        {
            cmd.env("GGML_STREAM_EXPERT_CACHE_MB", mb);
        }
        cmd.args(llama_spec_args(cfg.mtp));
        cmd.args(llama_host_layer_args(cfg.host_layers.as_deref()));
        for a in cfg.extra_args.iter().filter(|a| !a.is_empty()) {
            cmd.arg(a);
        }
        #[cfg(target_os = "linux")]
        let mut child =
            spawn_on_parent_thread(cmd).map_err(|e| format!("spawn llama-server: {e}"))?;
        #[cfg(not(target_os = "linux"))]
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn llama-server: {e}"))?;
        #[cfg(windows)]
        let job = match ChildJob::new_kill_on_close() {
            Some(job) if job.assign(&child) => Some(job),
            _ => {
                tracing::warn!(
                    "sycl-llama: could not tie llama-server to a job object; a killed cascadia may orphan it"
                );
                None
            }
        };
        tail.lock().unwrap().clear();
        slines.lock().unwrap().clear();
        let stderr_drain = child.stderr.take().map(|err| {
            let tail = tail.clone();
            let slines = slines.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    eprintln!("{line}");
                    if line.starts_with("stream-weights: warning:") {
                        tracing::warn!("llama-server: {line}");
                    } else if line.starts_with("stream-weights:") {
                        tracing::info!("llama-server: {line}");
                    }
                    if line.starts_with("stream-weights:") {
                        let mut s = slines.lock().unwrap();
                        if s.len() >= 8 {
                            s.remove(0);
                        }
                        s.push(line.clone());
                    }
                    let mut t = tail.lock().unwrap();
                    if t.len() >= 40 {
                        t.pop_front();
                    }
                    t.push_back(line);
                }
            })
        });
        Ok(Self {
            port,
            child,
            stderr_drain,
            #[cfg(windows)]
            _job: job,
        })
    }

    /// Poll `/health` until the server answers, the child exits, or the
    /// deadline hits. Raw TcpStream — this runs on a tokio worker where
    /// reqwest::blocking cannot (nested runtime panics); the SSE reader
    /// is a plain thread.
    fn wait_healthy(&mut self, timeout: Duration, abort: &AtomicBool) -> Result<(), String> {
        let port = self.port;
        let t0 = Instant::now();
        loop {
            if abort.load(Ordering::Relaxed) {
                return Err("llama-server load aborted (engine closed)".into());
            }
            if let Ok(Some(st)) = self.child.try_wait() {
                return Err(format!("llama-server exited during load: {st}"));
            }
            if health_ok(port) {
                return Ok(());
            }
            if t0.elapsed() > timeout {
                return Err(format!("llama-server health timeout ({timeout:?})"));
            }
            // 2 s between probes, in steps so an abort lands within 100 ms
            for _ in 0..20 {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    /// Kill + reap the child, then give the stderr drainer a short grace to
    /// reach EOF and flush the tail. A grandchild may still hold the pipe
    /// open, in which case the drainer is detached and keeps forwarding.
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(t) = self.stderr_drain.take() {
            for _ in 0..50 {
                if t.is_finished() {
                    let _ = t.join();
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    /// The child has exited (also reaps the zombie).
    fn exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }
}

impl Drop for SpawnedChild {
    fn drop(&mut self) {
        self.kill();
    }
}

/// The last `n` captured child stderr lines, joined.
fn tail_lines(tail: &StderrTail, n: usize) -> String {
    let t = tail.lock().unwrap();
    t.iter()
        .skip(t.len().saturating_sub(n))
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

/// Spawn + health-check with the retry policy shared by `load` and the
/// engine's crash respawn. xe copy-engine resets hang the load path
/// intermittently; the next attempt on a fresh port nearly always
/// succeeds. `load_retries` extra attempts follow the first failure
/// (child exit or health timeout). `abort` ends the attempt loop early; the
/// half-loaded child is killed by `SpawnedChild::drop`.
fn spawn_and_healthy(
    cfg: &LlamaCppConfig,
    tail: &StderrTail,
    slines: &StreamLines,
    abort: &AtomicBool,
) -> Result<SpawnedChild, String> {
    let timeout = cfg
        .load_timeout
        .unwrap_or_else(|| auto_load_timeout(&cfg.model));
    let attempts = 1 + cfg.load_retries;
    let mut last_err = String::new();
    for attempt in 1..=attempts {
        if abort.load(Ordering::Relaxed) {
            return Err("llama-server load aborted (engine closed)".into());
        }
        if attempt > 1 {
            tracing::warn!(
                attempt,
                "retrying llama-server load ({last_err}); intermittent load hangs \
                 correlate with xe copy-engine resets: check \
                 `dmesg | grep -i 'engine reset'`"
            );
            std::thread::sleep(Duration::from_secs(3));
        }
        match SpawnedChild::spawn(cfg, tail, slines)
            .and_then(|mut s| s.wait_healthy(timeout, abort).map(|()| s))
        {
            Ok(s) => {
                tracing::info!(port = s.port, "llama-server ready");
                return Ok(s);
            }
            Err(e) => {
                let tail = tail_lines(tail, 20);
                last_err = if tail.is_empty() {
                    e
                } else {
                    format!("{e}; child stderr (last lines): {tail}")
                };
            }
        }
    }
    Err(format!(
        "llama-server failed to load after {attempts} attempt(s): {last_err}"
    ))
}

/// Builder: spawns and readiness-checks the llama-server child.
pub struct LlamaCppBuilder {
    cfg: Arc<LlamaCppConfig>,
    spawned: Option<SpawnedChild>,
    stderr_tail: StderrTail,
    stream_lines: StreamLines,
}

impl LlamaCppBuilder {
    pub fn new(cfg: LlamaCppConfig) -> Self {
        Self {
            cfg: Arc::new(cfg),
            spawned: None,
            stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
            stream_lines: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

/// `stream-weights:` lines captured by the stderr drainer (split + warnings).
fn stream_lines(buf: &[String]) -> Vec<String> {
    buf.iter()
        .filter(|l| l.starts_with("stream-weights:"))
        .cloned()
        .collect()
}

#[async_trait]
impl Builder for LlamaCppBuilder {
    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        // Single-stage external server: no upstream/downstream peers.
        if peers.upstream.is_some() || peers.downstream.is_some() {
            return Err(EngineError::PeerRejected(
                "sycl-llama is single-stage; run with --total 1".into(),
            ));
        }
        Ok(())
    }

    async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
        if self.cfg.elastic && self.cfg.device.eq_ignore_ascii_case("cpu") {
            tracing::warn!(
                "sycl-llama --elastic on a CPU device: GGML_STREAM_WEIGHTS \
                 streams weights only on the device path — it does nothing \
                 for `--device none` (the host interposer still applies)"
            );
        }
        let spawned = spawn_and_healthy(
            &self.cfg,
            &self.stderr_tail,
            &self.stream_lines,
            &AtomicBool::new(false),
        )
        .map_err(EngineError::Backend)?;
        self.spawned = Some(spawned);

        let mut evs = vec![
            LoadProgress::message("llama-server spawned"),
            LoadProgress::message(if self.cfg.elastic {
                format!(
                    "elastic posture: GGML_STREAM_WEIGHTS=1, \
                     GGML_STREAM_VRAM_MB={}{} (device weight streaming)",
                    self.cfg.elastic_vram,
                    self.cfg
                        .elastic_share
                        .map(|n| format!(", GGML_STREAM_VRAM_SHARE={n}"))
                        .unwrap_or_default()
                )
            } else {
                "stock posture: weights resident".to_string()
            }),
        ];
        // Surface the child's own streaming split lines (warning + split).
        for line in stream_lines(&self.stream_lines.lock().unwrap()) {
            evs.push(LoadProgress::message(line));
        }
        evs.extend([
            LoadProgress::message("health OK — engine ready"),
            LoadProgress::ready(),
        ]);
        Ok(Box::pin(stream::iter(evs)))
    }

    fn build(mut self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        let spawned = self.spawned.take().ok_or(EngineError::NotLoaded)?;
        Ok(Box::new(LlamaCppEngine {
            base: format!("http://127.0.0.1:{}", spawned.port),
            cfg: self.cfg.clone(),
            proc: spawned,
            pending: Vec::new(),
            active: None,
            active_retry: None,
            rx: None,
            respawn: None,
            closing: Arc::new(AtomicBool::new(false)),
            last_chunk_at: Instant::now(),
            cancelled: Arc::new(AtomicBool::new(false)),
            socket: None,
        }))
    }

    fn close(&mut self) {
        // SpawnedChild::drop kills + reaps the child
        self.spawned = None;
    }
}

impl Drop for LlamaCppBuilder {
    fn drop(&mut self) {
        self.close();
    }
}

/// Live engine: one queued task at a time against the child server.
/// A blocking SSE reader thread converts the stream into Chunks; step()
/// drains whatever has arrived.
pub struct LlamaCppEngine {
    base: String,
    /// Kept so a crashed child can be respawned (see `start_respawn`).
    cfg: Arc<LlamaCppConfig>,
    proc: SpawnedChild,
    pending: Vec<GenerationTask>,
    active: Option<TaskId>,
    /// The request behind `active`, kept until its first child response so a
    /// request sent to a child that died just before pickup can be retried
    /// on the respawned child. Cleared once anything arrives from the child.
    active_retry: Option<GenerationTask>,
    rx: Option<Receiver<EngineResult<(TaskId, Chunk)>>>,
    /// A child reload running on a helper thread after a crash. The next
    /// queued task gets progress markers until it resolves.
    respawn: Option<Receiver<Result<SpawnedChild, String>>>,
    /// Set by `close()`: an in-flight respawn stops loading and its child
    /// is killed instead of running on after the engine is gone.
    closing: Arc<AtomicBool>,
    /// When the active task last produced a real chunk (or started): the
    /// 300 s stall limit is measured against this, not against one blocking
    /// receive, so `step()` can poll briefly and let the runtime thread go.
    last_chunk_at: Instant,
    cancelled: Arc<AtomicBool>,
    /// The active request's connection; see [`RequestSocket`].
    socket: Option<Arc<RequestSocket>>,
}

impl LlamaCppEngine {
    /// The child process has exited (also reaps the zombie).
    fn child_dead(&mut self) -> bool {
        self.proc.exited()
    }

    /// After a failed request: give a just-killed child a moment to become
    /// waitable, so a connect refused by a dying child is told apart from a
    /// failure of a live one.
    fn child_died_soon(&mut self) -> bool {
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            if self.proc.exited() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Put the unanswered active request back at the head of the queue and
    /// reload the child; the request waits on progress markers meanwhile.
    fn requeue_unstarted(&mut self) -> Vec<(TaskId, Chunk)> {
        let task = self.active_retry.take().expect("requeue without a request");
        let tid = task.task_id.clone();
        self.active = None;
        self.rx = None;
        if let Some(s) = self.socket.take() {
            s.close();
        }
        self.pending.insert(0, task);
        self.start_respawn();
        vec![(tid.clone(), Chunk::progress(tid))]
    }

    /// Reload the model into a fresh child on a helper thread — the load
    /// retry loop can take the full health timeout, far past what a
    /// runtime poll may block. `step()` polls the receiver and feeds the
    /// queued task progress markers meanwhile. The old child's drainer is
    /// detached: it exits on its own at the corpse's stderr EOF.
    fn start_respawn(&mut self) {
        self.proc.stderr_drain = None;
        let cfg = self.cfg.clone();
        let abort = self.closing.clone();
        let (tx, rx) = channel();
        self.respawn = Some(rx);
        std::thread::Builder::new()
            .name("llamacpp-respawn".into())
            .spawn(move || {
                let r = spawn_and_healthy(&cfg, &Default::default(), &Default::default(), &abort);
                let _ = tx.send(r);
            })
            .expect("spawn llamacpp respawn thread");
    }

    /// Start the SSE reader for `task` against the child's completion API.
    /// Raw TcpStream + manual chunked decode: reqwest::blocking cannot be
    /// trusted anywhere near a process that also runs a tokio runtime (its
    /// inner runtime panics on ambient-runtime detection).
    fn start_stream(&mut self, task: GenerationTask) {
        let tid = task.task_id.clone();
        let port: u16 = self
            .base
            .rsplit(':')
            .next()
            .and_then(|p| p.parse().ok())
            .unwrap_or(0);
        let cancelled = self.cancelled.clone();
        cancelled.store(false, Ordering::Relaxed);
        let (tx, rx) = channel();
        self.rx = Some(rx);
        self.last_chunk_at = Instant::now();

        // Structured chat turns go to the child's chat endpoint so
        // llama-server renders the model's own (GGUF) chat template.
        // Prompt-only tasks (the legacy /v1/completions path) keep the
        // completions endpoint with the pre-rendered prompt.
        let (endpoint, mut body) = if task.messages.is_empty() {
            let body = serde_json::json!({
                "prompt": task.prompt,
                "n_predict": task.max_tokens,
                "temperature": task.temperature,
                "stream": true,
                "stream_options": {"include_usage": true},
                // the running token count on every event (see SseState)
                "timings_per_token": true,
            });
            ("/v1/completions", body)
        } else {
            let messages: Vec<serde_json::Value> = task
                .messages
                .iter()
                .map(|m| {
                    let mut v = serde_json::json!({"role": m.role, "content": m.content});
                    // an assistant tool_call turn carries null content, not ""
                    if m.content.is_empty() && m.tool_calls.is_some() {
                        v["content"] = serde_json::Value::Null;
                    }
                    if let Some(calls) = &m.tool_calls {
                        v["tool_calls"] = calls.clone();
                    }
                    if let Some(id) = &m.tool_call_id {
                        v["tool_call_id"] = serde_json::json!(id);
                    }
                    if let Some(n) = &m.name {
                        v["name"] = serde_json::json!(n);
                    }
                    v
                })
                .collect();
            let mut body = serde_json::json!({
                "messages": messages,
                "max_tokens": task.max_tokens,
                "temperature": task.temperature,
                "stream": true,
                "stream_options": {"include_usage": true},
                // the running token count on every event (see SseState)
                "timings_per_token": true,
                // Relay the API-resolved thinking toggle to the child's own
                // template (Qwen-style templates read enable_thinking;
                // others ignore the unused kwarg).
                "chat_template_kwargs": {"enable_thinking": task.enable_thinking},
            });
            if let Some(tools) = &task.tools {
                body["tools"] = tools.clone();
            }
            // A json request with thinking off: llama-server's own grammar
            // for some templates (Gemma 4) allows a thought block before the
            // JSON whatever enable_thinking says, and a thought can run to
            // the token cap. A reasoning budget of 0 makes its sampler close
            // a thought block the moment one opens. A grammar dropped at
            // submit keeps it, as the resend without one does: thinking is
            // still off.
            if (task.grammar.is_some() || task.grammar_dropped.get()) && !task.enable_thinking {
                body["reasoning_budget_tokens"] = serde_json::json!(0);
            }
            // The schema is added after serialization (below), verbatim.
            if let Some(g) = &task.grammar {
                // priced at submit already
                if let Err(e) = parse_grammar_body(&g.body) {
                    let _ = tx.send(Err(e));
                    return;
                }
            }
            // tool_choice only means anything alongside tools, but it is
            // validated unconditionally: a named choice without tools is a
            // caller bug that must not pass silently, and string forms are
            // forwarded for the child to apply. The API already 400s a
            // malformed one; this guards other callers and fails the task
            // as a final error chunk, like a connect failure below.
            if let Err(e) = apply_tool_choice(&mut body, task.tool_choice.as_ref()) {
                let _ = tx.send(Err(EngineError::InvalidConfig(e)));
                return;
            }
            ("/v1/chat/completions", body)
        };
        // A temperature nobody set (a GGUF has no generation_config.json)
        // is left to llama-server's own default, not the OpenAI 1.
        if task.sampling.temperature_unset {
            if let Some(o) = body.as_object_mut() {
                o.remove("temperature");
            }
        }
        apply_sampling(&mut body, &task.sampling);
        let plain = body.to_string();
        // A best-effort constraint the child refuses is dropped: the reader
        // resends the request once without it (see below).
        let (body, mut fallback) = match (&task.grammar, task.messages.is_empty()) {
            (Some(g), false) => (
                with_response_format(plain.clone(), &sanitized_schema(&g.body)),
                g.best_effort.then_some(plain),
            ),
            _ => (plain, None),
        };
        let s = match connect_child(port) {
            Ok(s) => s,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        };
        let live = Arc::new(RequestSocket::new(s.try_clone().ok()));
        self.socket = Some(live.clone());
        let grammar_dropped = task.grammar_dropped.clone();

        std::thread::spawn(move || {
            let send = |r: EngineResult<(TaskId, Chunk)>| {
                let _ = tx.send(r);
            };
            let (mut s, mut body) = (s, body);
            let (mut reader, chunked) = loop {
                let req = format!(
                    "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    endpoint,
                    body.len(),
                    body
                );
                if s.write_all(req.as_bytes()).is_err() {
                    send(Err(EngineError::Backend("write request".into())));
                    return;
                }
                let mut reader = BufReader::new(s);
                let Some(head) = read_response_head(&mut reader) else {
                    send(Err(EngineError::Backend("no response".into())));
                    return;
                };
                if head.status.contains(" 200") {
                    break (reader, head.chunked);
                }
                let status = head.status;
                let code = status_code(&status);
                // Only a 4xx can be the request's fault; anything else is a
                // backend error.
                if !code.is_some_and(|c| (400..500).contains(&c)) {
                    send(Err(EngineError::Backend(format!("server {status}"))));
                    return;
                }
                let err = read_error_body(&mut reader, head.chunked, head.content_length);
                // A prompt over the child's window is the prompt's fault.
                if let Some(e) = child_over_window(&err) {
                    send(Err(e));
                    return;
                }
                // A 400, 413 or 422 means the child refused this request
                // itself (e.g. a schema its grammar converter rejects):
                // resending it fails the same way, so it reaches the client
                // as a 400 with the child's reason. Timeouts and rate limits
                // are not the request's fault and stay backend errors like a
                // 5xx. Any other 4xx (a 401, 403 or 404: an `--api-key` or
                // `--api-prefix` in the child's args) is how the node set the
                // child up, not the request: a node fault, as invalid
                // configuration.
                if !code.is_some_and(is_request_rejection) {
                    if code.is_some_and(|c| c == 408 || c == 429) {
                        send(Err(EngineError::Backend(format!("server {status}"))));
                    } else {
                        send(Err(child_setup_refusal(&status, &err)));
                    }
                    return;
                }
                let reason = child_error_message(err.as_bytes());
                // ...unless the refused part is a best-effort constraint:
                // then the request is resent once without it, before any
                // output, and answered unconstrained.
                if let Some(plain) = fallback.take().filter(|_| names_the_constraint(&reason)) {
                    let next = match connect_child(port) {
                        Ok(n) => n,
                        Err(e) => {
                            send(Err(e));
                            return;
                        }
                    };
                    // cancelled or aborted meanwhile: nothing to resend
                    if !live.replace(&next) {
                        let _ = next.shutdown(std::net::Shutdown::Both);
                        return;
                    }
                    // Counted once the resend is under way, so a request
                    // cancelled in between is not. A failed connect above
                    // requeues the task on a respawned child, which may
                    // count the same request again.
                    tracing::warn!(
                        task = %tid,
                        reason = UnenforcedReason::SchemaRejected.as_str(),
                        child_error = %reason.chars().take(ERROR_TEXT_CHARS).collect::<String>(),
                        "output constraint not enforced (llama-server refused the schema); answering unconstrained"
                    );
                    count_constraint_unenforced(UnenforcedReason::SchemaRejected);
                    grammar_dropped.set();
                    (s, body) = (next, plain);
                    continue;
                }
                let reason = format!("llama-server rejected the request: {reason}");
                send(Ok((tid.clone(), Chunk::rejected(tid.clone(), reason))));
                return;
            };
            // Body is one byte stream of SSE `data: ...` lines, possibly
            // chunk-framed. Read chunk sizes as hex when chunked.
            let mut st = SseState::default();
            // byte buffer, decoded per complete line: a chunk boundary can
            // split a UTF-8 multibyte character, so never convert per chunk
            let mut leftover = Vec::<u8>::new();
            'body: loop {
                if cancelled.load(Ordering::Relaxed) {
                    return;
                }
                let mut line = String::new();
                if chunked {
                    // read until CRLF-terminated hex size line
                    let mut sz = String::new();
                    if reader.read_line(&mut sz).unwrap_or(0) == 0 {
                        break 'body;
                    }
                    let n = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
                    if n == 0 {
                        break 'body; // terminal chunk
                    }
                    let mut buf = vec![0u8; n];
                    if reader.read_exact(&mut buf).is_err() {
                        break 'body;
                    }
                    leftover.extend_from_slice(&buf);
                    // swallow the chunk's trailing CRLF
                    let mut crlf = [0u8; 2];
                    let _ = reader.read_exact(&mut crlf);
                    // '\n' (0x0A) never occurs inside a UTF-8 multibyte
                    // sequence, so byte-splitting on it is boundary-safe
                    while let Some(idx) = leftover.iter().position(|&b| b == b'\n') {
                        line = String::from_utf8_lossy(&leftover[..idx])
                            .trim_end()
                            .to_string();
                        leftover.drain(..idx + 1);
                        if !handle_sse_line(&line, &tid, &mut st, &send) {
                            return;
                        }
                    }
                    continue;
                }
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break 'body;
                }
                if !handle_sse_line(&line, &tid, &mut st, &send) {
                    return;
                }
            }
            // Clean EOF without a [DONE] line: deliver a pending final so
            // finish_reason/usage still reach the caller.
            if !st.sent_final && st.finish_reason.is_some() {
                let c = st.final_chunk(&tid);
                send(Ok((tid.clone(), c)));
            }
            // Cut off before its finish_reason: there is no final chunk, so
            // any assembled calls go out alone, ahead of the stream error.
            for block in st.tool_call_blocks() {
                let n = st.take_uncounted();
                send(Ok((
                    tid.clone(),
                    Chunk::token(tid.clone(), st.token_id, block).with_n_tokens(n),
                )));
            }
        });
    }
}

/// Most of a child's error body that is read; llama-server's are one short
/// JSON object.
const MAX_CHILD_ERROR_BODY: usize = 64 * 1024;

/// Read a (non-SSE) error reply's body, framed by `Content-Length` or
/// chunked encoding, up to [`MAX_CHILD_ERROR_BODY`]. Best effort: a short or
/// broken body yields what arrived.
fn read_error_body(
    reader: &mut impl BufRead,
    chunked: bool,
    content_length: Option<usize>,
) -> String {
    let mut body = Vec::new();
    if chunked {
        loop {
            let mut sz = String::new();
            if reader.read_line(&mut sz).unwrap_or(0) == 0 {
                break;
            }
            let n = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
            if n == 0 || body.len() + n > MAX_CHILD_ERROR_BODY {
                break;
            }
            let mut buf = vec![0u8; n];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            body.extend_from_slice(&buf);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(n) = content_length {
        let mut buf = vec![0u8; n.min(MAX_CHILD_ERROR_BODY)];
        if reader.read_exact(&mut buf).is_ok() {
            body = buf;
        }
    }
    String::from_utf8_lossy(&body).into_owned()
}

/// The engine error for llama-server's over-window refusal, from its 4xx JSON
/// error body (`{"error": {"type", "message", ...}}`): typed
/// `exceed_context_size_error`, or, from older builds that send it untyped,
/// any message saying the request "exceeds the available context size". It is
/// the prompt's fault, worded so the API reads the counts ("prompt is M
/// tokens; the model's window is N"). `None` for any other body: that refusal
/// is a request the child rejected, which goes out as a refused request with
/// the child's own message ([`child_error_message`]).
/// Streamed, the API sends the over-window refusal as an
/// `invalid_request_error` / `context_length_exceeded` error event; a
/// non-streamed request answers 503 for now, as every engine chunk error does
/// there (cascadia-api's non-streamed chunk-error branch); the typed 400
/// for that case is not done yet.
fn child_over_window(body: &str) -> Option<EngineError> {
    let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
    let err = v.get("error").filter(|e| e.is_object()).unwrap_or(&v);
    let message = err.get("message").and_then(|m| m.as_str());
    let over_window = err.get("type").and_then(|t| t.as_str()) == Some("exceed_context_size_error")
        || message.is_some_and(|m| {
            m.to_ascii_lowercase()
                .contains("exceeds the available context size")
        });
    if !over_window {
        return None;
    }
    let count = |k: &str| err.get(k).and_then(|n| n.as_u64());
    Some(EngineError::PromptTooLong(
        match (count("n_prompt_tokens"), count("n_ctx")) {
            (Some(m), Some(n)) => format!("prompt is {m} tokens; the model's window is {n}"),
            (Some(m), None) => format!("prompt is {m} tokens; it exceeds the model's window"),
            (None, Some(n)) => {
                format!("the prompt exceeds the model's window; the model's window is {n}")
            }
            (None, None) => "the prompt exceeds the model's window".to_string(),
        },
    ))
}

/// Forward the non-default sampling knobs into a request body. Omitted
/// fields let llama-server apply its own defaults (identical for these
/// keys, but keeps the wire clean for fields the child may treat
/// differently when present).
fn apply_sampling(body: &mut serde_json::Value, sp: &SamplingParams) {
    let d = SamplingParams::default();
    let Some(o) = body.as_object_mut() else {
        return;
    };
    if sp.top_p != d.top_p {
        o.insert("top_p".into(), sp.top_p.into());
    }
    if sp.top_k != d.top_k {
        o.insert("top_k".into(), sp.top_k.into());
    }
    if sp.frequency_penalty != d.frequency_penalty {
        o.insert("frequency_penalty".into(), sp.frequency_penalty.into());
    }
    if sp.presence_penalty != d.presence_penalty {
        o.insert("presence_penalty".into(), sp.presence_penalty.into());
    }
    if let Some(seed) = sp.seed {
        o.insert("seed".into(), seed.into());
    }
    if !sp.stop.is_empty() {
        o.insert("stop".into(), sp.stop.clone().into());
    }
}

/// The most characters of a non-JSON error body quoted to the client.
const ERROR_TEXT_CHARS: usize = 300;

/// The active request's connection to the child, shared with its reader
/// thread. A reader that resends the request on a new connection registers
/// it here, so cancel and abort shut down whichever connection is live.
struct RequestSocket(Mutex<(bool, Option<TcpStream>)>);

impl RequestSocket {
    fn new(s: Option<TcpStream>) -> Self {
        Self(Mutex::new((false, s)))
    }

    /// Shut the live connection down (waking its reader); later
    /// [`replace`](Self::replace) calls are refused.
    fn close(&self) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = true;
        if let Some(s) = g.1.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Make `s` the live connection; false once closed.
    fn replace(&self, s: &TcpStream) -> bool {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 {
            return false;
        }
        g.1 = s.try_clone().ok();
        true
    }
}

/// A connection to the child's HTTP port, with the reader's
/// [`READ_TIMEOUT`] (longer than the stall limit, so `step()` decides).
fn connect_child(port: u16) -> EngineResult<TcpStream> {
    let s = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| EngineError::Backend(format!("connect: {e}")))?;
    let _ = s.set_read_timeout(Some(READ_TIMEOUT));
    Ok(s)
}

/// What the reader needs from a response's head.
struct ResponseHead {
    /// The status line, trimmed.
    status: String,
    chunked: bool,
    content_length: Option<usize>,
}

/// Read a response's status line and headers, up to the blank line; `None`
/// when the connection ends first.
fn read_response_head(r: &mut impl BufRead) -> Option<ResponseHead> {
    let mut head = ResponseHead {
        status: String::new(),
        chunked: false,
        content_length: None,
    };
    loop {
        let mut line = String::new();
        if r.read_line(&mut line).unwrap_or(0) == 0 {
            return None;
        }
        if head.status.is_empty() {
            head.status = line.trim().to_string();
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("transfer-encoding:") && lower.contains("chunked") {
            head.chunked = true;
        }
        if let Some(v) = lower.strip_prefix("content-length:") {
            head.content_length = v.trim().parse::<usize>().ok();
        }
        if line == "\r\n" {
            return Some(head);
        }
    }
}

/// Whether a child's error message is about the output constraint:
/// llama-server names the grammar or the schema when it refuses one
/// ("failed to parse grammar", "JSON schema conversion failed"), or fails to
/// build the samplers, which a request's grammar is part of ("Failed to
/// initialize samplers"). Case-insensitive. Its tools and messages parse
/// errors are never a constraint refusal, and they echo the request
/// ("...; tools = [...]"), whose own schemas may say "schema": only the
/// text before such an echo is read.
fn names_the_constraint(message: &str) -> bool {
    let text = message.to_lowercase();
    if text.starts_with("failed to parse tools") || text.starts_with("failed to parse messages") {
        return false;
    }
    let text = ["; tools =", "; messages ="]
        .iter()
        .filter_map(|echo| text.find(echo))
        .min()
        .map_or(text.as_str(), |at| &text[..at]);
    ["grammar", "schema", "failed to initialize samplers"]
        .iter()
        .any(|k| text.contains(k))
}

/// The numeric code of an HTTP status line (`HTTP/1.1 400 Bad Request`).
fn status_code(status_line: &str) -> Option<u16> {
    status_line.split_whitespace().nth(1)?.parse().ok()
}

/// A client-fault 4xx: the child refused the request as such. llama-server
/// answers a bad schema, grammar or `tool_choice` 400 (its
/// `invalid_request_error`), and its HTTP layer an oversize body 413; a 422
/// is a body the server understood and refused. Other 4xx are not the
/// request's fault: 401, 403 and 404 come from the child's setup
/// ([`child_setup_refusal`]), 408 and 429 stay backend errors.
fn is_request_rejection(code: u16) -> bool {
    matches!(code, 400 | 413 | 422)
}

/// A 4xx that says how the child was set up rather than what was asked
/// (an `--api-key` gives 401, an `--api-prefix` 404): invalid configuration
/// with the child's own message, which the API answers 503 (`server_error`
/// on a stream).
fn child_setup_refusal(status: &str, body: &str) -> EngineError {
    let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
    let err = v.get("error").filter(|e| e.is_object()).unwrap_or(&v);
    let message = err
        .get("message")
        .and_then(|m| m.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("llama-server refused the request: {status}"));
    EngineError::InvalidConfig(message)
}

/// The reason in a child's error body: `error.message` when the body is
/// llama-server's JSON error, else the start of the body as text.
fn child_error_message(body: &[u8]) -> String {
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) {
        if let Some(m) = v.pointer("/error/message").and_then(|m| m.as_str()) {
            return m.to_string();
        }
    }
    String::from_utf8_lossy(body)
        .trim()
        .chars()
        .take(ERROR_TEXT_CHARS)
        .collect()
}

/// Refuse a grammar body that is not JSON: it is spliced into the request
/// text as is (see [`with_response_format`]). Submit also prices the
/// parsed schema: llama-server's converter has no time limit and runs
/// inside the request (see [`cascadia_grammar::llama_grammar_cost`]).
fn parse_grammar_body(body: &str) -> EngineResult<serde_json::Value> {
    serde_json::from_str::<serde_json::Value>(body)
        .map_err(|e| EngineError::InvalidConfig(format!("response_format json_schema: {e}")))
}

/// Drops `task`'s best-effort grammar as too complex for llama-server,
/// logging (at warn the first time for this reason's policy) and counting
/// it; the drop is recorded on the task for its final chunk.
fn drop_too_complex_grammar(task: &mut GenerationTask) {
    if !task.drop_best_effort_grammar() {
        return;
    }
    let reason = UnenforcedReason::TooComplex;
    if cascadia_metrics::unenforced_warns(reason) {
        tracing::warn!(
            task = %task.task_id,
            reason = reason.as_str(),
            "output constraint not enforced (llama-server would take too long to build its grammar); answering unconstrained"
        );
    } else {
        tracing::debug!(
            task = %task.task_id,
            reason = reason.as_str(),
            "output constraint not enforced (llama-server would take too long to build its grammar); answering unconstrained"
        );
    }
    count_constraint_unenforced(reason);
}

/// Refuse `tools` llama-server would take too long to build its tool-call
/// grammar from: it builds one from every forwarded tool's `parameters`
/// under any tool_choice (a lazy grammar), with the same converter and no
/// time limit (see [`cascadia_grammar::llama_grammar_cost`]). Only the tools
/// [`apply_tool_choice`] forwards are priced: none under `"none"`, the named
/// one under a named choice. Their costs are summed and the sum returned;
/// the error names the costliest by its index in `tools`.
fn check_tools_cost(
    tools: &serde_json::Value,
    choice: Option<&serde_json::Value>,
) -> EngineResult<u64> {
    let Some(list) = tools.as_array() else {
        return Ok(0);
    };
    let named = match choice {
        Some(serde_json::Value::String(s)) if s == "none" => return Ok(0),
        Some(c) => c
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str()),
        None => None,
    };
    let name_of = |t: &serde_json::Value| {
        t.get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .map(str::to_owned)
    };
    let mut total = 0u64;
    let mut costliest: Option<(usize, u64)> = None;
    for (i, t) in list.iter().enumerate() {
        if named.is_some() && name_of(t).as_deref() != named {
            continue;
        }
        let Some(params) = t.get("function").and_then(|f| f.get("parameters")) else {
            continue;
        };
        let cost = cascadia_grammar::llama_grammar_cost(params);
        total = total.saturating_add(cost);
        if costliest.is_none_or(|(_, c)| cost > c) {
            costliest = Some((i, cost));
        }
    }
    let max = cascadia_grammar::MAX_LLAMA_GRAMMAR_COST;
    let Some((i, cost)) = costliest.filter(|_| total > max) else {
        return Ok(total);
    };
    let name = name_of(&list[i]).unwrap_or_default();
    // the costliest alone over the limit: its own message says where
    let why = (cost > max)
        .then(|| {
            list[i]["function"]
                .get("parameters")
                .and_then(cascadia_grammar::llama_grammar_cost_error)
        })
        .flatten()
        .map(|m| format!(": {m}"))
        .unwrap_or_default();
    Err(EngineError::InvalidConfig(format!(
        "tools: llama-server would take too long to build a grammar from the tools' \
         parameters: their cost is over the limit of {max}; the costliest is tools[{i}] \
         ({name}){why}"
    )))
}

/// The `response_format` schema `body` as llama-server is sent it: every
/// `$ref` replaced by its target, a cycle by a ref to a hoisted copy (not
/// allowed when llama-server runs without `--jinja`), charging the request's
/// `budget`. Decided on the parsed value: a schema without a `$ref` key is
/// sent as the client wrote it.
fn inlined_schema(
    body: &str,
    no_jinja: bool,
    budget: &mut cascadia_grammar::Budget,
) -> EngineResult<String> {
    let schema = serde_json::from_str::<serde_json::Value>(body)
        .map_err(|e| EngineError::InvalidConfig(format!("response_format json_schema: {e}")))?;
    if !cascadia_grammar::has_ref(&schema) {
        return Ok(body.to_owned());
    }
    cascadia_grammar::inline_refs_with(&schema, "", !no_jinja, budget)
        .map(|i| i.schema.to_string())
        .map_err(|e| EngineError::InvalidConfig(format!("response_format json_schema: {e}")))
}

/// The tool-call grammar `body` (best-effort) as llama-server is sent it.
/// On sycl-llama the API builds it from the tools' `parameters` inlined as
/// [`inline_tool_parameters`] inlines them, so its only refs point at their
/// hoisted copies, under the names and with the targets the tools are sent
/// with: it is sent as built. A client ref in it is inlined as in a
/// `response_format` schema; what can't be is the error, for the caller to
/// drop the grammar rather than refuse the task.
fn call_grammar_body(
    body: &str,
    no_jinja: bool,
    budget: &mut cascadia_grammar::Budget,
) -> Result<String, cascadia_grammar::InlineError> {
    // Not JSON: `parse_grammar_body` refuses it.
    let Ok(schema) = serde_json::from_str::<serde_json::Value>(body) else {
        return Ok(body.to_owned());
    };
    if only_hoisted_copy_refs(&schema) {
        return Ok(body.to_owned());
    }
    cascadia_grammar::inline_refs_with(&schema, "", !no_jinja, budget).map(|i| i.schema.to_string())
}

/// Whether every `$ref` in `schema` (none at all included) points at a
/// hoisted copy in its root `$defs` (`#/$defs/__cascadia_...`).
fn only_hoisted_copy_refs(schema: &serde_json::Value) -> bool {
    let mut stack = vec![schema];
    while let Some(v) = stack.pop() {
        match v {
            serde_json::Value::Object(o) => {
                if let Some(r) = o.get("$ref") {
                    let copy = r
                        .as_str()
                        .and_then(|r| r.strip_prefix("#/$defs/"))
                        .filter(|name| name.starts_with(cascadia_grammar::RESERVED_PREFIX))
                        .and_then(|name| schema.get("$defs").and_then(|d| d.get(name)));
                    if copy.is_none() {
                        return false;
                    }
                }
                stack.extend(o.values());
            }
            serde_json::Value::Array(a) => stack.extend(a),
            _ => {}
        }
    }
    true
}

/// Drops `task`'s best-effort grammar that can't be sent inlined (`e`),
/// logging and counting it (`too_complex` over the inlining limits,
/// `unsupported_ref` otherwise); the drop is recorded on the task.
fn drop_uninlinable_grammar(task: &mut GenerationTask, e: &cascadia_grammar::InlineError) {
    if !task.drop_best_effort_grammar() {
        return;
    }
    let reason = match e {
        cascadia_grammar::InlineError::TooBig | cascadia_grammar::InlineError::TooDeep => {
            UnenforcedReason::TooComplex
        }
        _ => UnenforcedReason::UnsupportedRef,
    };
    tracing::warn!(
        task = %task.task_id,
        reason = reason.as_str(),
        error = %e,
        "output constraint not enforced (its refs can't be inlined for llama-server); answering unconstrained"
    );
    count_constraint_unenforced(reason);
}

/// Each tool's `parameters` in `tools` (OpenAI wire form) that llama-server
/// receives under `tool_choice`, with its `$ref`s inlined like a
/// `response_format` schema's, charging the same `budget`;
/// tool `i`'s hoisted copies are named apart from the others' (llama-server
/// reads all of them into one table of refs). A tool without a `$ref` is
/// left exactly as it is (the chat template shows it to the model).
/// [`check_tools_cost`] then prices what is sent.
fn inline_tool_parameters(
    tools: &mut serde_json::Value,
    tool_choice: Option<&serde_json::Value>,
    no_jinja: bool,
    budget: &mut cascadia_grammar::Budget,
) -> EngineResult<()> {
    let Some(tools) = tools.as_array_mut() else {
        return Ok(());
    };
    // Only the tools `apply_tool_choice` leaves are sent.
    for i in cascadia_grammar::tools_llama_server_receives(tools, tool_choice) {
        let Some(params) = tools[i].pointer_mut("/function/parameters") else {
            continue;
        };
        let refused =
            |e: String| EngineError::InvalidConfig(format!("tools[{i}].function.parameters: {e}"));
        if cascadia_grammar::has_ref(params) {
            let inlined =
                cascadia_grammar::inline_refs_with(params, &format!("t{i}"), !no_jinja, budget)
                    .map_err(|e| refused(e.to_string()))?;
            *params = inlined.schema;
        }
    }
    Ok(())
}

/// `schema` without the `pattern`s and `patternProperties` keys the regex
/// engine can't parse (look-around, ...), which llama-server's grammar
/// converter rejects with a 400; the llguidance engines drop the same ones.
/// Logs one warning naming what was dropped. A schema with nothing to drop
/// is returned verbatim; otherwise it is re-serialized, keeping its key order
/// (serde_json's `preserve_order`).
fn sanitized_schema(schema: &str) -> std::borrow::Cow<'_, str> {
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(schema) else {
        return schema.into();
    };
    let dropped = cascadia_grammar::drop_unparseable_patterns(&mut value);
    if dropped.is_empty() {
        return schema.into();
    }
    tracing::warn!(
        dropped = ?dropped,
        "response_format pattern not enforced (the regex engine can't parse it)"
    );
    value.to_string().into()
}

/// The serialized request `body` (a JSON object without `response_format`)
/// with a `json_schema` `response_format` whose schema is `schema`, inserted
/// verbatim. llama-server's grammar emits object properties in schema
/// order, so the client's order must survive. The API has already
/// validated and capped the schema; the child compiles it to its own
/// grammar.
fn with_response_format(mut body: String, schema: &str) -> String {
    debug_assert!(body.ends_with('}'), "{body}");
    body.pop();
    if !body.ends_with('{') {
        body.push(',');
    }
    body.push_str(
        r#""response_format":{"type":"json_schema","json_schema":{"name":"response","schema":"#,
    );
    body.push_str(schema);
    body.push_str("}}}");
    body
}

/// Translate an OpenAI `tool_choice` into the form llama-server parses.
///
/// llama-server understands only the string forms `"auto"`, `"none"` and
/// `"required"`; a JSON object silently degrades to `"auto"`, so a caller
/// asking for one specific function would instead let the model call any
/// tool. A named choice is therefore narrowed to that single entry of
/// `body["tools"]` plus `"required"`. `"none"` drops `tools` altogether:
/// llama-server still renders them into the prompt under `"none"`, and the
/// model then writes a call as plain text (measured on Qwen2.5-1.5B), so
/// the only reliable "no tools" is a prompt without them (vLLM does the
/// same). `None` leaves `body` untouched (the child's own default is
/// `"auto"`). An unknown string or malformed object is an error, never a
/// silent pass-through. Call only when tools were sent.
fn apply_tool_choice(
    body: &mut serde_json::Value,
    choice: Option<&serde_json::Value>,
) -> Result<(), String> {
    let Some(choice) = choice else {
        return Ok(());
    };
    match choice {
        serde_json::Value::String(s) => match s.as_str() {
            "none" => {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("tools");
                }
                Ok(())
            }
            "auto" | "required" => {
                body["tool_choice"] = serde_json::json!(s);
                Ok(())
            }
            other => Err(format!(
                "tool_choice string '{other}' is not one of \"auto\", \"none\", \"required\""
            )),
        },
        serde_json::Value::Object(_) => {
            let name = choice
                .get("type")
                .and_then(|t| t.as_str())
                .filter(|t| *t == "function")
                .and_then(|_| choice.get("function"))
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    format!(
                        "tool_choice object {choice} is not the OpenAI \
                         {{\"type\":\"function\",\"function\":{{\"name\":N}}}} form"
                    )
                })?;
            let tools = body
                .get("tools")
                .and_then(|t| t.as_array())
                .ok_or_else(|| {
                    format!("tool_choice names function '{name}' but no tools were sent")
                })?;
            let kept: Vec<serde_json::Value> = tools
                .iter()
                .filter(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        == Some(name)
                })
                .cloned()
                .collect();
            if kept.is_empty() {
                return Err(format!(
                    "tool_choice names function '{name}', which is not in tools"
                ));
            }
            body["tools"] = serde_json::Value::Array(kept);
            body["tool_choice"] = serde_json::json!("required");
            Ok(())
        }
        other => Err(format!(
            "tool_choice {other} is not a string or an OpenAI function object"
        )),
    }
}

/// Per-stream SSE parsing state. The finish chunk is delayed until
/// `[DONE]` so the trailing `usage` object (stream_options) and the
/// finish_reason both land on the final Chunk the API reads.
#[derive(Default)]
struct SseState {
    token_id: i64,
    finish_reason: Option<FinishReason>,
    prompt_tokens: Option<u32>,
    /// The prompt from `timings`: `prompt_n` + `cache_n`, the whole prompt
    /// even on a prompt-cache hit. Stands in until a `usage` chunk arrives.
    timings_prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    predicted_tokens: Option<u32>,
    sent_final: bool,
    /// The highest `timings.predicted_n` seen: llama-server's running count
    /// of generated tokens, on every event's last delta when the request
    /// sets `timings_per_token` (it sends one partial result per token, but
    /// a partial becomes zero or more SSE events, so events are not tokens).
    predicted_seen: u32,
    /// Tokens `predicted_n` has counted that no emitted chunk carries yet
    /// (reasoning events, and tool-call pieces of a call that is collected,
    /// which emit no token chunk); the next token chunk carries them.
    /// Without timings it stays 0: no count is invented.
    uncounted: u32,
    /// Whether a token chunk has carried the prompt count yet.
    prompt_reported: bool,
    /// OpenAI `delta.tool_calls` fragments of the calls not streamed (yet),
    /// by call index.
    tool_calls: std::collections::BTreeMap<u64, ToolCallParts>,
    /// The call whose arguments are going out as text as they arrive: its
    /// index and its arguments so far.
    open_call: Option<(u64, String)>,
    /// Indexes of the calls streamed, open or closed. A later piece for a
    /// closed one is collected on its own, never written into another call.
    streamed: std::collections::BTreeSet<u64>,
}

/// One tool call assembled from `delta.tool_calls` fragments.
#[derive(Default)]
struct ToolCallParts {
    name: String,
    arguments: String,
    /// Sent whole at the end, never streamed: its arguments do not open a
    /// JSON object, an earlier call is still being collected, or its index
    /// was already streamed.
    collect: bool,
}

/// What opens a streamed call: the Hermes prefix the API's tool-call
/// streaming commits on, up to the arguments, which follow as they come.
fn streamed_call_prefix(name: &str) -> String {
    format!(
        "<tool_call>{{\"name\":{},\"arguments\":",
        serde_json::Value::from(name)
    )
}

impl SseState {
    /// The tokens the next emitted token chunk carries (see `uncounted`).
    fn take_uncounted(&mut self) -> u32 {
        std::mem::take(&mut self.uncounted)
    }

    /// One `delta.tool_calls` entry. Returns the text to send now: a
    /// streamed call's prefix with its first arguments piece, a later piece
    /// of it, or the close of the call it ends.
    ///
    /// A call streams once its first non-empty arguments piece opens a JSON
    /// object (`{`, after any whitespace) and its name has come. Any other
    /// call is collected and sent whole at the end ([`Self::tool_call_blocks`]),
    /// as are later calls while one is collected, so calls keep their order.
    fn tool_call_piece(
        &mut self,
        index: u64,
        name: Option<&str>,
        args: Option<&str>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let closed = self.streamed.contains(&index);
        match &mut self.open_call {
            Some((open, so_far)) if *open == index => {
                // llama-server sends a call's whole name in its first delta,
                // before the arguments; a name piece now could only come
                // from another server, has nowhere to go and is dropped
                if let Some(a) = args.filter(|a| !a.is_empty()) {
                    so_far.push_str(a);
                    out.push(a.to_string());
                }
                return out;
            }
            // a new call ends the open one; a late piece of a closed call
            // does not (it is collected below). llama-server finishes a
            // call before starting the next, so that is a safeguard only.
            Some(_) if !closed => out.extend(self.close_open_call()),
            _ => {}
        }
        let parts = self.tool_calls.entry(index).or_default();
        parts.collect |= closed;
        if let Some(n) = name {
            parts.name.push_str(n);
        }
        if let Some(a) = args {
            parts.arguments.push_str(a);
        }
        // whitespace alone does not decide: wait for the first other byte
        if parts.collect || parts.arguments.trim_start().is_empty() {
            return out;
        }
        if parts.name.is_empty()
            || !parts.arguments.trim_start().starts_with('{')
            || self.tool_calls.len() > 1
        {
            if let Some(parts) = self.tool_calls.get_mut(&index) {
                parts.collect = true;
            }
            return out;
        }
        let Some(parts) = self.tool_calls.remove(&index) else {
            return out;
        };
        out.push(format!(
            "{}{}",
            streamed_call_prefix(&parts.name),
            parts.arguments
        ));
        self.streamed.insert(index);
        self.open_call = Some((index, parts.arguments));
        out
    }

    /// Ends the streamed call, if one is open: `}</tool_call>` when its
    /// arguments are complete JSON. When the stream stopped inside them
    /// nothing is added, so the API sees the call cut where the child
    /// stopped, as it would from any engine.
    fn close_open_call(&mut self) -> Option<String> {
        let (_, arguments) = self.open_call.take()?;
        serde_json::from_str::<serde_json::Value>(&arguments)
            .is_ok()
            .then(|| "}</tool_call>".to_string())
    }

    /// The streamed call's close, then the collected calls re-encoded as
    /// `<tool_call>` text — the Hermes form the API's parse_tool_calls
    /// already understands — in call order. Drains both: the stream-end
    /// paths ([DONE] and clean EOF) can both run, and a call must never be
    /// emitted twice.
    fn tool_call_blocks(&mut self) -> Vec<String> {
        let close = self.close_open_call();
        close
            .into_iter()
            .chain(
                std::mem::take(&mut self.tool_calls)
                    .values()
                    .filter(|p| !p.name.is_empty())
                    .map(|p| {
                        // arguments as the parsed JSON object when it is one, else
                        // the raw string — parse_tool_calls accepts both
                        let args: serde_json::Value = serde_json::from_str(&p.arguments)
                            .unwrap_or_else(|_| serde_json::Value::String(p.arguments.clone()));
                        format!(
                            "<tool_call>{}</tool_call>",
                            serde_json::json!({"name": p.name, "arguments": args})
                        )
                    }),
            )
            .collect()
    }

    /// The final chunk of a complete answer. Any assembled tool calls are
    /// its text, so the API's tool-call machinery sees them in-order, and it
    /// carries the tokens they took, also those of the calls that streamed
    /// (their pieces carry none). Sent ahead of it on a chunk of their own,
    /// those tokens could reach the API's context window, and its cut there
    /// would drop the later calls and the real finish reason.
    fn final_chunk(&mut self, tid: &TaskId) -> Chunk {
        let calls = self.tool_call_blocks().concat();
        let n = if calls.is_empty() && self.streamed.is_empty() {
            0
        } else {
            self.take_uncounted()
        };
        let mut c = Chunk::final_marker(tid.clone(), calls).with_n_tokens(n);
        c.token_id = self.token_id;
        c.finish_reason = self.finish_reason;
        c.prompt_tokens = self.prompt_tokens.or(self.timings_prompt_tokens);
        c.completion_tokens = self.completion_tokens.or(self.predicted_tokens);
        c
    }
}

/// Parse one SSE `data: ...` line; returns false when the stream is
/// terminal (`[DONE]` was handled and the final chunk emitted).
fn handle_sse_line(
    line: &str,
    tid: &TaskId,
    st: &mut SseState,
    send: &dyn Fn(EngineResult<(TaskId, Chunk)>),
) -> bool {
    let line = line.trim_end_matches('\r');
    let Some(data) = line.strip_prefix("data: ") else {
        return true;
    };
    if data.trim() == "[DONE]" {
        let c = st.final_chunk(tid);
        st.sent_final = true;
        send(Ok((tid.clone(), c)));
        return false;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
        return true;
    };
    // The child can emit an error object mid-stream; surface it instead of
    // letting the stream end as an ambiguous EOF. A literal `"error": null`
    // is not an error — filter it before probing for message.
    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let msg = err["message"]
            .as_str()
            .or_else(|| err.as_str())
            .unwrap_or("llama-server stream error")
            .to_string();
        send(Ok((tid.clone(), Chunk::error(tid.clone(), msg))));
        st.sent_final = true;
        return false;
    }
    // stream_options usage tail (empty choices) or a timings block on a
    // content chunk — either can carry the prompt token count.
    if let Some(n) = v["usage"]["prompt_tokens"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
    {
        st.prompt_tokens = Some(n);
    }
    // `prompt_n` counts only the prompt tokens processed for this request; on
    // a prompt-cache hit the rest are `cache_n` (absent on older builds), so
    // the prompt is the two together.
    if let Some(n) = v["timings"]["prompt_n"]
        .as_u64()
        .map(|n| n.saturating_add(v["timings"]["cache_n"].as_u64().unwrap_or(0)))
        .and_then(|n| u32::try_from(n).ok())
    {
        st.timings_prompt_tokens = Some(n);
    }
    // A content event can represent several tokens, or no visible content
    // at all (thinking/tools). Never count SSE events as model tokens: the
    // per-chunk count comes from the running `timings.predicted_n`.
    // Keep the primary usage separate so later timings cannot overwrite it.
    if let Some(n) = v["usage"]["completion_tokens"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
    {
        st.completion_tokens = Some(n);
    }
    if let Some(n) = v["timings"]["predicted_n"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
    {
        st.predicted_tokens = Some(n);
        st.uncounted += n.saturating_sub(st.predicted_seen);
        st.predicted_seen = st.predicted_seen.max(n);
    }
    let text = v["choices"][0]["delta"]["content"]
        .as_str()
        .or(v["choices"][0]["text"].as_str())
        .unwrap_or("");
    // Content first: it ends a streamed call (it is not part of the block).
    // Each text says whether it takes the tokens counted so far: content
    // does; call text does not, so a call's tokens ride the final chunk,
    // which the API's window cut does not end (see `SseState::final_chunk`).
    let mut texts: Vec<(String, bool)> = Vec::new();
    if !text.is_empty() {
        texts.extend(st.close_open_call().map(|t| (t, false)));
        texts.push((text.to_string(), true));
    }
    // Structured tool calls arrive as OpenAI delta.tool_calls fragments
    // (index + id + function.name + function.arguments pieces, usually
    // without delta.content); a call's arguments go out as they arrive (see
    // SseState::tool_call_piece), after any content in the same event.
    let mut active = false;
    if let Some(calls) = v["choices"][0]["delta"]["tool_calls"].as_array() {
        active = true;
        for call in calls {
            let idx = call["index"].as_u64().unwrap_or(0);
            let f = call.get("function");
            texts.extend(
                st.tool_call_piece(
                    idx,
                    f.and_then(|f| f["name"].as_str()),
                    f.and_then(|f| f["arguments"].as_str()),
                )
                .into_iter()
                .map(|t| (t, false)),
            );
        }
    }
    // reasoning_content deltas carry no visible text but prove the child is
    // alive; the stall clock must hear them or a long reasoning-only stream
    // gets killed at the limit while still generating
    if v["choices"][0]["delta"]["reasoning_content"]
        .as_str()
        .is_some_and(|s| !s.is_empty())
        || v["choices"][0]["delta"]["reasoning"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    {
        active = true;
    }
    let stop_str = v["choices"][0]["finish_reason"].as_str();
    if let Some(r) = stop_str {
        st.finish_reason = Some(if r == "length" {
            FinishReason::Length
        } else {
            FinishReason::Stop
        });
    }
    // Empty chunks carry no content; a stop-only chunk only updates the
    // recorded finish_reason (emitted on the [DONE] final). Anything that
    // carried real upstream activity still pings the stall clock.
    if texts.is_empty() {
        if active {
            send(Ok((tid.clone(), Chunk::progress(tid.clone()))));
        }
        return true;
    }
    // One event can send several chunks (a streamed call's close, content,
    // call pieces): content carries the tokens counted since the last chunk
    // and call text none; the first chunk of the stream carries the prompt
    // count.
    for (t, counts) in texts {
        let n = if counts { st.take_uncounted() } else { 0 };
        let mut c = Chunk::token(tid.clone(), st.token_id, t).with_n_tokens(n);
        // the prompt count on the first token, as the token-streaming engines
        // send it, so the API's window cut counts the prompt too
        if let Some(p) = st.prompt_tokens.or(st.timings_prompt_tokens) {
            c = c.with_first_prompt_tokens(&mut st.prompt_reported, p);
        }
        st.token_id += 1;
        send(Ok((tid.clone(), c)));
    }
    true
}

impl Engine for LlamaCppEngine {
    fn warmup(&mut self) {}

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if self.pending.iter().any(|t| t.task_id == task.task_id)
            || self.active.as_ref() == Some(&task.task_id)
        {
            return Ok(());
        }
        // llama-server is never sent a client's `$ref`: its converter can
        // give one the wrong shape without failing (see
        // `cascadia_grammar::inline_refs`).
        let no_jinja = llama_args_disable_jinja(&self.cfg.extra_args);
        // One inlining budget for the whole request.
        let mut budget = cascadia_grammar::Budget::default();
        if let Some(tools) = &mut task.tools {
            inline_tool_parameters(tools, task.tool_choice.as_ref(), no_jinja, &mut budget)?;
        }
        // Tools are priced whenever the task carries them, as llama-server
        // receives them (inlined), even on a task that would not forward
        // them (only a chat task does, see `start_stream`).
        let tools_cost = match &task.tools {
            Some(tools) => check_tools_cost(tools, task.tool_choice.as_ref())?,
            None => 0,
        };
        let mut uninlinable = None;
        if let Some(g) = &mut task.grammar {
            if g.best_effort {
                match call_grammar_body(&g.body, no_jinja, &mut budget) {
                    Ok(body) => g.body = body,
                    Err(e) => uninlinable = Some(e),
                }
            } else {
                g.body = inlined_schema(&g.body, no_jinja, &mut budget)?;
            }
        }
        if let Some(e) = uninlinable {
            drop_uninlinable_grammar(&mut task, &e);
        }
        if let Some(g) = &mut task.grammar {
            let schema = parse_grammar_body(&g.body)?;
            // llama-server may build its tool-call grammar and this one in
            // the same request, so they are priced together.
            let max = cascadia_grammar::MAX_LLAMA_GRAMMAR_COST;
            let too_costly = cascadia_grammar::llama_grammar_cost_error(&schema).or_else(|| {
                (tools_cost > 0
                    && tools_cost.saturating_add(cascadia_grammar::llama_grammar_cost(&schema))
                        > max)
                    .then(|| {
                        format!(
                            "llama-server would take too long to build a grammar for this \
                             schema together with the tools' parameters: their cost is over \
                             the limit of {max}"
                        )
                    })
            });
            if let Some(e) = too_costly {
                // A best-effort grammar (the tool-call grammar) is dropped,
                // as engines drop one they can't apply; a strict one is
                // refused.
                if !g.best_effort {
                    return Err(EngineError::InvalidConfig(format!(
                        "response_format json_schema: {e}"
                    )));
                }
                drop_too_complex_grammar(&mut task);
            }
        }
        self.pending.push(task);
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // A child respawn in flight gates task pickup. The reload runs on a
        // helper thread (it may take the full load timeout); the queue head
        // gets progress markers so its stream stays alive meanwhile.
        if let Some(rrx) = &self.respawn {
            // wait briefly like the normal path does: returning at once
            // would make the runtime re-poll step() in a hot loop
            match rrx.recv_timeout(STEP_POLL) {
                Ok(Ok(spawned)) => {
                    tracing::info!(port = spawned.port, "llama-server respawned");
                    self.base = format!("http://127.0.0.1:{}", spawned.port);
                    self.proc = spawned;
                    self.respawn = None;
                }
                Ok(Err(e)) => {
                    self.respawn = None;
                    // fail the head task; the next one gets a fresh attempt
                    if let Some(task) = self.pending.first() {
                        let tid = task.task_id.clone();
                        self.pending.remove(0);
                        return Ok(vec![(
                            tid.clone(),
                            Chunk::error(tid, format!("llama-server respawn failed: {e}")),
                        )]);
                    }
                    return Ok(vec![]);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let tid = self
                        .active
                        .clone()
                        .or_else(|| self.pending.first().map(|t| t.task_id.clone()));
                    return Ok(match tid {
                        Some(tid) => vec![(tid.clone(), Chunk::progress(tid))],
                        None => vec![],
                    });
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    // respawn thread died before answering; a task pickup
                    // below starts a fresh attempt
                    self.respawn = None;
                }
            }
        }
        // Pick up a task if idle.
        if self.active.is_none() {
            if let Some(task) = self.pending.first().cloned() {
                if self.child_dead() {
                    // the child crashed between tasks: respawn it and park
                    // the task on progress markers until it is healthy
                    self.start_respawn();
                    let tid = task.task_id.clone();
                    return Ok(vec![(tid.clone(), Chunk::progress(tid))]);
                }
                self.active = Some(task.task_id.clone());
                self.active_retry = Some(task.clone());
                self.pending.remove(0);
                self.start_stream(task);
            } else {
                return Ok(vec![]);
            }
        }
        // Wait briefly for the next chunk. `step()` runs on a runtime thread
        // (the runner's ChunkStream polls it there), so it must not block for
        // the child's whole prefill or inter-token gap: poll for STEP_POLL and
        // hand back a progress marker when nothing arrived — the runner's
        // no-progress watchdog counts it as work and the API sends nothing
        // for it — while the real stall limit is a wall clock since the last
        // chunk.
        let mut out = Vec::new();
        let mut done = false;
        // A request failure before the child answered anything; decided after
        // the receiver borrow ends (see below).
        let mut unstarted_failure = None;
        if let Some(rx) = &self.rx {
            match rx.recv_timeout(STEP_POLL) {
                Ok(Err(e)) if self.active_retry.is_some() => unstarted_failure = Some(e),
                Ok(item) => {
                    self.active_retry = None;
                    self.last_chunk_at = Instant::now();
                    // A reader-thread failure becomes a final error chunk on
                    // the active task (the API maps it to a 5xx) rather than
                    // an orphaned step() error.
                    let err_chunk = |e: EngineError, active: &Option<TaskId>| {
                        let tid = active.clone().unwrap_or_default();
                        (tid.clone(), Chunk::error(tid, e.to_string()))
                    };
                    let (tid, chunk) = item.unwrap_or_else(|e| err_chunk(e, &self.active));
                    if chunk.is_final {
                        done = true;
                    }
                    out.push((tid.clone(), chunk));
                    // drain anything else already buffered for this task
                    while let Ok(item) = rx.try_recv() {
                        let (tid, chunk) = item.unwrap_or_else(|e| err_chunk(e, &self.active));
                        if chunk.is_final {
                            done = true;
                        }
                        out.push((tid, chunk));
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    let tid = self.active.take().unwrap();
                    let mut c = Chunk::token(tid.clone(), 0, "");
                    c.is_final = true;
                    c.error = Some("completion stream ended without [DONE]".into());
                    out.push((tid, c));
                    done = true;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if self.last_chunk_at.elapsed() >= STALL_LIMIT {
                        let tid = self.active.take().unwrap();
                        let mut c = Chunk::token(tid.clone(), 0, "");
                        c.is_final = true;
                        c.error = Some(format!(
                            "completion stream stalled >{}s",
                            STALL_LIMIT.as_secs()
                        ));
                        out.push((tid, c));
                        done = true;
                        // Silent that long, the child is wedged (for one, in
                        // a schema conversion, which has no time limit): kill
                        // it, so the next task respawns a fresh one rather
                        // than queue behind it.
                        tracing::warn!(
                            "llama-server silent for {}s: killing it; the next task respawns it",
                            STALL_LIMIT.as_secs()
                        );
                        self.proc.kill();
                    } else if let Some(tid) = self.active.clone() {
                        out.push((tid.clone(), Chunk::progress(tid)));
                    }
                }
            }
        }
        if let Some(e) = unstarted_failure {
            // Nothing has reached the client and the child is gone: the
            // request hit a dying child between the death check at pickup
            // and the connect. Requeue it for the respawn instead of failing
            // a request that never started.
            if self.child_died_soon() {
                return Ok(self.requeue_unstarted());
            }
            self.active_retry = None;
            let tid = self.active.clone().unwrap_or_default();
            out.push((tid.clone(), Chunk::error(tid, e.to_string())));
            done = true;
        }
        if done {
            self.active = None;
            self.active_retry = None;
            self.rx = None;
            // Shut the request socket down so the SSE reader thread wakes
            // from read_line() now instead of lingering until the child's
            // own read timeout fires (300s) after a stall-side abort.
            if let Some(s) = self.socket.take() {
                s.close();
            }
        }
        // Child died mid-stream? A request it never answered is retried on
        // the respawned child; one with output already sent fails.
        if self.active.is_some() && self.proc.exited() {
            if self.active_retry.is_some() {
                out.extend(self.requeue_unstarted());
                return Ok(out);
            }
            let tid = self.active.take().unwrap();
            let mut c = Chunk::token(tid.clone(), 0, "");
            c.is_final = true;
            c.error = Some("llama-server exited mid-task".into());
            out.push((tid, c));
            self.rx = None;
            // wake the SSE reader now rather than at its read timeout
            if let Some(s) = self.socket.take() {
                s.close();
            }
        }
        Ok(out)
    }

    fn cancel(&mut self, task_id: &TaskId) {
        self.pending.retain(|t| &t.task_id != task_id);
        if self.active.as_ref() == Some(task_id) {
            self.cancelled.store(true, Ordering::Relaxed);
            if let Some(s) = self.socket.take() {
                s.close();
            }
            self.active = None;
            self.active_retry = None;
            self.rx = None;
        }
    }

    fn close(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(s) = self.socket.take() {
            s.close();
        }
        self.proc.kill();
    }
}

impl Drop for LlamaCppEngine {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_placement_follows_the_flag_then_the_env() {
        use ReasoningPlacement::{Inline, Separated};
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for (extra, env, want, from) in [
            (args(&[]), None, Separated, "default"),
            (
                args(&["-fa", "on"]),
                Some("auto"),
                Separated,
                "LLAMA_ARG_THINK",
            ),
            (args(&[]), Some("deepseek"), Separated, "LLAMA_ARG_THINK"),
            (args(&[]), Some("none"), Inline, "LLAMA_ARG_THINK"),
            (
                args(&[]),
                Some("deepseek-legacy"),
                Inline,
                "LLAMA_ARG_THINK",
            ),
            (
                args(&["--reasoning-format", "none"]),
                None,
                Inline,
                "--llama-args",
            ),
            (
                args(&["--reasoning-format=none"]),
                None,
                Inline,
                "--llama-args",
            ),
            (
                args(&["--reasoning-format", "deepseek"]),
                Some("none"),
                Separated,
                "--llama-args",
            ),
            (
                args(&["--reasoning-format=auto"]),
                Some("none"),
                Separated,
                "--llama-args",
            ),
            (
                args(&["--reasoning-format", "none", "--reasoning-format=auto"]),
                None,
                Separated,
                "--llama-args",
            ),
            // an unknown value fails safe: the guard stays on
            (
                args(&["--reasoning-format", "fancy"]),
                None,
                Inline,
                "--llama-args",
            ),
            (args(&["--reasoning-format"]), None, Inline, "--llama-args"),
            (args(&[]), Some("fancy"), Inline, "LLAMA_ARG_THINK"),
            // llama-server reads `_` as `-` in long flags
            (
                args(&["--reasoning_format", "none"]),
                None,
                Inline,
                "--llama-args",
            ),
            (
                args(&["--reasoning_format=none"]),
                None,
                Inline,
                "--llama-args",
            ),
            (
                args(&["--reasoning_format", "deepseek"]),
                Some("none"),
                Separated,
                "--llama-args",
            ),
            (args(&[]), Some(""), Inline, "LLAMA_ARG_THINK"),
        ] {
            let (got, why) = reasoning_placement(&extra, env);
            assert_eq!(got, want, "{extra:?} env={env:?}");
            assert!(why.contains(from), "{extra:?} env={env:?}: {why}");
        }
    }

    #[test]
    fn chat_template_override_is_seen_in_args_and_env() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let no_env = |_: &str| None;
        for (extra, from) in [
            (args(&["--chat-template", "chatml"]), "--chat-template"),
            (args(&["--chat-template=chatml"]), "--chat-template"),
            (args(&["--chat_template", "chatml"]), "--chat-template"),
            (
                args(&["-fa", "on", "--chat-template-file", "t.jinja"]),
                "--chat-template-file",
            ),
            (
                args(&["--chat_template_file=t.jinja"]),
                "--chat-template-file",
            ),
        ] {
            let got = chat_template_override(&extra, &no_env);
            assert!(
                got.as_deref().is_some_and(|g| g.contains(from)),
                "{extra:?}: {got:?}"
            );
        }
        for key in ["LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE"] {
            let env = |k: &str| (k == key).then(|| "x".to_string());
            let got = chat_template_override(&[], &env);
            assert!(
                got.as_deref().is_some_and(|g| g.contains(key)),
                "{key}: {got:?}"
            );
        }
        // other flags and env do not count; a value that looks like the
        // flag is not the flag
        let env = |k: &str| (k == "LLAMA_ARG_THINK").then(|| "none".to_string());
        for extra in [
            args(&[]),
            args(&["--jinja", "-c", "512"]),
            args(&["--alias", "--chat-template-x"]),
        ] {
            assert_eq!(chat_template_override(&extra, &env), None, "{extra:?}");
        }
    }

    /// One event with both content and a call's first piece: the content
    /// goes first, then the call opens, and [DONE] closes it once.
    #[test]
    fn sse_content_and_a_call_in_one_event_keep_their_order() {
        let lines = [
            r#"data: {"choices":[{"delta":{"content":"ok","tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"a\":1}"}}]}}]}"#.to_string(),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, true);
        assert_eq!(
            texts.concat(),
            r#"ok<tool_call>{"name":"f","arguments":{"a":1}}</tool_call>"#
        );
    }

    /// A first arguments piece of only whitespace waits for the next one,
    /// which decides; the whitespace stays in front of it.
    #[test]
    fn sse_whitespace_before_the_arguments_does_not_decide() {
        let lines = [
            tool_delta(0, Some("f"), Some(" ")),
            tool_delta(0, None, Some("\n")),
            tool_delta(0, None, Some("{\"a\":")),
            tool_delta(0, None, Some("1}")),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, true);
        assert_eq!(
            texts,
            [
                "<tool_call>{\"name\":\"f\",\"arguments\": \n{\"a\":",
                "1}",
                "}</tool_call>",
            ]
        );
    }

    fn collect(
        line: &str,
        tid: &TaskId,
        st: &mut SseState,
    ) -> (bool, Vec<EngineResult<(TaskId, Chunk)>>) {
        let out = std::cell::RefCell::new(Vec::new());
        let send = |r: EngineResult<(TaskId, Chunk)>| out.borrow_mut().push(r);
        let go = handle_sse_line(line, tid, st, &send);
        (go, out.into_inner())
    }

    #[test]
    fn sse_chat_delta_emits_token() {
        let (go, out) = collect(
            r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#,
            &"t1".to_string(),
            &mut SseState::default(),
        );
        assert!(go);
        let c = out[0].as_ref().unwrap().1.clone();
        assert_eq!(c.text, "Hello");
        assert!(!c.is_final);
        assert_eq!(c.token_count(), 0, "an SSE fragment is not one model token");
    }

    /// A `data:` line carrying one `delta.tool_calls` entry.
    fn tool_delta(index: u64, name: Option<&str>, arguments: Option<&str>) -> String {
        let mut function = serde_json::Map::new();
        if let Some(n) = name {
            function.insert("name".into(), n.into());
        }
        if let Some(a) = arguments {
            function.insert("arguments".into(), a.into());
        }
        let delta = serde_json::json!({"choices": [{"delta": {"tool_calls": [
            {"index": index, "function": function}]}}]});
        format!("data: {delta}")
    }

    /// Feeds `lines`, then the clean-EOF flush when `eof`; returns the text
    /// of every chunk, the final too, in order, and whether a final went out.
    fn sse_texts(lines: &[String], eof: bool) -> (Vec<String>, bool) {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let mut texts = Vec::new();
        let mut finals = 0;
        let mut take = |out: Vec<EngineResult<(TaskId, Chunk)>>| {
            for r in out {
                let c = r.unwrap().1;
                // the final chunk carries the streamed call's close and the
                // collected calls
                if c.is_final {
                    finals += 1;
                }
                if !c.text.is_empty() {
                    texts.push(c.text);
                }
            }
        };
        for line in lines {
            take(collect(line, &tid, &mut st).1);
        }
        if eof {
            take(
                st.tool_call_blocks()
                    .into_iter()
                    .map(|t| Ok((tid.clone(), Chunk::token(tid.clone(), 0, t))))
                    .collect(),
            );
        }
        (texts, finals == 1)
    }

    /// llama-server streams a call's arguments in pieces; each goes out as
    /// text when it arrives, after a `<tool_call>` prefix that waits for the
    /// first piece, and `}</tool_call>` closes the call at `[DONE]`.
    #[test]
    fn sse_tool_call_arguments_stream_as_they_arrive() {
        let lines = [
            tool_delta(0, Some("get_weather"), Some("")),
            tool_delta(0, None, Some("{")),
            tool_delta(0, None, Some("\"")),
            tool_delta(0, None, Some("city")),
            tool_delta(0, None, Some("\":\"Paris\"}")),
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#.into(),
            "data: [DONE]".into(),
        ];
        let (texts, final_sent) = sse_texts(&lines, false);
        assert_eq!(
            texts,
            [
                r#"<tool_call>{"name":"get_weather","arguments":{"#,
                "\"",
                "city",
                r#"":"Paris"}"#,
                "}</tool_call>",
            ]
        );
        assert!(final_sent);
    }

    /// An older llama-server sends the arguments in one piece (S9), and a
    /// name may come in pieces before them.
    #[test]
    fn sse_tool_call_in_one_piece_and_a_split_name() {
        let lines = [
            tool_delta(0, Some("get_"), None),
            tool_delta(0, Some("weather"), Some("")),
            tool_delta(0, None, Some(r#" {"city": "Paris"}"#)),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, false);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"get_weather","arguments": {"city": "Paris"}}</tool_call>"#
        );
        assert_eq!(texts.len(), 2, "{texts:?}");
    }

    /// Two calls, index 0 then 1: the second's first piece closes the first.
    #[test]
    fn sse_two_streamed_calls_close_in_turn() {
        let lines = [
            tool_delta(0, Some("f"), Some("{\"a\":")),
            tool_delta(0, None, Some("1}")),
            tool_delta(1, Some("g"), Some("{\"b\":2}")),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, false);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"f","arguments":{"a":1}}</tool_call><tool_call>{"name":"g","arguments":{"b":2}}</tool_call>"#
        );
    }

    /// A piece for a call already closed is not written into the next call:
    /// it is collected on its own, and with no name it is dropped.
    #[test]
    fn sse_a_late_piece_for_a_closed_call_does_not_corrupt_the_next() {
        let lines = [
            tool_delta(0, Some("f"), Some("{\"a\":1}")),
            tool_delta(1, Some("g"), Some("{\"b\":")),
            tool_delta(0, None, Some(",\"late\":2}")),
            tool_delta(1, None, Some("2}")),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, true);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"f","arguments":{"a":1}}</tool_call><tool_call>{"name":"g","arguments":{"b":2}}</tool_call>"#
        );
    }

    /// Arguments that do not open an object, or never come, take the
    /// collected path: one block at the end, as before (S5).
    #[test]
    fn sse_non_object_or_missing_arguments_are_collected() {
        for (pieces, want) in [
            (
                vec![Some("\"abc\""), Some(" tail")],
                r#"<tool_call>{"arguments":"\"abc\" tail","name":"f"}</tool_call>"#,
            ),
            (
                vec![Some(""), None],
                r#"<tool_call>{"arguments":"","name":"f"}</tool_call>"#,
            ),
        ] {
            let mut lines: Vec<String> = pieces
                .iter()
                .enumerate()
                .map(|(i, a)| tool_delta(0, (i == 0).then_some("f"), *a))
                .collect();
            lines.push("data: [DONE]".into());
            let (texts, _) = sse_texts(&lines, false);
            assert_eq!(texts.len(), 1, "{pieces:?}: {texts:?}");
            // Compare the JSON, not its text: object key order is not part
            // of the contract.
            let block = |t: &str| {
                let inner = t
                    .strip_prefix("<tool_call>")
                    .and_then(|s| s.strip_suffix("</tool_call>"))
                    .expect("one Hermes block");
                serde_json::from_str::<serde_json::Value>(inner).unwrap()
            };
            assert_eq!(block(&texts[0]), block(want), "{pieces:?}");
        }
    }

    /// A clean EOF in the middle of a streamed call's arguments (S7) adds
    /// nothing: the API sees the call cut where the child stopped, as from
    /// any engine. A complete one is closed once, across [DONE] and EOF.
    #[test]
    fn sse_eof_inside_arguments_leaves_the_call_cut() {
        let lines = [
            tool_delta(0, Some("get_weather"), Some("{\"city\":")),
            tool_delta(0, None, Some("\"Pa")),
        ];
        let (texts, final_sent) = sse_texts(&lines, true);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Pa"#
        );
        assert!(!final_sent);
        let lines = [tool_delta(0, Some("f"), Some("{}")), "data: [DONE]".into()];
        let (texts, _) = sse_texts(&lines, true);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"f","arguments":{}}</tool_call>"#
        );
    }

    /// Content arriving while a call streams closes the call first.
    #[test]
    fn sse_content_after_a_streamed_call_follows_its_close() {
        let lines = [
            tool_delta(0, Some("f"), Some("{}")),
            r#"data: {"choices":[{"delta":{"content":" done"}}]}"#.into(),
            "data: [DONE]".into(),
        ];
        let (texts, _) = sse_texts(&lines, false);
        assert_eq!(
            texts.concat(),
            r#"<tool_call>{"name":"f","arguments":{}}</tool_call> done"#
        );
    }

    /// A streamed call's pieces carry no tokens: the next content chunk (or
    /// the final) takes the per-token timings count since the last counted
    /// chunk (reasoning and the call included). The first chunk carries the
    /// prompt count, and the chunks add up to the total the final reports.
    #[test]
    fn sse_streamed_call_pieces_leave_the_timings_count_to_content() {
        let tid = "t".to_string();
        let mut st = SseState::default();
        let mut got = Vec::new();
        for line in [
            r#"data: {"choices":[{"delta":{"reasoning_content":"hm"}}],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":2}}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"x\""}}]}}],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":5}}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]}}],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":7}}"#,
            r#"data: {"choices":[{"delta":{"content":" ok"}}],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":9}}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":9}}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":9}}"#,
            "data: [DONE]",
        ] {
            got.extend(
                collect(line, &tid, &mut st)
                    .1
                    .into_iter()
                    .map(|r| r.unwrap().1),
            );
        }
        let tokens: Vec<(&str, u32, Option<u32>)> = got
            .iter()
            .filter(|c| !c.is_final && !c.is_progress())
            .map(|c| (c.text.as_str(), c.token_count(), c.prompt_tokens))
            .collect();
        assert_eq!(
            tokens,
            [
                (r#"<tool_call>{"name":"f","arguments":{"x""#, 0, Some(10)),
                (":1}", 0, None),
                ("}</tool_call>", 0, None),
                (" ok", 9, None),
            ]
        );
        let mut count = 0;
        for c in got.iter().filter(|c| !c.is_final) {
            c.accumulate_tokens(&mut count);
        }
        assert_eq!(count, 9, "the chunks add up to llama-server's count");
        let last = got.last().unwrap();
        assert!(last.is_final);
        assert_eq!(
            (last.prompt_tokens, last.completion_tokens),
            (Some(10), Some(9))
        );
    }

    #[test]
    fn sse_unparseable_arguments_surface_as_a_string() {
        let tid2 = "t2".to_string();
        let mut st2 = SseState::default();
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"not-json"}}]}}]}"#,
            &tid2,
            &mut st2,
        );
        let (_go, out) = collect("data: [DONE]", &tid2, &mut st2);
        let text = &out[0].as_ref().unwrap().1.text;
        let inner = text
            .strip_prefix("<tool_call>")
            .and_then(|s| s.strip_suffix("</tool_call>"))
            .expect("one Hermes block");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(inner).unwrap(),
            serde_json::json!({"name": "f", "arguments": "not-json"})
        );
    }

    /// A call goes out once: [DONE] closes the streamed call and drains the
    /// collected ones; the clean-EOF path that runs next must not emit
    /// either a second time.
    #[test]
    fn sse_tool_calls_emit_once_across_done_and_eof() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let (_go, mut out) = collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{}"}},{"index":1,"function":{"name":"g","arguments":"x"}}]},"finish_reason":"tool_calls"}]}"#,
            &tid,
            &mut st,
        );
        out.extend(collect("data: [DONE]", &tid, &mut st).1);
        let count = |tag: &str| {
            out.iter()
                .filter(|r| r.as_ref().unwrap().1.text.contains(tag))
                .count()
        };
        assert_eq!(count("<tool_call>"), 2);
        assert_eq!(count("</tool_call>"), 2);
        // the EOF path emits whatever remains — nothing left now
        assert!(st.tool_call_blocks().is_empty());
    }

    #[test]
    fn sse_completion_text_emits_token() {
        let (go, out) = collect(
            r#"data: {"choices":[{"text":" world"}]}"#,
            &"t1".to_string(),
            &mut SseState::default(),
        );
        assert!(go);
        assert_eq!(out[0].as_ref().unwrap().1.text, " world");
    }

    #[test]
    fn sse_done_is_final_and_terminal() {
        let mut st = SseState {
            token_id: 3,
            ..Default::default()
        };
        let (go, out) = collect("data: [DONE]", &"t1".to_string(), &mut st);
        assert!(!go);
        let c = out[0].as_ref().unwrap().1.clone();
        assert!(c.is_final);
        assert_eq!(c.token_id, 3);
    }

    #[test]
    fn sse_finish_reason_maps_length_vs_stop() {
        // finish_reason is deferred onto the [DONE] final chunk
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let (go, _out) = collect(
            r#"data: {"choices":[{"delta":{"content":"x"},"finish_reason":"length"}]}"#,
            &tid,
            &mut st,
        );
        assert!(go);
        let (go, out) = collect("data: [DONE]", &tid, &mut st);
        assert!(!go);
        let c = out[0].as_ref().unwrap().1.clone();
        assert!(c.is_final);
        assert_eq!(c.finish_reason, Some(FinishReason::Length));

        let mut st = SseState::default();
        let (go, _out) = collect(
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            &tid,
            &mut st,
        );
        assert!(go);
        let (go, out) = collect("data: [DONE]", &tid, &mut st);
        assert!(!go);
        assert_eq!(
            out[0].as_ref().unwrap().1.finish_reason,
            Some(FinishReason::Stop)
        );
    }

    #[test]
    fn sse_usage_lands_on_final_chunk() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let (go, out) = collect(
            r#"data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
            &tid,
            &mut st,
        );
        assert!(go);
        assert_eq!(out.len(), 1);
        let (go, out) = collect(
            r#"data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":38}}"#,
            &tid,
            &mut st,
        );
        assert!(go);
        assert!(out.is_empty());
        let (go, out) = collect("data: [DONE]", &tid, &mut st);
        assert!(!go);
        let c = out[0].as_ref().unwrap().1.clone();
        assert!(c.is_final);
        assert_eq!(c.prompt_tokens, Some(42));
        assert_eq!(c.completion_tokens, Some(38));
        assert_eq!(c.token_count(), 0);
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn sse_timings_prompt_n_fallback() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let (_go, _out) = collect(
            r#"data: {"choices":[{"text":"x","finish_reason":"stop"}],"timings":{"prompt_n":7,"predicted_n":38}}"#,
            &tid,
            &mut st,
        );
        let (_go, out) = collect("data: [DONE]", &tid, &mut st);
        assert_eq!(out[0].as_ref().unwrap().1.prompt_tokens, Some(7));
        assert_eq!(out[0].as_ref().unwrap().1.completion_tokens, Some(38));
    }

    #[test]
    fn sse_timings_prompt_count_includes_the_cached_prompt() {
        // A prompt-cache hit: llama-server processes only the uncached tail
        // (`prompt_n`) and reports the rest as `cache_n`; the prompt is both.
        let tid = "t".to_string();
        let mut st = SseState::default();
        let (_go, out) = collect(
            r#"data: {"choices":[{"delta":{"content":"Once"}}],"timings":{"cache_n":45,"prompt_n":1,"predicted_n":1}}"#,
            &tid,
            &mut st,
        );
        let first = &out[0].as_ref().unwrap().1;
        assert_eq!(first.text, "Once");
        assert_eq!(first.prompt_tokens, Some(46), "the window guard reads this");
        // A stream with no usage chunk falls back to the same count.
        let (_go, _out) = collect(
            r#"data: {"choices":[{"delta":{},"finish_reason":"length"}],"timings":{"cache_n":45,"prompt_n":1,"predicted_n":2}}"#,
            &tid,
            &mut st,
        );
        let (_go, out) = collect("data: [DONE]", &tid, &mut st);
        assert_eq!(
            out.last().unwrap().as_ref().unwrap().1.prompt_tokens,
            Some(46)
        );
    }

    #[test]
    fn sse_thinking_and_tools_use_primary_usage_not_event_counts() {
        let tid = "t".to_owned();
        let mut st = SseState::default();
        let mut total = 0;
        let mut texts = String::new();
        for line in [
            r#"data: {"choices":[{"delta":{"reasoning_content":"hidden thinking"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_weather","arguments":"{}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"timings":{"predicted_n":37}}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":38}}"#,
            r#"data: {"choices":[],"timings":{"prompt_n":99,"predicted_n":39}}"#,
        ] {
            let (go, out) = collect(line, &tid, &mut st);
            assert!(go);
            for (_, chunk) in out.into_iter().map(Result::unwrap) {
                chunk.accumulate_tokens(&mut total);
                assert_eq!(chunk.completion_tokens, None);
                texts.push_str(&chunk.text);
            }
        }
        assert_eq!(
            total, 0,
            "no total is invented before successful completion"
        );
        // the call streamed as it came; [DONE] closes it on the final
        assert!(texts.contains("get_weather"), "{texts}");
        let (_, out) = collect("data: [DONE]", &tid, &mut st);
        // the close of the streamed call rides the final chunk
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().unwrap().1.text, "}</tool_call>");
        assert_eq!(out[0].as_ref().unwrap().1.prompt_tokens, Some(10));
        for (_, chunk) in out.into_iter().map(Result::unwrap) {
            chunk.accumulate_tokens(&mut total);
        }
        assert_eq!(total, 38);
    }

    #[test]
    fn sse_without_authoritative_usage_does_not_fabricate_total() {
        let tid = "t".to_owned();
        let mut st = SseState::default();
        let (_, out) = collect(
            r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#,
            &tid,
            &mut st,
        );
        assert_eq!(out[0].as_ref().unwrap().1.completion_tokens, None);
        assert_eq!(out[0].as_ref().unwrap().1.token_count(), 0);
        let (_, out) = collect("data: [DONE]", &tid, &mut st);
        assert_eq!(out[0].as_ref().unwrap().1.completion_tokens, None);
        let mut st = SseState::default();
        collect(
            r#"data: {"choices":[],"timings":{"predicted_n":12}}"#,
            &tid,
            &mut st,
        );
        let (_, out) = collect(r#"data: {"error":{"message":"cancelled"}}"#, &tid, &mut st);
        assert_eq!(out[0].as_ref().unwrap().1.completion_tokens, None);
    }

    /// A literal `"error": null` is not an error object; a real one ends
    /// the stream as a final error chunk.
    #[test]
    fn sse_error_null_ignored_but_error_object_is_fatal() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        let (go, out) = collect(
            r#"data: {"choices":[{"delta":{"content":"x"}}],"error":null}"#,
            &tid,
            &mut st,
        );
        assert!(go);
        assert_eq!(out[0].as_ref().unwrap().1.text, "x");

        let (_go, out) = collect(
            r#"data: {"error":{"message":"slot overhead exceeded"}}"#,
            &tid,
            &mut st,
        );
        let c = &out[0].as_ref().unwrap().1;
        assert!(c.is_final);
        assert_eq!(c.error.as_deref(), Some("slot overhead exceeded"));
        assert_eq!(c.completion_tokens, None);
    }

    #[test]
    fn sse_non_data_and_malformed_lines_are_skipped() {
        let mut st = SseState::default();
        assert!(handle_sse_line(": comment", &"t".into(), &mut st, &|_| {
            panic!()
        }));
        assert!(handle_sse_line("", &"t".into(), &mut st, &|_| panic!()));
        assert!(handle_sse_line(
            "data: {not json",
            &"t".into(),
            &mut st,
            &|_| panic!()
        ));
        // an event line is not data either
        assert!(handle_sse_line("event: x", &"t".into(), &mut st, &|_| {
            panic!()
        }));
    }

    #[test]
    fn elastic_vram_parse() {
        use std::str::FromStr;
        assert_eq!(ElasticVram::from_str("auto").unwrap(), ElasticVram::Auto);
        assert_eq!(ElasticVram::from_str("AUTO").unwrap(), ElasticVram::Auto);
        assert_eq!(ElasticVram::from_str("0").unwrap(), ElasticVram::MiB(0));
        assert_eq!(
            ElasticVram::from_str("12").unwrap(),
            ElasticVram::MiB(12288)
        );
        assert_eq!(
            ElasticVram::from_str("7.5").unwrap(),
            ElasticVram::MiB(7680)
        );
        assert!(ElasticVram::from_str("garbage").is_err());
        assert!(ElasticVram::from_str("-1").is_err());
        assert!(ElasticVram::from_str("").is_err());
    }

    #[test]
    fn stream_lines_collects_warning_and_split() {
        let buf: Vec<String> = [
            "stream-weights: warning: 100 MiB free".to_string(),
            "stream-weights: resident layers 0/28 (0 MiB resident, 743 MiB streamed per token)"
                .to_string(),
            "not a stream line".to_string(),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            stream_lines(&buf),
            vec![
                "stream-weights: warning: 100 MiB free".to_string(),
                "stream-weights: resident layers 0/28 (0 MiB resident, 743 MiB streamed per token)"
                    .to_string(),
            ]
        );
        assert!(stream_lines(&[]).is_empty());
    }

    #[test]
    fn apply_sampling_omits_defaults_and_sends_non_defaults() {
        let mut body = serde_json::json!({"prompt": "p"});
        apply_sampling(&mut body, &SamplingParams::default());
        assert_eq!(body, serde_json::json!({"prompt": "p"}));

        let sp = SamplingParams {
            top_p: 0.9,
            top_k: 40,
            seed: Some(7),
            frequency_penalty: 0.5,
            presence_penalty: -0.5,
            stop: vec!["###".into()],
            temperature_unset: false,
        };
        apply_sampling(&mut body, &sp);
        assert_eq!(body["top_p"].as_f64().unwrap(), 0.9f32 as f64);
        assert_eq!(body["top_k"], 40);
        assert_eq!(body["seed"], 7);
        assert_eq!(body["frequency_penalty"].as_f64().unwrap(), 0.5f32 as f64);
        assert_eq!(body["presence_penalty"].as_f64().unwrap(), -0.5f32 as f64);
        assert_eq!(body["stop"], serde_json::json!(["###"]));
    }

    fn two_tools() -> serde_json::Value {
        serde_json::json!([
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "get_time"}},
        ])
    }

    #[test]
    fn apply_tool_choice_none_leaves_body_untouched() {
        let mut body = serde_json::json!({"tools": two_tools()});
        apply_tool_choice(&mut body, None).unwrap();
        assert!(body.get("tool_choice").is_none());
        assert_eq!(body["tools"], two_tools());
    }

    #[test]
    fn apply_tool_choice_strings_pass_through() {
        for s in ["auto", "required"] {
            let mut body = serde_json::json!({"tools": two_tools()});
            apply_tool_choice(&mut body, Some(&serde_json::json!(s))).unwrap();
            assert_eq!(body["tool_choice"], serde_json::json!(s), "{s}");
            assert_eq!(body["tools"], two_tools(), "{s}");
        }
    }

    #[test]
    fn apply_tool_choice_none_keeps_tools_out_of_the_prompt() {
        let mut body = serde_json::json!({"tools": two_tools()});
        apply_tool_choice(&mut body, Some(&serde_json::json!("none"))).unwrap();
        assert!(body.get("tools").is_none(), "{body}");
        assert!(body.get("tool_choice").is_none(), "{body}");
    }

    #[test]
    fn apply_tool_choice_named_narrows_tools_and_requires() {
        let mut body = serde_json::json!({"tools": two_tools()});
        let choice = serde_json::json!({"type": "function", "function": {"name": "get_time"}});
        apply_tool_choice(&mut body, Some(&choice)).unwrap();
        assert_eq!(body["tool_choice"], serde_json::json!("required"));
        assert_eq!(
            body["tools"],
            serde_json::json!([{"type": "function", "function": {"name": "get_time"}}])
        );
    }

    #[test]
    fn apply_tool_choice_without_tools_only_named_errors() {
        // string forms are inert without tools but still validate/forward;
        // a named choice can never resolve — that is a caller bug, not a no-op
        for s in ["auto", "none", "required"] {
            let mut body = serde_json::json!({});
            apply_tool_choice(&mut body, Some(&serde_json::json!(s))).unwrap();
        }
        let mut body = serde_json::json!({});
        let choice = serde_json::json!({"type": "function", "function": {"name": "get_time"}});
        let e = apply_tool_choice(&mut body, Some(&choice)).unwrap_err();
        assert!(e.contains("no tools"), "{e}");
    }

    #[test]
    fn apply_tool_choice_unknown_name_errors() {
        let mut body = serde_json::json!({"tools": two_tools()});
        let choice = serde_json::json!({"type": "function", "function": {"name": "nope"}});
        let e = apply_tool_choice(&mut body, Some(&choice)).unwrap_err();
        assert!(e.contains("'nope'"), "{e}");
        assert!(e.contains("not in tools"), "{e}");
    }

    #[test]
    fn apply_tool_choice_bogus_string_errors() {
        let mut body = serde_json::json!({"tools": two_tools()});
        let e = apply_tool_choice(&mut body, Some(&serde_json::json!("sometimes"))).unwrap_err();
        assert!(e.contains("sometimes"), "{e}");
    }

    #[test]
    fn apply_tool_choice_malformed_choice_errors() {
        // malformed objects, a non-string/object scalar, and an object whose
        // named function is absent from `tools` all fail loudly
        for bad in [
            serde_json::json!({}),
            serde_json::json!({"type": "function"}),
            serde_json::json!({"function": {"name": "get_time"}}),
            serde_json::json!({"type": "function", "function": {"name": ""}}),
            serde_json::json!(42),
            serde_json::json!(true),
        ] {
            let mut body = serde_json::json!({"tools": two_tools()});
            assert!(apply_tool_choice(&mut body, Some(&bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn resolve_llama_bin_prefers_flag_then_env_then_path() {
        let dir = tempfile::tempdir().unwrap();
        let flag_bin = dir.path().join("flag-bin");
        let env_bin = dir.path().join("env-bin");
        let path_bin = dir.path().join(if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        });
        for p in [&flag_bin, &env_bin, &path_bin] {
            std::fs::write(p, b"x").unwrap();
        }
        let env = Some(OsString::from(&env_bin));
        let path = Some(std::env::join_paths([dir.path()]).unwrap());
        // flag wins over env and PATH
        assert_eq!(
            resolve_llama_bin(Some(flag_bin.to_str().unwrap()), env.clone(), path.clone()).unwrap(),
            flag_bin
        );
        // env wins over PATH
        assert_eq!(
            resolve_llama_bin(None, env.clone(), path.clone()).unwrap(),
            env_bin
        );
        // PATH lookup
        assert_eq!(resolve_llama_bin(None, None, path).unwrap(), path_bin);
        // nothing anywhere -> error naming all three sources
        let err = resolve_llama_bin(None, None, Some(OsString::from("/nonexistent"))).unwrap_err();
        assert!(
            err.contains("--llama-bin") && err.contains("CASCADIA_LLAMA_BIN"),
            "{err}"
        );
        assert!(err.contains("build-llama-stream.sh"), "{err}");
        // an explicit path that does not exist errors instead of falling through
        assert!(resolve_llama_bin(Some("/nonexistent/bin"), env, None)
            .is_err_and(|e| e.contains("--llama-bin")));
    }

    #[cfg(unix)]
    #[test]
    fn relative_binary_sources_launch_exact_selected_file() {
        use std::os::unix::fs::PermissionsExt;
        // exec of a script this process just wrote can fail with ETXTBSY: a
        // parallel test that forks while our write fd is open hands its child a
        // copy of that fd until the child's own exec closes it. Retry only that
        // error, briefly; anything else fails the test as before.
        fn run_exact(path: &std::path::Path) -> std::process::Output {
            for _ in 0..50 {
                match Command::new(path).env("PATH", "/nonexistent").output() {
                    Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    other => return other.unwrap(),
                }
            }
            panic!("{} stayed ETXTBSY for 1 s", path.display());
        }
        let cwd = std::env::current_dir().unwrap();
        let dir = tempfile::Builder::new()
            .prefix("relative-llama-")
            .tempdir_in(&cwd)
            .unwrap();
        let bin = dir.path().join("llama-server");
        std::fs::write(&bin, "#!/bin/sh\nprintf 'exact-selected-binary'\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let relative = bin.strip_prefix(&cwd).unwrap();
        let relative_dir = dir.path().strip_prefix(&cwd).unwrap();
        for resolved in [
            resolve_llama_bin(Some(relative.to_str().unwrap()), None, None).unwrap(),
            resolve_llama_bin(None, Some(relative.as_os_str().to_owned()), None).unwrap(),
            resolve_llama_bin(None, None, Some(relative_dir.as_os_str().to_owned())).unwrap(),
        ] {
            assert!(resolved.is_absolute());
            let output = run_exact(&resolved);
            assert!(output.status.success());
            assert_eq!(output.stdout, b"exact-selected-binary");
        }
        // A bare filename passes is_file(), but Command would search PATH
        // rather than this working directory if resolution left it relative.
        let mut bare = tempfile::Builder::new()
            .prefix("bare-llama-")
            .tempfile_in(&cwd)
            .unwrap();
        bare.write_all(b"#!/bin/sh\nprintf 'exact-bare-binary'\n")
            .unwrap();
        bare.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o755))
            .unwrap();
        let bare = bare.into_temp_path(); // close the writable fd before exec
        let resolved = resolve_llama_bin(
            Some(bare.file_name().unwrap().to_str().unwrap()),
            None,
            None,
        )
        .unwrap();
        assert!(resolved.is_absolute());
        let output = run_exact(&resolved);
        assert!(output.status.success());
        assert_eq!(output.stdout, b"exact-bare-binary");
    }

    #[test]
    fn host_layer_args_only_with_a_regex() {
        assert!(llama_host_layer_args(None).is_empty());
        assert!(llama_host_layer_args(Some("  ")).is_empty());
        assert_eq!(
            llama_host_layer_args(Some(r"blk\.(6[2-4])\..*")),
            ["--load-mode", "none", "-ot", r"blk\.(6[2-4])\..*=SYCL_Host"]
        );
        // the override syntax's own separators cannot be part of the pattern
        assert!(llama_host_layer_args(Some("a=b")).is_empty());
        assert!(llama_host_layer_args(Some("a,b")).is_empty());
    }

    #[test]
    fn llama_device_args_maps_cascadia_devices() {
        let (a, ngl) = llama_device_args("GPU", 99);
        assert_eq!(a, ["--device", "SYCL0"]);
        assert_eq!(ngl, 99);
        let (a, ngl) = llama_device_args("GPU.1", 99);
        assert_eq!(a, ["--device", "SYCL1"]);
        assert_eq!(ngl, 99);
        for cpu in ["CPU", "cpu", "Cpu"] {
            let (a, ngl) = llama_device_args(cpu, 99);
            assert_eq!(a, ["--device", "none"], "{cpu}");
            assert_eq!(ngl, 0, "{cpu}");
        }
        for verbatim in ["SYCL1", "Vulkan0", "SYCL0,SYCL1", "GPU.x"] {
            let (a, ngl) = llama_device_args(verbatim, 12);
            assert_eq!(a, ["--device", verbatim], "{verbatim}");
            assert_eq!(ngl, 12, "{verbatim}");
        }
    }

    #[test]
    fn probe_stream_weights_detects_marker() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("llama-server");
        // marker inside the binary itself
        std::fs::write(&bin, b"bin GGML_STREAM_WEIGHTS").unwrap();
        assert_eq!(
            probe_stream_weights(&bin).unwrap(),
            StreamWeightsSupport::Present
        );

        // marker only in libggml-base next to the binary
        std::fs::write(&bin, b"bin").unwrap();
        std::fs::write(
            dir.path().join("libggml-base.so"),
            b"lib GGML_STREAM_WEIGHTS",
        )
        .unwrap();
        assert_eq!(
            probe_stream_weights(&bin).unwrap(),
            StreamWeightsSupport::Present
        );

        // libggml-base present, marker nowhere -> hard error
        std::fs::write(dir.path().join("libggml-base.so"), b"lib").unwrap();
        let err = probe_stream_weights(&bin).unwrap_err();
        assert!(err.contains("no weight-streaming support"), "{err}");

        // no libggml-base, no marker -> Unknown (warn and continue)
        std::fs::remove_file(dir.path().join("libggml-base.so")).unwrap();
        assert_eq!(
            probe_stream_weights(&bin).unwrap(),
            StreamWeightsSupport::Unknown
        );
    }

    #[test]
    fn probes_match_sycl_and_base_lib_names_on_both_oses() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("llama-server");
        std::fs::write(&bin, b"bin").unwrap();

        // the 0002 marker lives in libggml-sycl (the SYCL backend lib)
        std::fs::write(
            dir.path().join("libggml-sycl.so.0.19.0"),
            b"lib GGML_STREAM_EXPERT_CACHE_MB",
        )
        .unwrap();
        assert!(probe_expert_streaming(&bin));
        // and a 0001-only sycl lib answers "no 0002"
        std::fs::write(
            dir.path().join("libggml-sycl.so.0.19.0"),
            b"lib GGML_STREAM_WEIGHTS",
        )
        .unwrap();
        assert!(!probe_expert_streaming(&bin));
        // but the 0001 probe still reads it as a stream lib
        assert_eq!(
            probe_stream_weights(&bin).unwrap(),
            StreamWeightsSupport::Present
        );

        // Windows-style names: ggml-sycl.dll / ggml-base.dll
        std::fs::remove_file(dir.path().join("libggml-sycl.so.0.19.0")).unwrap();
        std::fs::write(
            dir.path().join("ggml-sycl.dll"),
            b"lib GGML_STREAM_EXPERT_CACHE_MB",
        )
        .unwrap();
        assert!(probe_expert_streaming(&bin));
        std::fs::remove_file(dir.path().join("ggml-sycl.dll")).unwrap();
        assert!(!probe_expert_streaming(&bin));

        // a ggml lib without the marker counts as "found" -> hard error
        std::fs::write(dir.path().join("libggml-sycl.so"), b"lib").unwrap();
        assert!(probe_stream_weights(&bin).is_err());
        std::fs::remove_file(dir.path().join("libggml-sycl.so")).unwrap();
        // unrelated libs are not scanned
        std::fs::write(dir.path().join("libggml-cpu.so"), b"lib").unwrap();
        assert_eq!(
            probe_stream_weights(&bin).unwrap(),
            StreamWeightsSupport::Unknown
        );
    }

    #[test]
    fn auto_load_timeout_scales_with_model_size() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("m.gguf");
        let f = std::fs::File::create(&model).unwrap();
        f.set_len(2 << 30).unwrap(); // 2 GiB sparse
        assert_eq!(auto_load_timeout(&model), Duration::from_secs(60 + 16));
        // unreadable metadata -> fixed 300 s
        assert_eq!(
            auto_load_timeout(Path::new("/nonexistent/m.gguf")),
            Duration::from_secs(300)
        );
    }

    #[test]
    fn extra_args_rejects_reserved_flags() {
        for arg in [
            "-m",
            "--model",
            "--model-url",
            "-mu",
            "-hf",
            "--host",
            "--port",
            "--device",
            "-dev",
            "-ngl",
            "--gpu-layers",
            "-c",
            "--ctx-size",
        ] {
            let err = validate_extra_args(&[arg.to_string()], false).unwrap_err();
            assert!(err.contains(arg), "{err}");
        }
        // the <flag>=<value> form shadows just the same
        let err = validate_extra_args(&["--port=1".to_string()], false).unwrap_err();
        assert!(err.contains("--port"), "{err}");
        let err = validate_extra_args(&["-c=8192".to_string()], false).unwrap_err();
        assert!(err.contains("--llama-ctx"), "{err}");
    }

    #[test]
    fn extra_args_allows_non_reserved() {
        assert!(validate_extra_args(
            &[
                "-ctk".into(),
                "q8_0".into(),
                "-fa".into(),
                "on".into(),
                "--no-jinja".into(),
            ],
            false
        )
        .is_ok());
        assert!(validate_extra_args(&[], false).is_ok());
    }

    #[test]
    fn extra_args_underscore_spelling_is_still_reserved() {
        // llama-server reads `--ctx_size` as `--ctx-size`
        let err = validate_extra_args(&["--ctx_size".to_string()], false).unwrap_err();
        assert!(err.contains("--llama-ctx"), "{err}");
        let err = validate_extra_args(&["--n_gpu_layers=10".to_string()], false).unwrap_err();
        assert!(err.contains("--llama-ngl"), "{err}");
    }

    #[test]
    fn raw_spec_type_conflicts_only_with_mtp() {
        let sep = vec!["--spec-type".to_string(), "ngram-mod".to_string()];
        let eq = vec!["--spec-type=ngram-mod".to_string()];
        let under = vec!["--spec_type".to_string(), "draft-simple".to_string()];
        for args in [&sep, &eq, &under] {
            let err = validate_extra_args(args, true).unwrap_err();
            assert!(err.contains("--llama-mtp"), "{err}");
            // without --llama-mtp a raw spec type is the user's own choice
            assert!(validate_extra_args(args, false).is_ok(), "{args:?}");
        }
        // other speculative knobs tune MTP and stay allowed
        assert!(validate_extra_args(&["--spec-draft-n-max".into(), "4".into()], true).is_ok());
    }
}

#[cfg(all(test, unix))]
mod unix_tests {
    use super::*;
    use cascadia_types::ChatTurn;
    use std::os::unix::fs::PermissionsExt;

    /// In-process mock of llama-server: accepts one connection, reads the
    /// request, hands it to `respond`, which writes the reply to the socket.
    fn mock_server(
        respond: impl FnOnce(&[u8], &mut TcpStream) + Send + 'static,
    ) -> (u16, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
            let mut reader = BufReader::new(s.try_clone().unwrap());
            let mut req = Vec::new();
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = v.trim().parse().unwrap_or(0);
                }
                req.extend_from_slice(line.as_bytes());
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0u8; content_length];
            let _ = reader.read_exact(&mut body);
            req.extend_from_slice(&body);
            respond(&req, &mut s);
        });
        (port, t)
    }

    fn chunked(payload: &str) -> String {
        format!("{:x}\r\n{}\r\n", payload.len(), payload)
    }

    fn test_engine(port: u16) -> LlamaCppEngine {
        LlamaCppEngine {
            base: format!("http://127.0.0.1:{port}"),
            cfg: Arc::new(cfg_for(PathBuf::from("/bin/true"), 0)),
            proc: SpawnedChild {
                port,
                child: Command::new("sleep").arg("60").spawn().unwrap(),
                stderr_drain: None,
                #[cfg(windows)]
                _job: None,
            },
            pending: Vec::new(),
            active: None,
            active_retry: None,
            rx: None,
            respawn: None,
            closing: Arc::new(AtomicBool::new(false)),
            last_chunk_at: Instant::now(),
            cancelled: Arc::new(AtomicBool::new(false)),
            socket: None,
        }
    }

    fn chat_task() -> GenerationTask {
        let mut t = GenerationTask::new("task-1", "ignored");
        t.messages = vec![ChatTurn {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        }];
        t
    }

    /// Run step() until a final chunk arrives; returns everything collected.
    fn drain(engine: &mut LlamaCppEngine) -> Vec<(TaskId, Chunk)> {
        let mut out = Vec::new();
        for _ in 0..64 {
            let batch = engine.step().unwrap();
            let fin = batch.iter().any(|(_, c)| c.is_final);
            out.extend(batch);
            if fin {
                return out;
            }
        }
        panic!("no final chunk");
    }

    #[test]
    fn engine_streams_chat_chunks_over_chunked_sse() {
        let (port, server) = mock_server(|req, s| {
            let req = String::from_utf8_lossy(req);
            assert!(req.starts_with("POST /v1/chat/completions"), "{req}");
            assert!(req.contains("\"role\":\"user\""), "{req}");
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            for p in [
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":2}}\n",
                "data: [DONE]\n",
            ] {
                s.write_all(chunked(p).as_bytes()).unwrap();
            }
            s.write_all(b"0\r\n\r\n").unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        let texts: Vec<&str> = chunks.iter().map(|(_, c)| c.text.as_str()).collect();
        assert_eq!(texts, ["Hello", " world", ""]);
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final);
        assert_eq!(last.finish_reason, Some(FinishReason::Stop));
        assert_eq!(last.prompt_tokens, Some(11));
        assert_eq!(last.completion_tokens, Some(2));
        let mut count = 0;
        for (_, chunk) in &chunks {
            chunk.accumulate_tokens(&mut count);
        }
        assert_eq!(count, 2);
        server.join().unwrap();
    }

    /// llama-server sends one partial result per generated token, but its
    /// chat stream turns each into zero or more SSE events (a held stop
    /// prefix or a split UTF-8 character sends none; the first token sends
    /// the role delta too), so events are not tokens. With
    /// `timings_per_token` every partial's last event carries the running
    /// `timings.predicted_n`: each content chunk counts the tokens generated
    /// since the previous one (reasoning-only events included), and the
    /// first one carries the prompt count, so the API's window cut sees the
    /// real totals as the answer streams.
    #[test]
    fn engine_counts_tokens_from_per_token_timings() {
        let (port, server) = mock_server(|req, s| {
            let req = String::from_utf8_lossy(req);
            assert!(req.contains("\"timings_per_token\":true"), "{req}");
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            for p in [
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}],\"timings\":{\"prompt_n\":4,\"predicted_n\":1}}\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}],\"timings\":{\"prompt_n\":4,\"predicted_n\":2}}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"lo wor\"}}],\"timings\":{\"prompt_n\":4,\"predicted_n\":5}}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"ld\"}}],\"timings\":{\"prompt_n\":4,\"predicted_n\":6}}\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"prompt_n\":4,\"predicted_n\":6}}\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":6}}\n",
                "data: [DONE]\n",
            ] {
                s.write_all(chunked(p).as_bytes()).unwrap();
            }
            s.write_all(b"0\r\n\r\n").unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        let tokens: Vec<(&str, u32, Option<u32>)> = chunks
            .iter()
            .map(|(_, c)| c)
            .filter(|c| !c.is_final && !c.is_progress())
            .map(|c| (c.text.as_str(), c.token_count(), c.prompt_tokens))
            .collect();
        assert_eq!(
            tokens,
            [("Hel", 1, Some(4)), ("lo wor", 4, None), ("ld", 1, None)],
            "the reasoning token lands on the next content chunk"
        );
        // Running total before the final chunk = what llama-server reports.
        let mut count = 0;
        for (_, chunk) in chunks.iter().filter(|(_, c)| !c.is_final) {
            chunk.accumulate_tokens(&mut count);
        }
        assert_eq!(count, 6);
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final);
        assert_eq!(last.completion_tokens, Some(6));
        last.accumulate_tokens(&mut count);
        assert_eq!(count, 6, "the final total replaces, never adds");
        server.join().unwrap();
    }

    /// Tool calls stream as text, but the tokens they took ride the final
    /// chunk: on a call chunk, they could make the API's context-window cut
    /// end the answer there, without the calls after it and the real finish
    /// reason. The total stays what llama-server reports, with a `[DONE]`
    /// line and without one.
    #[test]
    fn engine_sends_the_tokens_of_tool_calls_on_the_final_chunk() {
        for (done, finish, want) in [
            (true, "tool_calls", FinishReason::Stop),
            (true, "length", FinishReason::Length),
            (false, "tool_calls", FinishReason::Stop),
            (false, "length", FinishReason::Length),
        ] {
            let (port, server) = mock_server(move |_req, s| {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                s.write_all(head.as_bytes()).unwrap();
                let event = |delta: serde_json::Value, n: u32, finish: Option<&str>| {
                    let v = serde_json::json!({
                        "choices": [{"delta": delta, "finish_reason": finish}],
                        "timings": {"prompt_n": 300, "predicted_n": n}});
                    format!("data: {v}\n")
                };
                let call = |i: u32, city: &str| {
                    let args = serde_json::json!({ "city": city }).to_string();
                    serde_json::json!({"tool_calls": [{"index": i,
                        "function": {"name": "get_weather", "arguments": args}}]})
                };
                let mut events = vec![
                    event(serde_json::json!({"content": "Let me check."}), 10, None),
                    event(call(0, "Paris"), 75, None),
                    event(call(1, "Rome"), 150, None),
                    event(serde_json::json!({}), 150, Some(finish)),
                ];
                if done {
                    events.push("data: [DONE]\n".into());
                }
                for p in events {
                    s.write_all(chunked(&p).as_bytes()).unwrap();
                }
                s.write_all(b"0\r\n\r\n").unwrap();
            });
            let mut engine = test_engine(port);
            engine.submit(chat_task()).unwrap();
            let chunks: Vec<Chunk> = drain(&mut engine)
                .into_iter()
                .map(|(_, c)| c)
                .filter(|c| !c.is_progress())
                .collect();
            let case = format!("done={done} {finish}: {chunks:?}");
            let counts: Vec<u32> = chunks.iter().map(Chunk::token_count).collect();
            assert_eq!(counts, [10, 0, 0, 0, 140], "{case}");
            let last = chunks.last().unwrap();
            assert!(last.is_final, "{case}");
            let text: String = chunks.iter().map(|c| c.text.as_str()).collect();
            assert!(
                text.ends_with(
                    r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call><tool_call>{"name":"get_weather","arguments":{"city":"Rome"}}</tool_call>"#
                ),
                "{case}"
            );
            assert_eq!(last.finish_reason, Some(want), "{case}");
            assert_eq!(last.prompt_tokens, Some(300), "{case}");
            let mut total = 0;
            chunks.iter().for_each(|c| c.accumulate_tokens(&mut total));
            assert_eq!(total, 150, "{case}");
            server.join().unwrap();
        }
    }

    /// A temperature nobody set (no request value, flag or model file; a
    /// GGUF model has no generation_config.json) is left out of the request,
    /// so llama-server applies its own default instead of the OpenAI 1; a
    /// set one, 1 included, is sent.
    #[test]
    fn engine_leaves_an_unset_temperature_to_llama_server() {
        for unset in [true, false] {
            let (port, server) = mock_server(move |req, s| {
                let req = String::from_utf8_lossy(req);
                let body: serde_json::Value =
                    serde_json::from_str(req.split("\r\n\r\n").nth(1).unwrap()).unwrap();
                if unset {
                    assert!(body.get("temperature").is_none(), "{req}");
                } else {
                    assert_eq!(body["temperature"], 1.0, "{req}");
                }
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                s.write_all(head.as_bytes()).unwrap();
                for p in [
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
                    "data: [DONE]\n",
                ] {
                    s.write_all(chunked(p).as_bytes()).unwrap();
                }
                s.write_all(b"0\r\n\r\n").unwrap();
            });
            let mut engine = test_engine(port);
            let mut task = chat_task();
            task.temperature = 1.0;
            task.sampling.temperature_unset = unset;
            engine.submit(task).unwrap();
            let chunks = drain(&mut engine);
            assert_eq!(chunks[0].1.text, "ok", "unset={unset}");
            server.join().unwrap();
        }
    }

    #[test]
    fn engine_decodes_multibyte_split_across_chunks() {
        // "é" is 2 UTF-8 bytes; split it across two chunk boundaries to
        // prove the decoder buffers bytes per line, not per chunk
        let (port, server) = mock_server(|_, s| {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"h\u{e9}llo\"}}]}\n";
            let bytes = payload.as_bytes();
            let split = bytes
                .iter()
                .position(|&b| b == 0xC3)
                .expect("multibyte lead byte");
            let a = &bytes[..split + 1]; // ends mid-character (0xC3)
            let b = &bytes[split + 1..]; // starts with the trailing byte
            let frame = |p: &[u8]| {
                let mut f = format!("{:x}\r\n", p.len()).into_bytes();
                f.extend_from_slice(p);
                f.extend_from_slice(b"\r\n");
                f
            };
            s.write_all(&frame(a)).unwrap();
            s.write_all(&frame(b)).unwrap();
            s.write_all(b"0\r\n\r\n").unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        let texts: Vec<&str> = chunks.iter().map(|(_, c)| c.text.as_str()).collect();
        assert_eq!(texts, ["h\u{e9}llo", ""], "no U+FFFD may appear");
        assert!(!texts.iter().any(|t| t.contains('\u{FFFD}')));
        server.join().unwrap();
    }

    /// Submit `task` to a mock child and return the JSON body it received.
    fn captured_chat_body(task: GenerationTask) -> serde_json::Value {
        serde_json::from_str(&captured_chat_text(task)).unwrap()
    }

    /// Submit `task` to a mock child and return the body text it received.
    fn captured_chat_text(task: GenerationTask) -> String {
        let (tx, rx) = std::sync::mpsc::channel();
        let (port, server) = mock_server(move |req, s| {
            let req = String::from_utf8_lossy(req).into_owned();
            let body = req.split_once("\r\n\r\n").map(|(_, b)| b.to_string());
            tx.send(body.unwrap_or_default()).unwrap();
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            for p in [
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
                "data: [DONE]\n",
            ] {
                s.write_all(chunked(p).as_bytes()).unwrap();
            }
            s.write_all(b"0\r\n\r\n").unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(task).unwrap();
        drain(&mut engine);
        server.join().unwrap();
        rx.recv().unwrap()
    }

    #[test]
    fn chat_body_keeps_the_schema_key_order() {
        let schema = r#"{"type":"object","properties":{"thinking":{"type":"string"},"action":{"type":"string"}},"required":["thinking","action"]}"#;
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(schema));
        let text = captured_chat_text(task);
        assert!(text.contains(schema), "{text}");
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["response_format"]["json_schema"]["name"], "response");
    }

    /// The final chunk of a task whose child answers `head` + `body`.
    fn final_chunk_for_reply(head: &'static str, body: &'static str) -> Chunk {
        let (port, server) = mock_server(move |_, s| {
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(body.as_bytes()).unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        server.join().unwrap();
        chunks.last().unwrap().1.clone()
    }

    #[test]
    fn child_400_is_a_rejected_request_with_its_message() {
        let body = r#"{"error":{"code":400,"message":"failed to parse grammar","type":"invalid_request_error"}}"#;
        let head: &'static str = Box::leak(
            format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .into_boxed_str(),
        );
        let c = final_chunk_for_reply(head, body);
        assert!(c.is_final);
        assert!(c.invalid_request, "{c:?}");
        assert_eq!(
            c.error.as_deref(),
            Some("llama-server rejected the request: failed to parse grammar")
        );
    }

    #[test]
    fn child_4xx_without_a_json_error_quotes_the_body() {
        let c = final_chunk_for_reply(
            "HTTP/1.1 422 Unprocessable Entity\r\nTransfer-Encoding: chunked\r\n\r\n",
            "a\r\nbad schema\r\n0\r\n\r\n",
        );
        assert!(c.invalid_request, "{c:?}");
        assert_eq!(
            c.error.as_deref(),
            Some("llama-server rejected the request: bad schema")
        );
    }

    #[test]
    fn child_5xx_408_and_429_stay_backend_errors() {
        for head in [
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\n\r\n",
            "HTTP/1.1 408 Request Timeout\r\nContent-Length: 2\r\n\r\n",
            "HTTP/1.1 429 Too Many Requests\r\nContent-Length: 2\r\n\r\n",
        ] {
            let c = final_chunk_for_reply(head, "{}");
            assert!(!c.invalid_request, "{head}: {c:?}");
            let status = head.split("\r\n").next().unwrap();
            assert_eq!(
                c.error.as_deref(),
                Some(format!("backend error: server {status}").as_str())
            );
        }
    }

    /// A 401, 403 or 404 comes from how the child was set up (an
    /// `--api-key` or `--api-prefix` in its args), not from the request: it
    /// stays a node fault (invalid configuration, which the API answers 503,
    /// or `server_error` on a stream), never a rejected request.
    #[test]
    fn child_401_403_and_404_are_setup_faults_not_rejected_requests() {
        for (status, body, want) in [
            (
                "401 Unauthorized",
                r#"{"error":{"message":"Invalid API Key","type":"authentication_error","code":401}}"#,
                "invalid configuration: Invalid API Key",
            ),
            (
                "403 Forbidden",
                "{}",
                "invalid configuration: llama-server refused the request: HTTP/1.1 403 Forbidden",
            ),
            (
                "404 Not Found",
                r#"{"error":{"message":"File Not Found","type":"not_found_error","code":404}}"#,
                "invalid configuration: File Not Found",
            ),
        ] {
            let head: &'static str = Box::leak(
                format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .into_boxed_str(),
            );
            let c = final_chunk_for_reply(head, body);
            assert!(c.is_final, "{status}: {c:?}");
            assert!(!c.invalid_request, "{status}: {c:?}");
            assert_eq!(c.error.as_deref(), Some(want), "{status}");
        }
    }

    #[test]
    fn child_error_message_prefers_error_message_and_caps_raw_text() {
        assert_eq!(
            child_error_message(br#"{"error":{"message":"nope"}}"#),
            "nope"
        );
        assert_eq!(
            child_error_message(br#"{"error":"flat"}"#),
            r#"{"error":"flat"}"#
        );
        let long = "x".repeat(1000);
        assert_eq!(child_error_message(long.as_bytes()).chars().count(), 300);
        assert_eq!(child_error_message(b"  \n"), "");
    }

    /// A mock child that answers its n-th connection with `replies[n]` (the
    /// whole raw HTTP response). It keeps accepting until `stop` is set and
    /// then returns the request bodies it received, in order; a connection
    /// past the last reply is recorded and closed without an answer.
    fn mock_server_replies(
        replies: Vec<String>,
    ) -> (u16, Arc<AtomicBool>, std::thread::JoinHandle<Vec<String>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.set_nonblocking(true).unwrap();
        let port = l.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let t = std::thread::spawn(move || {
            let mut bodies = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(30);
            while !stop2.load(Ordering::Relaxed) && Instant::now() < deadline {
                let mut s = match l.accept() {
                    Ok((s, _)) => s,
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                };
                s.set_nonblocking(false).unwrap();
                let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
                let mut reader = BufReader::new(s.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut sent_request = false;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    sent_request = true;
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_length = v.trim().parse().unwrap_or(0);
                    }
                }
                if !sent_request {
                    continue; // connected and closed without a request
                }
                let mut body = vec![0u8; content_length];
                let _ = reader.read_exact(&mut body);
                if let Some(reply) = replies.get(bodies.len()) {
                    s.write_all(reply.as_bytes()).unwrap();
                }
                bodies.push(String::from_utf8_lossy(&body).into_owned());
            }
            bodies
        });
        (port, stop, t)
    }

    /// llama-server's JSON error reply with `status` and `message`.
    fn error_reply(status: &str, message: &str) -> String {
        let body = serde_json::json!({
            "error": {"code": 400, "message": message, "type": "invalid_request_error"}
        })
        .to_string();
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// A streamed 200 whose answer is `text`.
    fn ok_reply(text: &str) -> String {
        let mut r = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_string();
        let delta = serde_json::json!({"choices":[{"delta":{"content": text}}]});
        for p in [
            format!("data: {delta}\n"),
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n".to_string(),
            "data: [DONE]\n".to_string(),
        ] {
            r.push_str(&chunked(&p));
        }
        r.push_str("0\r\n\r\n");
        r
    }

    /// Held by the tests that read or move the `schema_rejected` counter,
    /// so one test's count is not moved by another running in parallel.
    static SCHEMA_REJECTED_COUNTER: Mutex<()> = Mutex::new(());

    fn schema_rejected_count() -> u64 {
        cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
            .with_label_values(&[cascadia_metrics::UnenforcedReason::SchemaRejected.as_str()])
            .get()
    }

    const TOOL_SCHEMA: &str = r#"{"type":"array","items":{"type":"object","properties":{"name":{"const":"get_weather"}},"required":["name"]},"minItems":1}"#;

    /// What a task run against a scripted child produced.
    struct Run {
        chunks: Vec<(TaskId, Chunk)>,
        /// The request bodies the child got, in order.
        bodies: Vec<String>,
        /// How much the `schema_rejected` counter grew meanwhile.
        counted: u64,
    }

    /// Run `task` against a child answering `replies` in order.
    fn run_against(task: GenerationTask, replies: Vec<String>) -> Run {
        let _counter = SCHEMA_REJECTED_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = schema_rejected_count();
        let (port, stop, server) = mock_server_replies(replies);
        let mut engine = test_engine(port);
        engine.submit(task).unwrap();
        let chunks = drain(&mut engine);
        // a retry, if any, has connected by the time the final chunk is out
        std::thread::sleep(Duration::from_millis(50));
        stop.store(true, Ordering::Relaxed);
        let bodies = server.join().unwrap();
        Run {
            chunks,
            bodies,
            counted: schema_rejected_count() - before,
        }
    }

    #[test]
    fn best_effort_grammar_is_forwarded_as_response_format() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        let dropped = task.grammar_dropped.clone();
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(task, vec![ok_reply("[]")]);
        assert!(!dropped.get());
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        assert!(bodies[0].contains(TOOL_SCHEMA), "{}", bodies[0]);
        let body: serde_json::Value = serde_json::from_str(&bodies[0]).unwrap();
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["name"], "response");
        assert_eq!(
            body["response_format"]["json_schema"]["schema"],
            serde_json::from_str::<serde_json::Value>(TOOL_SCHEMA).unwrap()
        );
        assert!(chunks.iter().all(|(_, c)| c.error.is_none()), "{chunks:?}");
        assert_eq!(counted, 0);
    }

    #[test]
    fn best_effort_grammar_refused_by_the_child_is_retried_without_it() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        let dropped = task.grammar_dropped.clone();
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", "failed to parse grammar"),
                ok_reply("Sunny."),
            ],
        );
        // Recorded on the task, for its final chunk.
        assert!(dropped.get());
        assert_eq!(bodies.len(), 2, "{bodies:?}");
        let first: serde_json::Value = serde_json::from_str(&bodies[0]).unwrap();
        assert!(first.get("response_format").is_some(), "{}", bodies[0]);
        let second: serde_json::Value = serde_json::from_str(&bodies[1]).unwrap();
        assert!(second.get("response_format").is_none(), "{}", bodies[1]);
        // the resent request is the same request otherwise
        let mut first = first;
        first.as_object_mut().unwrap().remove("response_format");
        assert_eq!(first, second);
        let texts: String = chunks.iter().map(|(_, c)| c.text.as_str()).collect();
        assert_eq!(texts, "Sunny.");
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final);
        assert!(last.error.is_none() && !last.invalid_request, "{last:?}");
        assert_eq!(last.finish_reason, Some(FinishReason::Stop));
        assert_eq!(counted, 1);
    }

    /// A tool-call grammar travels as `response_format` like a json one, so
    /// with thinking off it caps reasoning at 0 too, and the resend without
    /// the grammar keeps the cap: thinking is still off.
    #[test]
    fn a_tool_call_grammar_with_thinking_off_caps_reasoning_on_both_sends() {
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(TOOL_SCHEMA),
        );
        task.enable_thinking = false;
        task.tools = Some(serde_json::json!([{"type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}}]));
        let Run { bodies, .. } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", "failed to parse grammar"),
                ok_reply("Sunny."),
            ],
        );
        assert_eq!(bodies.len(), 2, "{bodies:?}");
        for (i, text) in bodies.iter().enumerate() {
            let body: serde_json::Value = serde_json::from_str(text).unwrap();
            assert_eq!(body["reasoning_budget_tokens"], 0, "send {i}: {text}");
            assert_eq!(
                body["response_format"].is_object(),
                i == 0,
                "send {i}: {text}"
            );
        }
    }

    #[test]
    fn names_the_constraint_matches_grammar_and_schema_refusals() {
        for body in [
            r#"{"error":{"message":"failed to parse grammar"}}"#,
            r#"{"error":{"message":"JSON Schema conversion failed"}}"#,
            r#"{"error":{"message":"Unrecognized json_schema"}}"#,
            r#"{"error":{"message":"Failed to initialize samplers"}}"#,
        ] {
            assert!(
                names_the_constraint(&child_error_message(body.as_bytes())),
                "{body}"
            );
        }
        for message in [
            r#"Failed to parse tools: bad type; tools = [{"$schema":"x"}]"#,
            "failed to parse messages: oops; messages = [] grammar",
            r#"unexpected input; tools = [{"$schema":"x"}]"#,
            "unexpected input; messages = [{\"content\":\"a grammar\"}]",
        ] {
            assert!(!names_the_constraint(message), "{message}");
        }
        assert!(!names_the_constraint(
            "the request exceeds the available context size"
        ));
    }

    #[test]
    fn request_socket_refuses_a_new_connection_once_closed() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let live = RequestSocket::new(None);
        assert!(live.replace(&a));
        live.close();
        let b = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        assert!(!live.replace(&b), "a cancelled request must not resend");
    }

    #[test]
    fn best_effort_fallback_is_tried_once() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", "JSON schema conversion failed"),
                error_reply(
                    "400 Bad Request",
                    "Failed to initialize samplers: bad grammar",
                ),
            ],
        );
        assert_eq!(bodies.len(), 2, "{bodies:?}");
        let last = &chunks.last().unwrap().1;
        assert!(last.invalid_request, "{last:?}");
        assert_eq!(
            last.error.as_deref(),
            Some("llama-server rejected the request: Failed to initialize samplers: bad grammar")
        );
        assert_eq!(counted, 1);
    }

    #[test]
    fn non_best_effort_refusal_is_unchanged() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(TOOL_SCHEMA));
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", "failed to parse grammar"),
                ok_reply("unreachable"),
            ],
        );
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final && last.invalid_request, "{last:?}");
        assert_eq!(
            last.error.as_deref(),
            Some("llama-server rejected the request: failed to parse grammar")
        );
        assert_eq!(counted, 0);
    }

    /// A timeout or rate limit is never a schema refusal, even when its
    /// message names the schema: the request is not resent without the
    /// constraint, and it ends as a backend error, not a rejection.
    #[test]
    fn best_effort_timeout_or_rate_limit_naming_the_schema_is_not_resent() {
        for status in ["408 Request Timeout", "429 Too Many Requests"] {
            let task = chat_task().with_grammar(
                cascadia_types::GrammarSpec::best_effort_json_schema(TOOL_SCHEMA),
            );
            let Run {
                chunks,
                bodies,
                counted,
            } = run_against(
                task,
                vec![
                    error_reply(status, "timed out converting the JSON schema to a grammar"),
                    ok_reply("unreachable"),
                ],
            );
            assert_eq!(bodies.len(), 1, "{status}: {bodies:?}");
            let last = &chunks.last().unwrap().1;
            assert!(last.is_final && !last.invalid_request, "{status}: {last:?}");
            assert_eq!(
                last.error.as_deref(),
                Some(format!("backend error: server HTTP/1.1 {status}").as_str()),
                "{status}"
            );
            assert_eq!(counted, 0, "{status}");
        }
    }

    #[test]
    fn best_effort_refusal_not_about_the_schema_is_unchanged() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", "the request exceeds the context size"),
                ok_reply("unreachable"),
            ],
        );
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        let last = &chunks.last().unwrap().1;
        assert!(last.invalid_request, "{last:?}");
        assert_eq!(
            last.error.as_deref(),
            Some("llama-server rejected the request: the request exceeds the context size")
        );
        assert_eq!(counted, 0);
    }

    #[test]
    fn best_effort_request_whose_tools_fail_to_parse_is_unchanged() {
        let message = r#"Failed to parse tools: unsupported type; tools = [{"type":"function","function":{"name":"f","parameters":{"$schema":"http://json-schema.org/draft-07/schema#"}}}]"#;
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        let Run {
            chunks,
            bodies,
            counted,
        } = run_against(
            task,
            vec![
                error_reply("400 Bad Request", message),
                ok_reply("unreachable"),
            ],
        );
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final && last.invalid_request, "{last:?}");
        assert_eq!(
            last.error.as_deref(),
            Some(format!("llama-server rejected the request: {message}").as_str())
        );
        assert_eq!(counted, 0);
    }

    #[test]
    fn best_effort_request_cancelled_before_the_resend_is_not_resent() {
        let _counter = SCHEMA_REJECTED_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = schema_rejected_count();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (refusing, refusing_rx) = std::sync::mpsc::channel();
        let (cancelled, cancelled_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut reader = BufReader::new(s.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
            }
            // A refusal naming the grammar whose body never completes: the
            // reader waits for the rest until the cancel shuts it down.
            let part = r#"{"error":{"message":"failed to parse grammar"#;
            let head = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(part.as_bytes()).unwrap();
            refusing.send(()).unwrap();
            cancelled_rx.recv().unwrap();
            // Any later connection that carries a request is a resend.
            l.set_nonblocking(true).unwrap();
            let mut resent = 0;
            let deadline = Instant::now() + Duration::from_millis(300);
            while Instant::now() < deadline {
                match l.accept() {
                    Ok((c, _)) => {
                        c.set_nonblocking(false).unwrap();
                        let _ = c.set_read_timeout(Some(Duration::from_millis(200)));
                        let mut line = String::new();
                        if BufReader::new(c).read_line(&mut line).unwrap_or(0) > 0 {
                            resent += 1;
                        }
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
            resent
        });
        let mut engine = test_engine(port);
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        engine.submit(task).unwrap();
        // start the stream, then let the reader take the partial refusal
        let _ = engine.step().unwrap();
        refusing_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the child got the request");
        std::thread::sleep(Duration::from_millis(100));
        engine.cancel(&"task-1".to_string());
        cancelled.send(()).unwrap();
        assert_eq!(server.join().unwrap(), 0, "a cancelled request was resent");
        assert_eq!(schema_rejected_count(), before);
    }

    /// A child that goes silent on the resend without the grammar (wedged,
    /// as in a schema conversion) is stalled out and killed like any other:
    /// the request ends with the stall error and is not sent a third time.
    #[test]
    fn a_stall_during_the_resend_kills_the_child_and_does_not_resend_again() {
        // The resend counts schema_rejected: hold the counter's lock.
        let _counter = SCHEMA_REJECTED_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (resent, resent_rx) = std::sync::mpsc::channel();
        let read_request = |s: &TcpStream| {
            let mut reader = BufReader::new(s.try_clone().unwrap());
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_length];
            let _ = reader.read_exact(&mut body);
        };
        let server = std::thread::spawn(move || {
            let (mut first, _) = l.accept().unwrap();
            read_request(&first);
            first
                .write_all(error_reply("400 Bad Request", "failed to parse grammar").as_bytes())
                .unwrap();
            // The resend: read it, then answer nothing until the client goes.
            let (mut second, _) = l.accept().unwrap();
            read_request(&second);
            resent.send(()).unwrap();
            let _ = second.set_read_timeout(Some(Duration::from_secs(30)));
            let mut buf = [0u8; 64];
            let _ = second.read(&mut buf);
            // Any later connection that carries a request is a second resend.
            l.set_nonblocking(true).unwrap();
            let mut again = 0;
            let deadline = Instant::now() + Duration::from_millis(300);
            while Instant::now() < deadline {
                match l.accept() {
                    Ok((c, _)) => {
                        c.set_nonblocking(false).unwrap();
                        let _ = c.set_read_timeout(Some(Duration::from_millis(200)));
                        let mut line = String::new();
                        if BufReader::new(c).read_line(&mut line).unwrap_or(0) > 0 {
                            again += 1;
                        }
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
            again
        });
        let mut engine = test_engine(port);
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            TOOL_SCHEMA,
        ));
        engine.submit(task).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let out = engine.step().unwrap();
            assert!(out.iter().all(|(_, c)| c.is_progress()), "{out:?}");
            if resent_rx.try_recv().is_ok() {
                break;
            }
            assert!(Instant::now() < deadline, "the request was never resent");
        }
        engine.last_chunk_at = Instant::now() - STALL_LIMIT;
        let out = engine.step().unwrap();
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].1.is_final);
        assert!(
            out[0].1.error.as_deref().unwrap().contains("stalled"),
            "{:?}",
            out[0].1
        );
        assert!(engine.active.is_none());
        assert!(engine.proc.exited(), "the stalled child must be killed");
        // Nothing is left to run: no requeue onto a respawned child.
        assert!(engine.pending.is_empty());
        assert_eq!(server.join().unwrap(), 0, "the request was resent again");
    }

    #[test]
    fn grammar_that_is_not_json_is_refused_at_submit() {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema("{not json"));
        let mut engine = test_engine(1);
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(m.starts_with("response_format json_schema: "), "{m}")
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    fn grammar(body: serde_json::Value) -> cascadia_types::GrammarSpec {
        cascadia_types::GrammarSpec::json_schema(body.to_string())
    }

    fn list_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object", "properties": {"head": {"$ref": "#/$defs/Node"}},
            "$defs": {"Node": {"type": "object", "properties": {"next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}}}},
        })
    }

    /// llama-server is sent the schema and each tool's `parameters` with
    /// every `$ref` replaced by its target (a cycle by a ref to a hoisted
    /// copy), never a ref the client wrote.
    #[test]
    fn submit_sends_schemas_with_their_refs_inlined() {
        let mut task = chat_task().with_grammar(grammar(serde_json::json!({
            "$defs": {"B": {"type": "integer"}},
            "type": "object", "properties": {"b": {"$ref": "#/$defs/B"}},
        })));
        task.tools = Some(serde_json::json!([
            {"type": "function", "function": {"name": "f", "parameters": list_schema()}},
            {"type": "function", "function": {"name": "g"}},
        ]));
        let mut engine = test_engine(1);
        engine.submit(task).unwrap();
        let sent = &engine.pending[0];
        let body: serde_json::Value =
            serde_json::from_str(&sent.grammar.as_ref().unwrap().body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"type": "object", "properties": {"b": {"type": "integer"}}})
        );
        let params = &sent.tools.as_ref().unwrap()[0]["function"]["parameters"];
        assert_eq!(
            params["properties"]["head"]["$ref"],
            "#/$defs/__cascadia_t0r0x"
        );
        assert!(params["$defs"].get("Node").is_none(), "{params}");
    }

    /// A ref that can't be inlined, and (without `--jinja`) a recursive
    /// schema, are refused at submit, in `response_format` and in tools.
    #[test]
    fn submit_refuses_a_schema_it_cannot_inline() {
        let remote =
            serde_json::json!({"properties": {"a": {"$ref": "https://example.com/a.json"}}});
        let mut engine = test_engine(1);
        match engine.submit(chat_task().with_grammar(grammar(remote.clone()))) {
            Err(EngineError::InvalidConfig(m)) => assert!(
                m.starts_with(r#"response_format json_schema: $ref "https://example.com/a.json""#),
                "{m}"
            ),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        let mut task = chat_task();
        task.tools = Some(
            serde_json::json!([{"type": "function", "function": {"name": "f", "parameters": remote}}]),
        );
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(m.starts_with("tools[0].function.parameters: $ref "), "{m}")
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        let mut cfg = cfg_for(PathBuf::from("/bin/true"), 0);
        cfg.extra_args = vec!["--no-jinja".into()];
        engine.cfg = Arc::new(cfg);
        match engine.submit(chat_task().with_grammar(grammar(list_schema()))) {
            Err(EngineError::InvalidConfig(m)) => assert!(m.contains("recursive"), "{m}"),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    /// Inlining is decided on the parsed value: a key written `"\u0024ref"`
    /// is a `$ref` too, in `response_format` and in a tool.
    #[test]
    fn an_escaped_ref_key_is_inlined_too() {
        let escaped = r##"{"$defs":{"B":{"type":"integer"}},"type":"object","properties":{"b":{"\u0024ref":"#/$defs/B"}}}"##;
        let mut task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(escaped));
        let params: serde_json::Value = serde_json::from_str(escaped).unwrap();
        task.tools = Some(
            serde_json::json!([{"type": "function", "function": {"name": "f", "parameters": params}}]),
        );
        let mut engine = test_engine(1);
        engine.submit(task).unwrap();
        let sent = &engine.pending[0];
        let body: serde_json::Value =
            serde_json::from_str(&sent.grammar.as_ref().unwrap().body).unwrap();
        assert_eq!(
            body["properties"]["b"],
            serde_json::json!({"type": "integer"})
        );
        let params = &sent.tools.as_ref().unwrap()[0]["function"]["parameters"];
        assert_eq!(
            params["properties"]["b"],
            serde_json::json!({"type": "integer"})
        );
    }

    /// A tool without a `$ref` is sent exactly as the client wrote it (the
    /// chat template shows it to the model): annotations and all.
    #[test]
    fn a_tool_without_refs_is_sent_unchanged() {
        let params = serde_json::json!({
            "type": "object",
            "properties": {"n": {"type": "integer", "default": 3, "examples": [1], "description": "how many"}},
        });
        let mut task = chat_task();
        task.tools = Some(
            serde_json::json!([{"type": "function", "function": {"name": "f", "parameters": params.clone()}}]),
        );
        let mut engine = test_engine(1);
        engine.submit(task).unwrap();
        assert_eq!(
            engine.pending[0].tools.as_ref().unwrap()[0]["function"]["parameters"],
            params
        );
    }

    /// Tools get the llama-server cost guard too, and one inlining budget
    /// covers a request's `response_format` and all its tools; a tool can't
    /// use a hoisted copy's reserved name.
    #[test]
    fn tools_are_guarded_like_response_format() {
        // About 600 KB inlined: one fits the budget, two don't.
        let mut defs = serde_json::Map::new();
        defs.insert(
            "d0".into(),
            serde_json::json!({"type": "string", "description": "x".repeat(2000)}),
        );
        for i in 1..9 {
            let prev = format!("#/$defs/d{}", i - 1);
            defs.insert(format!("d{i}"), serde_json::json!({"type": "object", "properties": {"a": {"$ref": prev}, "b": {"$ref": prev}}}));
        }
        let big = serde_json::json!({"$defs": defs, "type": "object", "properties": {"x": {"$ref": "#/$defs/d8"}}, "required": ["x"]});
        let tool = |p: serde_json::Value| serde_json::json!([{"type": "function", "function": {"name": "f", "parameters": p}}]);
        let mut engine = test_engine(1);
        let mut task = chat_task().with_grammar(grammar(big.clone()));
        task.tools = Some(tool(big.clone()));
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => assert!(m.contains("bytes"), "{m}"),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        // A tool too costly for llama-server's converter.
        let props: serde_json::Map<String, serde_json::Value> = (0..600)
            .map(|i| (format!("p{i}"), serde_json::json!({})))
            .collect();
        let mut task = chat_task();
        task.tools = Some(tool(
            serde_json::json!({"type": "object", "properties": props}),
        ));
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => assert!(
                m.starts_with("tools: llama-server would take too long")
                    && m.contains("tools[0] (f)"),
                "{m}"
            ),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        let mut task = chat_task().with_grammar(grammar(list_schema()));
        task.tools = Some(tool(serde_json::json!({
            "type": "object", "properties": {"k": {"const": {"$ref": "#/$defs/__cascadia_r0x"}}},
            "$defs": {"__cascadia_r0x": {"type": "integer"}},
        })));
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => assert!(m.contains("reserved"), "{m}"),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    /// Only the tools llama-server will receive are inlined and checked:
    /// none with `tool_choice: "none"`, the named one with a named choice.
    #[test]
    fn tools_llama_server_wont_receive_are_not_checked() {
        let remote =
            serde_json::json!({"properties": {"a": {"$ref": "https://example.com/a.json"}}});
        let ok = serde_json::json!({"$defs": {"B": {"type": "integer"}}, "properties": {"b": {"$ref": "#/$defs/B"}}});
        let tools = |a: serde_json::Value, b: serde_json::Value| {
            serde_json::json!([
                {"type": "function", "function": {"name": "f", "parameters": a}},
                {"type": "function", "function": {"name": "g", "parameters": b}},
            ])
        };
        let mut engine = test_engine(1);
        let mut task = chat_task();
        task.tools = Some(tools(remote.clone(), remote.clone()));
        task.tool_choice = Some(serde_json::json!("none"));
        engine.submit(task).unwrap();
        let mut task = chat_task();
        task.task_id = "task-2".into();
        task.tools = Some(tools(remote.clone(), ok.clone()));
        task.tool_choice = Some(serde_json::json!({"type": "function", "function": {"name": "g"}}));
        engine.submit(task).unwrap();
        let sent = &engine.pending[1].tools.as_ref().unwrap()[1]["function"]["parameters"];
        assert_eq!(
            sent["properties"]["b"],
            serde_json::json!({"type": "integer"})
        );
        let mut task = chat_task();
        task.task_id = "task-3".into();
        task.tools = Some(tools(remote, ok));
        task.tool_choice = Some(serde_json::json!("auto"));
        assert!(engine.submit(task).is_err());
    }

    /// A call grammar as the API builds it for sycl-llama: the call array
    /// for tool `f`, its `parameters` inlined as `inline_tool_parameters`
    /// inlines `params` for tool 0, the hoisted copies at the root.
    fn call_grammar_for(params: &serde_json::Value) -> serde_json::Value {
        let mut inlined = cascadia_grammar::inline_refs(params, "t0", true)
            .unwrap()
            .schema;
        let copies = inlined
            .as_object_mut()
            .unwrap()
            .shift_remove("$defs")
            .unwrap_or_else(|| serde_json::json!({}));
        serde_json::json!({
            "type": "array", "minItems": 1,
            "items": {"anyOf": [{"type": "object", "properties": {
                "name": {"type": "string", "enum": ["f"]}, "parameters": inlined,
            }, "required": ["name", "parameters"], "additionalProperties": false}]},
            "$defs": copies,
        })
    }

    /// The tool-call grammar (best-effort) comes from the API built from
    /// the tools' `parameters` inlined as here: its only refs point at the
    /// tool's hoisted copies, under the names the tool is sent with
    /// (llama-server reads both into one table of refs, so each name has
    /// one target). It is sent as built, not inlined again.
    #[test]
    fn a_tool_call_grammar_is_sent_as_the_api_built_it() {
        let body = call_grammar_for(&list_schema());
        assert!(body["$defs"]["__cascadia_t0r0x"].is_object(), "{body}");
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(body.to_string()),
        );
        task.tools = Some(
            serde_json::json!([{"type": "function", "function": {"name": "f", "parameters": list_schema()}}]),
        );
        task.tool_choice = Some(serde_json::json!("required"));
        let mut engine = test_engine(1);
        engine.submit(task).unwrap();
        let sent = &engine.pending[0];
        let g = sent.grammar.as_ref().expect("the grammar is kept");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&g.body).unwrap(),
            body
        );
        let params = &sent.tools.as_ref().unwrap()[0]["function"]["parameters"];
        for (name, copy) in body["$defs"].as_object().unwrap() {
            assert_eq!(&params["$defs"][name], copy, "{name}");
        }
    }

    /// A best-effort grammar holding a client ref is inlined like any
    /// schema; one that can't be inlined is dropped (counted as
    /// `unsupported_ref`), not refused: the task runs unconstrained.
    #[test]
    fn a_best_effort_grammar_that_cannot_be_inlined_is_dropped() {
        let unsupported = || {
            cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
                .with_label_values(&[cascadia_metrics::UnenforcedReason::UnsupportedRef.as_str()])
                .get()
        };
        let mut engine = test_engine(1);
        let ok = serde_json::json!({"$defs": {"B": {"type": "integer"}}, "type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}});
        engine
            .submit(
                chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
                    ok.to_string(),
                )),
            )
            .unwrap();
        let body: serde_json::Value =
            serde_json::from_str(&engine.pending[0].grammar.as_ref().unwrap().body).unwrap();
        assert_eq!(
            body["properties"]["b"],
            serde_json::json!({"type": "integer"})
        );

        let remote = serde_json::json!({"type": "object", "properties": {"a": {"$ref": "https://example.com/a.json"}}});
        let before = unsupported();
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(remote.to_string()),
        );
        task.task_id = "task-2".into();
        engine.submit(task).unwrap();
        let sent = &engine.pending[1];
        assert!(sent.grammar.is_none());
        assert!(sent.grammar_dropped.get());
        assert!(unsupported() > before);
    }

    #[test]
    fn the_last_jinja_flag_wins() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!llama_args_disable_jinja(&args(&[])));
        assert!(llama_args_disable_jinja(&args(&[
            "-fa",
            "on",
            "--no-jinja"
        ])));
        assert!(llama_args_disable_jinja(&args(&["--no_jinja"])));
        assert!(!llama_args_disable_jinja(&args(&["--no-jinja", "--jinja"])));
    }

    #[test]
    fn a_schema_too_costly_for_llama_server_is_refused_at_submit() {
        let props: serde_json::Map<String, serde_json::Value> = (0..600)
            .map(|i| (format!("p{i}"), serde_json::json!({})))
            .collect();
        let body = serde_json::json!({"type": "object", "properties": props}).to_string();
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(body));
        let mut engine = test_engine(1);
        match engine.submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(
                    m.starts_with("response_format json_schema: llama-server would take too long"),
                    "{m}"
                );
                assert!(m.contains("600 at #"), "{m}");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    /// An object schema of `n` properties, none of them required: its
    /// llama.cpp grammar cost is about `n` cubed.
    fn optional_object(n: usize) -> serde_json::Value {
        let props: serde_json::Map<String, serde_json::Value> = (0..n)
            .map(|i| (format!("p{i}"), serde_json::json!({})))
            .collect();
        serde_json::json!({"type": "object", "properties": props})
    }

    fn tool(name: &str, parameters: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"type": "function", "function": {"name": name, "parameters": parameters}})
    }

    /// Tools are priced whenever a request carries them, with or without
    /// chat messages: one tool just over llama-server's cost limit is a 400
    /// on its own, and so are two tools each under it whose sum is over.
    #[test]
    fn tools_are_priced_whenever_a_request_carries_them() {
        let over = (300..2000)
            .find(|&n| cascadia_grammar::llama_grammar_cost_error(&optional_object(n)).is_some())
            .expect("an object over the limit");
        let under = optional_object(over - 1);
        assert!(cascadia_grammar::llama_grammar_cost_error(&under).is_none());
        let refused = |tools: serde_json::Value, chat: bool| {
            let mut task = if chat {
                chat_task()
            } else {
                GenerationTask::new("task-1", "ignored")
            };
            task.tools = Some(tools);
            match test_engine(1).submit(task) {
                Err(EngineError::InvalidConfig(m)) => {
                    assert!(
                        m.starts_with("tools: llama-server would take too long"),
                        "{m}"
                    )
                }
                other => panic!("expected InvalidConfig, got {other:?}"),
            }
        };
        let one = serde_json::json!([tool("extract", optional_object(over))]);
        refused(one.clone(), true);
        refused(one, false);
        let two = serde_json::json!([tool("a", under.clone()), tool("b", under)]);
        refused(two.clone(), true);
        refused(two, false);
    }

    /// Held by the tests that read or move the `too_complex` counter.
    static TOO_COMPLEX_COUNTER: Mutex<()> = Mutex::new(());

    fn too_complex_count() -> u64 {
        cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
            .with_label_values(&[cascadia_metrics::UnenforcedReason::TooComplex.as_str()])
            .get()
    }

    /// A best-effort grammar (the tool-call grammar) llama-server would take
    /// too long to build is dropped, not refused: the request goes out
    /// without `response_format`, the task runs, its final chunk can say so,
    /// and the drop is counted as `too_complex`.
    #[test]
    fn a_best_effort_grammar_too_costly_for_llama_server_is_dropped() {
        let _counter = TOO_COMPLEX_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = too_complex_count();
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            optional_object(600).to_string(),
        ));
        let dropped = task.grammar_dropped.clone();
        let Run { chunks, bodies, .. } = run_against(task, vec![ok_reply("Sunny.")]);
        assert!(dropped.get());
        assert_eq!(too_complex_count() - before, 1);
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        let body: serde_json::Value = serde_json::from_str(&bodies[0]).unwrap();
        assert!(body.get("response_format").is_none(), "{}", bodies[0]);
        assert!(chunks.iter().all(|(_, c)| c.error.is_none()), "{chunks:?}");
        let texts: String = chunks.iter().map(|(_, c)| c.text.as_str()).collect();
        assert_eq!(texts, "Sunny.");
    }

    /// llama-server builds a grammar from the forwarded tools' parameters
    /// under any tool_choice: tools whose summed cost is over the limit are
    /// refused at submit, naming the costliest one, even when each is under
    /// the limit alone.
    #[test]
    fn tools_too_costly_for_llama_server_are_refused_at_submit() {
        let mut task = chat_task();
        task.tools = Some(serde_json::json!([
            tool("a", optional_object(380)),
            tool("extract", optional_object(400)),
            tool("c", optional_object(390)),
        ]));
        match test_engine(1).submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(
                    m.starts_with("tools: llama-server would take too long"),
                    "{m}"
                );
                assert!(m.contains("tools[1] (extract)"), "{m}");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }

        // one tool over the limit alone: its own cost message too
        let mut task = chat_task();
        task.tools = Some(serde_json::json!([
            tool("small", serde_json::json!({"type": "object"})),
            tool("extract", optional_object(600)),
        ]));
        match test_engine(1).submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(m.starts_with("tools: "), "{m}");
                assert!(m.contains("tools[1] (extract)"), "{m}");
                assert!(m.contains("600 at #"), "{m}");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    /// Only the tools that are forwarded are priced: none under
    /// `tool_choice: "none"`, the named one under a named choice.
    #[test]
    fn tools_not_forwarded_are_not_priced() {
        let tools = serde_json::json!([
            tool("small", serde_json::json!({"type": "object"})),
            tool("extract", optional_object(600)),
        ]);
        for choice in [
            serde_json::json!("none"),
            serde_json::json!({"type": "function", "function": {"name": "small"}}),
        ] {
            let mut task = chat_task();
            task.tools = Some(tools.clone());
            task.tool_choice = Some(choice.clone());
            let mut engine = test_engine(1);
            assert!(engine.submit(task).is_ok(), "{choice}");
        }
    }

    /// Tools under the limit go out exactly as before.
    #[test]
    fn tools_under_the_cost_limit_are_forwarded_unchanged() {
        let tools = serde_json::json!([
            tool(
                "get_city",
                serde_json::json!({"type": "object",
                "properties": {"city": {"type": "string"}}, "required": ["city"]})
            ),
            tool("extract", optional_object(100)),
        ]);
        let mut task = chat_task();
        task.tools = Some(tools.clone());
        let text = captured_chat_text(task);
        assert!(text.contains(&format!(r#""tools":{tools}"#)), "{text}");
    }

    /// A tool-call grammar dropped at submit as too costly keeps the
    /// reasoning cap: thinking is still off, and llama-server's own grammar
    /// for the tools (Gemma 4) allows a thought block before the call.
    #[test]
    fn a_grammar_dropped_at_submit_with_thinking_off_keeps_the_reasoning_cap() {
        let _counter = TOO_COMPLEX_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(optional_object(600).to_string()),
        );
        task.enable_thinking = false;
        task.tools = Some(serde_json::json!([tool(
            "get_weather",
            serde_json::json!({"type": "object"})
        )]));
        let dropped = task.grammar_dropped.clone();
        let body = captured_chat_body(task);
        assert!(dropped.get());
        assert!(body.get("response_format").is_none(), "{body}");
        assert!(body["tools"].is_array(), "{body}");
        assert_eq!(body["reasoning_budget_tokens"], 0, "{body}");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    /// llama-server may build its tool-call grammar and the response_format
    /// grammar in one request, so the two are priced together: tools under
    /// the limit whose cost with a best-effort grammar is over it keep the
    /// tools and drop the grammar (counted as `too_complex`).
    #[test]
    fn tools_and_a_best_effort_grammar_over_the_limit_together_drop_the_grammar() {
        let _counter = TOO_COMPLEX_COUNTER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = too_complex_count();
        let tools = serde_json::json!([tool("extract", optional_object(420))]);
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(optional_object(420).to_string()),
        );
        task.tools = Some(tools.clone());
        let dropped = task.grammar_dropped.clone();
        let text = captured_chat_text(task);
        assert!(dropped.get());
        assert_eq!(too_complex_count() - before, 1);
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(body.get("response_format").is_none(), "{text}");
        assert!(text.contains(&format!(r#""tools":{tools}"#)), "{text}");
    }

    /// Tools over the limit alone are refused naming the tools, whatever
    /// grammar comes with them.
    #[test]
    fn tools_over_the_limit_alone_are_refused_with_a_grammar_too() {
        let mut task = chat_task().with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(optional_object(10).to_string()),
        );
        task.tools = Some(serde_json::json!([tool("extract", optional_object(600))]));
        let dropped = task.grammar_dropped.clone();
        match test_engine(1).submit(task) {
            Err(EngineError::InvalidConfig(m)) => assert!(m.starts_with("tools: "), "{m}"),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        assert!(!dropped.get());
    }

    /// A strict response_format whose cost with the tools' is over the
    /// limit is refused like one over the limit alone.
    #[test]
    fn a_strict_format_over_the_limit_with_the_tools_is_refused() {
        let mut task = chat_task().with_grammar(cascadia_types::GrammarSpec {
            kind: cascadia_types::GrammarKind::JsonSchema,
            body: optional_object(420).to_string(),
            best_effort: false,
        });
        task.tools = Some(serde_json::json!([tool("extract", optional_object(420))]));
        match test_engine(1).submit(task) {
            Err(EngineError::InvalidConfig(m)) => {
                assert!(m.starts_with("response_format json_schema: "), "{m}");
                assert!(m.contains("tools"), "{m}");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    #[test]
    fn with_response_format_appends_the_field() {
        assert_eq!(
            with_response_format(r#"{"a":1}"#.into(), r#"{"z":1,"b":2}"#),
            r#"{"a":1,"response_format":{"type":"json_schema","json_schema":{"name":"response","schema":{"z":1,"b":2}}}}"#
        );
        assert_eq!(
            with_response_format("{}".into(), "{}"),
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"response","schema":{}}}}"#
        );
    }

    #[test]
    fn chat_body_forwards_grammar_as_response_format() {
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#;
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(schema));
        let body = captured_chat_body(task);
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["name"], "response");
        let want: serde_json::Value = serde_json::from_str(schema).unwrap();
        assert_eq!(body["response_format"]["json_schema"]["schema"], want);
    }

    /// The schema text forwarded for a chat task whose grammar is `schema`.
    fn forwarded_schema(schema: &str) -> String {
        let task = chat_task().with_grammar(cascadia_types::GrammarSpec::json_schema(schema));
        let text = captured_chat_text(task);
        let tag = r#""json_schema":{"name":"response","schema":"#;
        let start = text.find(tag).expect("response_format in body") + tag.len();
        let rest = &text[start..];
        assert!(rest.ends_with("}}}"), "{text}");
        rest[..rest.len() - 3].to_string()
    }

    #[test]
    fn chat_body_drops_a_pattern_the_regex_engine_cannot_parse() {
        // zod's email regex (look-ahead): llama-server's grammar converter
        // rejects it, so it is dropped and the rest is forwarded in order.
        let schema = r#"{"type":"object","properties":{"email":{"type":"string","pattern":"^(?!\\.)(?!.*\\.\\.)([A-Za-z0-9_'+\\-\\.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$"},"name":{"type":"string"}},"required":["email","name"],"additionalProperties":false}"#;
        assert_eq!(
            forwarded_schema(schema),
            r#"{"type":"object","properties":{"email":{"type":"string"},"name":{"type":"string"}},"required":["email","name"],"additionalProperties":false}"#
        );
    }

    #[test]
    fn chat_body_keeps_a_parseable_pattern() {
        let schema = r#"{"type":"object","properties":{"z":{"type":"string","pattern":"^[a-z]+$"},"a":{"type":"integer"}}}"#;
        assert_eq!(forwarded_schema(schema), schema);
    }

    #[test]
    fn chat_body_drops_a_pattern_properties_key_with_look_ahead() {
        let schema = r#"{"type":"object","patternProperties":{"^(?!x)[a-z]+$":{"type":"integer"},"^y[0-9]*$":{"type":"string"}},"additionalProperties":false}"#;
        assert_eq!(
            forwarded_schema(schema),
            r#"{"type":"object","patternProperties":{"^y[0-9]*$":{"type":"string"}},"additionalProperties":false}"#
        );
    }

    #[test]
    fn chat_body_forwards_a_schema_without_patterns_verbatim() {
        // Whitespace and key order intact: no pattern, nothing re-serialized.
        let schema = r#"{ "type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}} }"#;
        assert_eq!(forwarded_schema(schema), schema);
    }

    /// A json request with thinking off also caps llama-server's reasoning
    /// at 0 tokens: its own grammar for some templates (Gemma 4) allows a
    /// thought block before the JSON whatever `enable_thinking` says, and
    /// with a budget of 0 the sampler closes one the moment it opens. Other
    /// requests are left as they were.
    #[test]
    fn a_json_request_with_thinking_off_caps_reasoning_at_zero() {
        let json = || {
            chat_task().with_grammar(cascadia_types::GrammarSpec {
                kind: cascadia_types::GrammarKind::JsonSchema,
                body: r#"{"type":"object"}"#.into(),
                best_effort: false,
            })
        };
        let mut task = json();
        task.enable_thinking = false;
        let body = captured_chat_body(task);
        assert_eq!(body["reasoning_budget_tokens"], 0, "{body}");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);

        let mut task = json();
        task.enable_thinking = true;
        let body = captured_chat_body(task);
        assert!(body.get("reasoning_budget_tokens").is_none(), "{body}");

        let mut task = chat_task();
        task.enable_thinking = false;
        let body = captured_chat_body(task);
        assert!(body.get("reasoning_budget_tokens").is_none(), "{body}");
    }

    #[test]
    fn chat_body_forwards_the_tools_exactly_as_the_api_sent_them() {
        // llama-server builds its own grammar from these, so the API drops a
        // bound pair no value can meet before they get here; nothing on the
        // way may change them, or put such a pair back.
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_city",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "Its name.", "pattern": "^[A-Z]"}},
                "required": ["city"]}}}]);
        let mut task = chat_task();
        task.tools = Some(tools.clone());
        task.tool_choice = Some(serde_json::json!("required"));
        let body = captured_chat_body(task);
        assert_eq!(body["tools"], tools, "{body}");
        assert_eq!(body["tool_choice"], "required", "{body}");
    }

    #[test]
    fn chat_body_without_grammar_has_no_response_format() {
        let body = captured_chat_body(chat_task());
        assert!(body.get("response_format").is_none(), "{body}");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn engine_emits_error_chunk_on_server_500() {
        let (port, server) = mock_server(|_, s| {
            s.write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\noops")
                .unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final);
        assert!(
            last.error.as_deref().unwrap_or("").contains("500"),
            "{last:?}"
        );
        server.join().unwrap();
    }

    /// The child's error, as the final error chunk's text, for a reply of
    /// `status_line` with JSON `body`.
    fn child_error_text(status_line: &'static str, body: &'static str) -> String {
        let (port, server) = mock_server(move |_, s| {
            let reply = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            s.write_all(reply.as_bytes()).unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        server.join().unwrap();
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final, "{last:?}");
        last.error.clone().expect("an error chunk")
    }

    /// llama-server's over-window refusal is the client's fault: the prompt
    /// is too long, with the child's counts in the canonical wording the API
    /// reads them from.
    #[test]
    fn child_over_window_400_is_prompt_too_long() {
        let e = child_error_text(
            "HTTP/1.1 400 Bad Request",
            r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4100,"n_ctx":4096}}"#,
        );
        assert_eq!(
            e,
            "prompt too long: prompt is 4100 tokens; the model's window is 4096"
        );
        let e = child_error_text(
            "HTTP/1.1 400 Bad Request",
            r#"{"error":{"code":400,"message":"the request exceeds the available context size","type":"exceed_context_size_error"}}"#,
        );
        assert_eq!(e, "prompt too long: the prompt exceeds the model's window");
    }

    /// Older llama-server builds send the over-window refusal untyped
    /// (`invalid_request_error`): any 4xx whose message says it exceeds the
    /// available context size (in any case) is the prompt being too long,
    /// with the counts when the body carries them. The API answers that text
    /// with a 400 `context_length_exceeded`.
    #[test]
    fn child_untyped_over_window_400_is_prompt_too_long() {
        let e = child_error_text(
            "HTTP/1.1 400 Bad Request",
            r#"{"type":"invalid_request_error","message":"the request exceeds the available context size, try increasing it"}"#,
        );
        assert_eq!(e, "prompt too long: the prompt exceeds the model's window");
        let e = child_error_text(
            "HTTP/1.1 400 Bad Request",
            r#"{"error":{"code":400,"message":"The request Exceeds The Available Context Size","type":"invalid_request_error","n_prompt_tokens":4100,"n_ctx":4096}}"#,
        );
        assert_eq!(
            e,
            "prompt too long: prompt is 4100 tokens; the model's window is 4096"
        );
    }

    /// A chunked 4xx body (llama-server can send its error reply with
    /// `Transfer-Encoding: chunked`) is read across chunk boundaries, so the
    /// over-window refusal still reaches the API with the child's counts.
    #[test]
    fn child_over_window_400_chunked_is_prompt_too_long() {
        const BODY: &str = r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error","n_prompt_tokens":4100,"n_ctx":4096}}"#;
        let (port, server) = mock_server(move |_, s| {
            let (a, b) = BODY.split_at(40);
            let reply = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{}{}0\r\n\r\n",
                chunked(a),
                chunked(b)
            );
            s.write_all(reply.as_bytes()).unwrap();
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        let chunks = drain(&mut engine);
        server.join().unwrap();
        let last = &chunks.last().unwrap().1;
        assert!(last.is_final, "{last:?}");
        assert_eq!(
            last.error.as_deref(),
            Some("prompt too long: prompt is 4100 tokens; the model's window is 4096")
        );
    }

    /// `read_error_body`'s chunked branch: chunks are joined until the
    /// zero-size chunk, and a body past [`MAX_CHILD_ERROR_BODY`] stops at the
    /// last whole chunk that fits.
    #[test]
    fn read_error_body_joins_chunks_and_stops_at_the_cap() {
        let two = format!("{}{}0\r\n\r\n", chunked("{\"error\":"), chunked("\"x\"}"));
        let mut r = std::io::Cursor::new(two.into_bytes());
        assert_eq!(read_error_body(&mut r, true, None), "{\"error\":\"x\"}");

        let big = "a".repeat(MAX_CHILD_ERROR_BODY - 10);
        let over = format!("{}{}0\r\n\r\n", chunked(&big), chunked(&"b".repeat(20)));
        let mut r = std::io::Cursor::new(over.into_bytes());
        assert_eq!(read_error_body(&mut r, true, None), big);
    }

    /// Any other 400 from the child is a request it refused, with the
    /// child's own message (the API answers it 400).
    #[test]
    fn child_other_400_is_a_rejected_request() {
        let e = child_error_text(
            "HTTP/1.1 400 Bad Request",
            r#"{"error":{"code":400,"message":"Unable to parse tool_choice","type":"invalid_request_error"}}"#,
        );
        assert_eq!(
            e,
            "llama-server rejected the request: Unable to parse tool_choice"
        );
    }

    /// A 5xx is still the child's failure.
    #[test]
    fn child_500_stays_a_backend_error() {
        let e = child_error_text(
            "HTTP/1.1 500 Internal Server Error",
            r#"{"error":{"code":500,"message":"boom","type":"server_error"}}"#,
        );
        assert!(e.starts_with("backend error: server HTTP/1.1 500"), "{e}");
    }

    /// A quiet child (prefill, a long inter-token gap) must not hold the
    /// runtime thread: `step()` returns within a poll interval with a
    /// progress marker (no text, `n_tokens` 0, not final) so the runner's
    /// watchdog sees work, and the stall limit is measured since the last
    /// real chunk, not per call.
    #[test]
    fn engine_step_yields_progress_while_child_is_quiet() {
        let (port, server) = mock_server(|_, s| {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                .unwrap();
            s.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n")
                .unwrap();
            // then nothing: hold the stream open until the client goes away
            let mut buf = [0u8; 64];
            let _ = s.read(&mut buf);
        });
        let mut engine = test_engine(port);
        let task = chat_task();
        let tid = task.task_id.clone();
        engine.submit(task).unwrap();
        // The first real chunk arrives within a few polls.
        let mut got_text = false;
        for _ in 0..100 {
            let out = engine.step().unwrap();
            if out.iter().any(|(_, c)| c.text == "Hi") {
                got_text = true;
                break;
            }
            assert!(out.iter().all(|(_, c)| c.is_progress()), "{out:?}");
        }
        assert!(got_text);
        // Quiet child: every step returns promptly with one progress marker.
        for _ in 0..5 {
            let t0 = Instant::now();
            let out = engine.step().unwrap();
            assert!(t0.elapsed() < Duration::from_secs(2), "step blocked");
            assert_eq!(out.len(), 1, "{out:?}");
            assert_eq!(out[0].0, tid);
            assert!(out[0].1.is_progress(), "{:?}", out[0].1);
        }
        assert!(engine.active.is_some());
        // Past the stall limit since the last real chunk: a final error.
        engine.last_chunk_at = Instant::now() - STALL_LIMIT;
        let out = engine.step().unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].1.is_final);
        assert!(
            out[0].1.error.as_deref().unwrap().contains("stalled"),
            "{:?}",
            out[0].1
        );
        assert!(engine.active.is_none());
        // A child silent that long is wedged (llama-server converting a
        // schema answers nothing until it is done): it is killed, so the
        // next task respawns a fresh one instead of waiting on it too.
        assert!(engine.proc.exited(), "the stalled child must be killed");
        drop(engine);
        server.join().unwrap();
    }

    /// A child that takes the request and answers nothing, not even headers
    /// (llama-server converting a schema to a grammar), is the stall the
    /// limit exists for: the task fails as stalled and the child is killed.
    #[test]
    fn a_child_silent_before_its_headers_is_killed_at_the_stall_limit() {
        let (port, server) = mock_server(|_, s| {
            // read the request, then answer nothing until the client goes away
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let _ = s.read(&mut buf);
        });
        let mut engine = test_engine(port);
        engine.submit(chat_task()).unwrap();
        for _ in 0..5 {
            let out = engine.step().unwrap();
            assert!(out.iter().all(|(_, c)| c.is_progress()), "{out:?}");
        }
        engine.last_chunk_at = Instant::now() - STALL_LIMIT;
        let out = engine.step().unwrap();
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].1.is_final);
        assert!(
            out[0].1.error.as_deref().unwrap().contains("stalled"),
            "{:?}",
            out[0].1
        );
        assert!(engine.proc.exited(), "the silent child must be killed");
        drop(engine);
        server.join().unwrap();
    }

    /// The reader's own timeout must not beat the stall check: it would end
    /// the task as "no response" without killing the wedged child.
    #[test]
    fn the_request_socket_outlasts_the_stall_limit() {
        assert!(READ_TIMEOUT >= STALL_LIMIT + Duration::from_secs(30));
    }

    /// Linux: PDEATHSIG fires on the spawning *thread's* exit — the reason
    /// children go through the never-exiting spawner thread. A child
    /// spawned via it from a caller thread that then exits must stay
    /// alive; only the process dying may take the child down.
    #[cfg(target_os = "linux")]
    #[test]
    fn spawner_thread_child_survives_short_lived_callers() {
        let (tx, rx) = std::sync::mpsc::channel();
        let t = std::thread::spawn(move || {
            let mut cmd = Command::new("sleep");
            cmd.arg("30");
            arm_death_guard(&mut cmd);
            let child = spawn_on_parent_thread(cmd).unwrap();
            tx.send(child).unwrap();
            // the calling thread exits here: a naive PDEATHSIG spawn
            // would already have killed the child
        });
        let mut child = rx.recv().unwrap();
        t.join().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let pid = child.id();
        let state = std::fs::read_to_string(format!("/proc/{pid}/status"))
            .unwrap_or_default()
            .lines()
            .find(|l| l.starts_with("State:"))
            .unwrap_or("")
            .to_string();
        assert!(
            !state.is_empty() && !state.contains('Z'),
            "child {pid} did not survive the caller thread: {state}"
        );
        // kill + reap: a bare SIGKILL would leave the test's child a zombie
        let _ = child.kill();
        let _ = child.wait();
    }

    /// The host interposer's environment (#132) never reaches the child,
    /// and ambient GGML_STREAM_* cannot stream without `--elastic`.
    #[test]
    fn scrub_child_env_drops_host_elastic_and_ambient_stream_vars() {
        fn removed(cmd: &Command) -> Vec<String> {
            cmd.get_envs()
                .filter(|(_, v)| v.is_none())
                .map(|(k, _)| k.to_string_lossy().into_owned())
                .collect()
        }
        let mut off = Command::new("true");
        scrub_child_env(&mut off, false, None);
        let r = removed(&off);
        for k in HOST_ELASTIC_ENV {
            assert!(r.iter().any(|x| x == k), "{k} not removed: {r:?}");
        }
        for k in [
            "GGML_STREAM_WEIGHTS",
            "GGML_STREAM_VRAM_MB",
            "GGML_STREAM_RESIDENT_LAYERS",
            "GGML_STREAM_VRAM_SHARE",
        ] {
            assert!(r.iter().any(|x| x == k), "{k} not removed: {r:?}");
        }
        // With --elastic the engine sets the two it owns after the scrub;
        // the documented child knob GGML_STREAM_RESIDENT_LAYERS passes
        // through (warned about when set).
        let mut on = Command::new("true");
        scrub_child_env(&mut on, true, None);
        on.env("GGML_STREAM_WEIGHTS", "1");
        let r = removed(&on);
        assert!(
            !r.iter().any(|x| x == "GGML_STREAM_RESIDENT_LAYERS"),
            "{r:?}"
        );
        // LD_PRELOAD keeps user entries and drops only cascadia's
        // interposer; the var goes away entirely when the interposer was
        // the only entry. (Pure fn — no process-env mutation in tests.)
        assert_eq!(
            filter_ld_preload("/tmp/libcascadia_elastic.42.so:/opt/user/libmine.so").as_deref(),
            Some("/opt/user/libmine.so")
        );
        assert_eq!(filter_ld_preload("/tmp/libcascadia_elastic.42.so"), None);
        assert_eq!(filter_ld_preload(""), None);
        // space-separated entries (glibc accepts both separators): the
        // interposer is dropped without taking the user's preload with it
        assert_eq!(
            filter_ld_preload("/opt/user.so /tmp/libcascadia_elastic.42.so").as_deref(),
            Some("/opt/user.so")
        );
        assert_eq!(
            filter_ld_preload("/opt/a.so /opt/b.so:/tmp/libcascadia_elastic.9.so").as_deref(),
            Some("/opt/a.so:/opt/b.so")
        );
        assert_eq!(
            filter_ld_preload("/opt/a.so:/opt/b.so").as_deref(),
            Some("/opt/a.so:/opt/b.so")
        );
        let set: Vec<(String, String)> = on
            .get_envs()
            // filtered LD_PRELOAD may or may not be set depending on the
            // ambient value; exclude it from the owned-env assertion
            .filter(|(k, _)| *k != "LD_PRELOAD")
            .filter_map(|(k, v)| {
                v.map(|v| {
                    (
                        k.to_string_lossy().into_owned(),
                        v.to_string_lossy().into_owned(),
                    )
                })
            })
            .collect();
        assert_eq!(set, [("GGML_STREAM_WEIGHTS".to_string(), "1".to_string())]);
    }

    #[test]
    fn engine_cancel_mid_stream() {
        let (port, server) = mock_server(|_, s| {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                .unwrap();
            s.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n")
                .unwrap();
            // hold the stream open; the cancelled read returns at EOF/shutdown
            let mut buf = [0u8; 64];
            let _ = s.read(&mut buf);
        });
        let mut engine = test_engine(port);
        let task = chat_task();
        let tid = task.task_id.clone();
        engine.submit(task).unwrap();
        let first = engine.step().unwrap();
        assert_eq!(first[0].1.text, "Hello");
        assert_eq!(first[0].1.completion_tokens, None);
        assert_eq!(first[0].1.token_count(), 0);
        engine.cancel(&tid);
        assert!(engine.step().unwrap().is_empty());
        drop(engine);
        server.join().unwrap();
    }

    fn dummy_shard() -> ShardSpec {
        ShardSpec {
            model_id: "m".into(),
            layer_start: 0,
            layer_end: 0,
            total_layers: 0,
            device: "GPU".into(),
            is_first_stage: true,
            is_last_stage: true,
            tp_size: 1,
            tp_rank: 0,
        }
    }

    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        let mut perm = std::fs::metadata(&p).unwrap().permissions();
        perm.set_mode(0o755);
        std::fs::set_permissions(&p, perm).unwrap();
        p
    }

    fn cfg_for(bin: PathBuf, retries: u32) -> LlamaCppConfig {
        LlamaCppConfig {
            llama_bin: bin,
            model: PathBuf::from("/nonexistent.gguf"),
            device: "GPU".into(),
            ctx: 128,
            ngl: 0,
            elastic: false,
            elastic_vram: ElasticVram::Auto,
            elastic_share: None,
            host_layers: None,
            mtp: false,
            extra_args: vec![],
            load_timeout: Some(Duration::from_secs(1)),
            load_retries: retries,
        }
    }

    #[tokio::test]
    async fn load_retries_then_fails_with_child_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let bin = write_script(
            dir.path(),
            "llama-server",
            "#!/bin/sh\necho 'boom-marker-xyz' >&2\nexit 1\n",
        );
        let mut b = LlamaCppBuilder::new(cfg_for(bin, 1));
        let err = b.load(dummy_shard()).await.err().unwrap().to_string();
        assert!(err.contains("after 2 attempt(s)"), "{err}");
        assert!(err.contains("boom-marker-xyz"), "{err}");
    }

    /// A dead child between tasks triggers a respawn; when the reload
    /// cannot succeed the queued task fails with a respawn error rather
    /// than a bare connect failure. The respawn runs off-thread, so step()
    /// answers with progress markers while it runs.
    #[test]
    fn engine_respawns_dead_child_and_fails_task_when_it_cannot() {
        let dir = tempfile::tempdir().unwrap();
        // exits immediately: every respawn attempt fails health-check-fast
        let bin = write_script(dir.path(), "llama-server", "#!/bin/sh\nexit 1\n");
        let mut engine = test_engine(1); // port unused; the child is replaced
        engine.cfg = Arc::new(cfg_for(bin, 0));
        engine.proc.child.kill().unwrap();
        engine.proc.child.wait().unwrap();
        engine.submit(chat_task()).unwrap();
        // first step notices the dead child, starts the respawn thread, and
        // parks the task on a progress marker
        let out = engine.step().unwrap();
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].1.is_progress(), "{:?}", out[0].1);
        // the respawn fails after ~one health poll (script exits, timeout
        // 1 s): the task ends in a final respawn error, never a connect
        // refusal. Time-bounded — the helper thread waits ~2 s per attempt.
        let deadline = Instant::now() + Duration::from_secs(15);
        let last = loop {
            let batch = engine.step().unwrap();
            if let Some((_, c)) = batch.iter().find(|(_, c)| c.is_final) {
                break c.clone();
            }
            assert!(Instant::now() < deadline, "respawn never resolved");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert!(
            last.error
                .as_deref()
                .unwrap_or("")
                .contains("respawn failed"),
            "{last:?}"
        );
    }

    /// A child that is still alive at pickup but dies before answering: the
    /// request must go to the respawned child, not fail with the dying
    /// child's connect refusal. The reload here cannot succeed, so the task
    /// ends with the respawn error — proof that it was requeued.
    #[test]
    fn request_racing_child_death_is_requeued_for_respawn() {
        let dir = tempfile::tempdir().unwrap();
        let bin = write_script(dir.path(), "llama-server", "#!/bin/sh\nexit 1\n");
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port(); // listener dropped: connects are refused
        let mut engine = test_engine(port);
        engine.cfg = Arc::new(cfg_for(bin, 0));
        engine.proc.child.kill().unwrap();
        engine.proc.child.wait().unwrap();
        engine.proc.child = Command::new("sleep").arg("0.3").spawn().unwrap();
        engine.submit(chat_task()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        let last = loop {
            let batch = engine.step().unwrap();
            if let Some((_, c)) = batch.iter().find(|(_, c)| c.is_final) {
                break c.clone();
            }
            assert!(Instant::now() < deadline, "request never resolved");
            std::thread::sleep(Duration::from_millis(20));
        };
        let error = last.error.as_deref().unwrap_or("");
        assert!(error.contains("respawn failed"), "{last:?}");
        assert!(!error.contains("connect"), "{last:?}");
    }

    #[tokio::test]
    async fn load_health_timeout_is_error() {
        let dir = tempfile::tempdir().unwrap();
        let bin = write_script(dir.path(), "llama-server", "#!/bin/sh\nsleep 30\n");
        // One retry: a parallel test's fork can make the first exec of the
        // just-written script fail with ETXTBSY (see
        // relative_binary_sources_launch_exact_selected_file); the retry
        // absorbs that, and the last attempt still ends in the health timeout.
        let mut b = LlamaCppBuilder::new(cfg_for(bin, 1));
        let t0 = Instant::now();
        let err = b.load(dummy_shard()).await.err().unwrap().to_string();
        assert!(t0.elapsed() < Duration::from_secs(20));
        assert!(err.contains("health timeout"), "{err}");
    }

    /// close() during a respawn stops the reload: the half-loaded child is
    /// killed promptly instead of loading on for the whole health timeout,
    /// and step() waits between polls rather than spinning.
    #[test]
    fn close_aborts_an_in_flight_respawn() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        // never becomes healthy; records its pid so the test can see it die
        let bin = write_script(
            dir.path(),
            "llama-server",
            &format!(
                "#!/bin/sh\necho $$ > {}\nexec sleep 60\n",
                pidfile.display()
            ),
        );
        let mut engine = test_engine(1);
        let mut cfg = cfg_for(bin, 3);
        cfg.load_timeout = Some(Duration::from_secs(60));
        engine.cfg = Arc::new(cfg);
        engine.proc.child.kill().unwrap();
        engine.proc.child.wait().unwrap();
        engine.submit(chat_task()).unwrap();
        assert!(engine.step().unwrap()[0].1.is_progress());
        // a parked step() must block ~STEP_POLL, not return at once
        let t = Instant::now();
        assert!(engine.step().unwrap()[0].1.is_progress());
        assert!(t.elapsed() >= STEP_POLL / 2, "{:?}", t.elapsed());
        let deadline = Instant::now() + Duration::from_secs(10);
        let pid: i32 = loop {
            if let Some(p) = std::fs::read_to_string(&pidfile)
                .ok()
                .and_then(|s| s.trim().parse().ok())
            {
                break p;
            }
            assert!(Instant::now() < deadline, "respawn child never started");
            std::thread::sleep(Duration::from_millis(50));
        };
        engine.close();
        let deadline = Instant::now() + Duration::from_secs(3);
        // kill(pid, 0) fails once the child is killed and reaped
        while unsafe { libc::kill(pid, 0) } == 0 {
            assert!(
                Instant::now() < deadline,
                "respawn child {pid} still alive after close()"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
