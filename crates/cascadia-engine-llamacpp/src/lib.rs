//! External llama.cpp engine — subprocess-backed.
//!
//! Cascadia's other engines load weights in-process. This one spawns a
//! `llama-server` child (GGUF; CUDA, HIP, SYCL, Metal, Vulkan or CPU build,
//! see [`Accelerator`]) and proxies its OpenAI API through the [`Engine`]
//! contract:
//!
//! - `Builder::load`   -> spawn child, poll `/health` until ready
//! - `Engine::submit`  -> queue the task
//! - `Engine::step`    -> keep up to `--parallel` SSE streams in flight,
//!   emit their Chunks
//! - `Engine::cancel`  -> close that request's stream; `close` kills the child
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

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, SamplingParams, ShardSpec,
    TaskId,
};
use futures::stream;

mod accel;
pub use accel::{
    auto_parallel, gguf_kv_bytes_per_token, gguf_model_bytes, parse_list_devices, parse_nvidia_smi,
    resolve_accelerator, Accelerator, LlamaDevice, NvidiaGpu, Parallel, AUTO_PARALLEL_MAX,
    NVIDIA_SMI_ARGS,
};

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
    /// Cascadia device: `GPU`, `GPU.N`, `CUDA.N`, `CPU`, or a raw
    /// llama.cpp device name (`SYCL1`, `Vulkan0`); see [`llama_device_args`].
    pub device: String,
    /// The GPU API the child drives, already resolved (never `Auto`): it
    /// decides what `GPU`/`GPU.N` map to.
    pub accelerator: Accelerator,
    /// Context per request slot. The child gets `ctx * parallel` (`-c`),
    /// which llama-server splits evenly across its slots.
    pub ctx: u32,
    /// Request slots on the child (`--parallel`): how many requests decode
    /// at once. The engine keeps at most this many in flight and queues
    /// the rest. Resolved, at least 1.
    pub parallel: u32,
    /// GPU layers (-ngl). Default 999 = full offload.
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
/// actually in force, for the resolved `accel`. `GPU` -> `<API>0`, `GPU.N`
/// and `<API>.N` (`CUDA.1`, `SYCL.0`) -> `<API>N` where `<API>` is the
/// accelerator's llama.cpp prefix (`CUDA`, `SYCL`, `Vulkan`, `MTL`,
/// `ROCm`). `CPU` (any case) or a CPU accelerator -> `--device none` with
/// ngl forced to 0; anything else (`SYCL1`, `Vulkan0`, `CUDA0,CUDA1`, ...)
/// passes verbatim.
pub fn llama_device_args(device: &str, accel: Accelerator, ngl: u32) -> (Vec<String>, u32) {
    let Some(prefix) = accel.llama_prefix() else {
        return (vec!["--device".into(), "none".into()], 0);
    };
    if device.eq_ignore_ascii_case("cpu") {
        return (vec!["--device".into(), "none".into()], 0);
    }
    // `<label>` -> 0, `<label>.N` -> N, case-insensitive
    let index = |label: &str| -> Option<u32> {
        let head = device.get(..label.len())?;
        if !head.eq_ignore_ascii_case(label) {
            return None;
        }
        match &device[label.len()..] {
            "" => Some(0),
            rest => rest.strip_prefix('.')?.parse().ok(),
        }
    };
    let mapped = index("GPU")
        .or_else(|| index(prefix))
        .or_else(|| match accel {
            Accelerator::Hip => index("HIP"),
            Accelerator::Metal => index("Metal"),
            _ => None,
        })
        .map(|n| format!("{prefix}{n}"));
    (
        vec!["--device".into(), mapped.unwrap_or_else(|| device.into())],
        ngl,
    )
}

/// Resolve the actual child spelling before using the device for placement.
pub fn listed_device(
    device: &str,
    accel: Accelerator,
    listed: &[LlamaDevice],
) -> Result<String, String> {
    let mut names = Vec::new();
    for name in device.split(',') {
        let found = listed
            .iter()
            .find(|d| d.name.eq_ignore_ascii_case(name))
            .or_else(|| {
                let index = name.strip_prefix("ROCm")?;
                listed.iter().find(|d| {
                    accel == Accelerator::Hip && d.name.strip_prefix("HIP") == Some(index)
                })
            })
            .ok_or_else(|| format!("llama-server does not list device {name}"))?;
        names.push(found.name.as_str());
    }
    Ok(names.join(","))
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
    match gguf_model_bytes(model) {
        Some(bytes) => Duration::from_secs(60 + 8 * (bytes >> 30)),
        None => Duration::from_secs(300),
    }
}

/// Minimal HTTP health probe — a GET /health against 127.0.0.1:port is a
/// success when the status line reads 200. Deliberately not reqwest: this
/// is called from `load()` on a tokio worker.
fn health_ok(port: u16, remaining: Duration) -> bool {
    let probe = remaining.min(Duration::from_secs(2));
    let mut s = match TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), probe) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = s.set_read_timeout(Some(probe));
    let _ = s.set_write_timeout(Some(probe));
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

/// Pairs of words in the load-time warm-up prompt.
const WARMUP_WORDS: usize = 100;

/// Move the first large CUDA graph capture off the request path. The
/// prompt fits even with byte tokenization, with room for BOS and output.
fn needs_warm_up(cfg: &LlamaCppConfig) -> bool {
    cfg.accelerator == Accelerator::Cuda && cfg.ngl > 0 && cfg.ctx >= 1024
}

fn warm_up(port: u16, timeout: Duration, abort: &AtomicBool) -> Result<Duration, String> {
    let t0 = Instant::now();
    let remaining = || {
        if abort.load(Ordering::Relaxed) {
            return Err("warm-up: load aborted");
        }
        timeout
            .checked_sub(t0.elapsed())
            .filter(|d| !d.is_zero())
            .ok_or("warm-up: load timeout")
    };
    let body = serde_json::json!({
        "prompt": "warm up ".repeat(WARMUP_WORDS),
        "n_predict": 1,
        "cache_prompt": false,
    })
    .to_string();
    let mut s = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), remaining()?)
        .map_err(|e| format!("warm-up: {e}"))?;
    s.set_write_timeout(Some(remaining()?))
        .map_err(|e| format!("warm-up: {e}"))?;
    // HTTP/1.0: one response, then the child closes. Its status line only
    // goes out once the completion has run.
    let req = format!(
        "POST /completion HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes())
        .map_err(|e| format!("warm-up: {e}"))?;
    let mut status = Vec::new();
    let mut reader = BufReader::new(s);
    loop {
        reader
            .get_ref()
            .set_read_timeout(Some(remaining()?.min(Duration::from_millis(100))))
            .map_err(|e| format!("warm-up: {e}"))?;
        match reader.read_until(b'\n', &mut status) {
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                continue
            }
            Err(e) => return Err(format!("warm-up: {e}")),
            Ok(_) => break,
        }
    }
    remaining()?;
    let status = String::from_utf8_lossy(&status);
    if !(status.starts_with("HTTP/1.1 ") || status.starts_with("HTTP/1.0 "))
        || status.split_whitespace().nth(1) != Some("200")
        || !status.ends_with('\n')
    {
        return Err(format!(
            "warm-up: llama-server answered {:?}",
            status.trim()
        ));
    }
    Ok(t0.elapsed())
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
    ("-np", "use --llama-parallel instead"),
    ("--parallel", "use --llama-parallel instead"),
];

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
        let (dev_args, ngl) = llama_device_args(&cfg.device, cfg.accelerator, cfg.ngl);
        let parallel = cfg.parallel.max(1);
        let mut cmd = Command::new(&cfg.llama_bin);
        cmd.arg("-m")
            .arg(&cfg.model)
            .args(&dev_args)
            .arg("-ngl")
            .arg(ngl.to_string())
            // llama-server splits -c evenly across its slots, so each
            // request keeps the full per-slot context
            .arg("-c")
            .arg((u64::from(cfg.ctx) * u64::from(parallel)).to_string())
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            // tool calls only render through the jinja chat template; a
            // --no-jinja in --llama-args still wins (last flag applies)
            .arg("--jinja")
            // one slot per request the engine keeps in flight; an explicit
            // count instead of llama-server's auto (-1) so the engine's
            // in-flight bound and the child's slots always agree
            .arg("--parallel")
            .arg(parallel.to_string())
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
            let remaining = timeout.saturating_sub(t0.elapsed());
            if !remaining.is_zero() && health_ok(port, remaining) && t0.elapsed() < timeout {
                return Ok(());
            }
            if t0.elapsed() >= timeout {
                return Err(format!("llama-server health timeout ({timeout:?})"));
            }
            // 2 s between probes, in steps so an abort lands within 100 ms
            for _ in 0..20 {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let left = timeout.saturating_sub(t0.elapsed());
                if left.is_zero() {
                    break;
                }
                std::thread::sleep(left.min(Duration::from_millis(100)));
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
        let started = Instant::now();
        match SpawnedChild::spawn(cfg, tail, slines)
            .and_then(|mut s| {
                s.wait_healthy(timeout.saturating_sub(started.elapsed()), abort)
                    .map(|()| s)
            })
            .and_then(|s| {
                // only measured on CUDA, where the first large batch costs
                // seconds; elsewhere a warm-up would only add load time
                if needs_warm_up(cfg) {
                    let took = warm_up(s.port, timeout.saturating_sub(started.elapsed()), abort)?;
                    tracing::info!(ms = took.as_millis() as u64, "llama-server warmed up");
                }
                Ok(s)
            }) {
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
        if self.cfg.elastic && self.cfg.accelerator == Accelerator::Cpu {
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
        Ok(Box::new(LlamaCppEngine::new(self.cfg.clone(), spawned)))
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

/// What a request's SSE reader thread reports, tagged with the request's
/// task id and stream sequence number (see [`InFlight::seq`]).
// `Closed` goes out once per stream and `Item` once per token: boxing the
// common variant to shrink the rare one would cost an allocation per token.
#[allow(clippy::large_enum_variant)]
enum StreamMsg {
    Item(EngineResult<(TaskId, Chunk)>),
    /// The reader thread ended. After a final chunk this is noise; without
    /// one, the stream broke off.
    Closed,
}

type StreamEnvelope = (TaskId, u64, StreamMsg);

/// One request decoding on the child: its own connection and reader thread.
struct InFlight {
    /// Stream sequence number. Messages carry it, so a reader that outlives
    /// its request (cancelled, or a task id reused after cancel) can never
    /// deliver into another request's stream.
    seq: u64,
    /// The request, kept until its first child response so a request sent
    /// to a child that died just before pickup can be retried on the
    /// respawned child. Cleared once anything arrives from the child.
    retry: Option<GenerationTask>,
    socket: Option<TcpStream>,
    cancelled: Arc<AtomicBool>,
    /// When this request last produced a real chunk (or started): the
    /// 300 s stall limit is measured against this, not against one blocking
    /// receive, so `step()` can poll briefly and let the runtime thread go.
    last_chunk_at: Instant,
}

impl InFlight {
    /// Stop the reader: flag it and shut the socket down so it wakes from
    /// `read_line()` now instead of at the read timeout. llama-server sees
    /// the closed connection and frees the slot.
    fn abort(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(s) = self.socket.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }
}

/// Live engine: up to `cfg.parallel` requests decode at once on the child,
/// one slot each; the rest wait in `pending`. Every request has its own
/// connection and blocking SSE reader thread; all readers feed one channel
/// that `step()` drains.
pub struct LlamaCppEngine {
    base: String,
    /// Kept so a crashed child can be respawned (see `start_respawn`).
    cfg: Arc<LlamaCppConfig>,
    proc: SpawnedChild,
    pending: VecDeque<GenerationTask>,
    in_flight: HashMap<TaskId, InFlight>,
    next_seq: u64,
    tx: Sender<StreamEnvelope>,
    rx: Receiver<StreamEnvelope>,
    /// A child reload running on a helper thread after a crash. Queued
    /// tasks get progress markers until it resolves.
    respawn: Option<Receiver<Result<SpawnedChild, String>>>,
    /// Set by `close()`: an in-flight respawn stops loading and its child
    /// is killed instead of running on after the engine is gone.
    closing: Arc<AtomicBool>,
}

impl LlamaCppEngine {
    fn new(cfg: Arc<LlamaCppConfig>, proc: SpawnedChild) -> Self {
        let (tx, rx) = channel();
        Self {
            base: format!("http://127.0.0.1:{}", proc.port),
            cfg,
            proc,
            pending: VecDeque::new(),
            in_flight: HashMap::new(),
            next_seq: 0,
            tx,
            rx,
            respawn: None,
            closing: Arc::new(AtomicBool::new(false)),
        }
    }

    fn slots(&self) -> usize {
        self.cfg.parallel.max(1) as usize
    }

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

    /// Retire a request: drop it from the in-flight map and stop its reader.
    fn finish(&mut self, tid: &TaskId) {
        if let Some(mut f) = self.in_flight.remove(tid) {
            f.abort();
        }
    }

    /// The child is gone. Requests it never answered go back to the head
    /// of the queue (in their original order) and wait on progress markers
    /// for a respawned child; requests with output already sent fail.
    fn on_child_death(&mut self) -> Vec<(TaskId, Chunk)> {
        let mut out = Vec::new();
        let mut requeue = Vec::new();
        for (tid, mut f) in self.in_flight.drain() {
            f.abort();
            match f.retry.take() {
                Some(task) => requeue.push((f.seq, task)),
                None => {
                    let mut c = Chunk::token(tid.clone(), 0, "");
                    c.is_final = true;
                    c.error = Some("llama-server exited mid-task".into());
                    out.push((tid, c));
                }
            }
        }
        requeue.sort_by_key(|(seq, _)| *seq);
        for (_, task) in requeue.into_iter().rev() {
            let tid = task.task_id.clone();
            out.push((tid.clone(), Chunk::progress(tid)));
            self.pending.push_front(task);
        }
        if !self.pending.is_empty() && self.respawn.is_none() {
            self.start_respawn();
        }
        out
    }

    /// Reload the model into a fresh child on a helper thread — the load
    /// retry loop can take the full health timeout, far past what a
    /// runtime poll may block. `step()` polls the receiver and feeds the
    /// queued tasks progress markers meanwhile. The old child's drainer is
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

    /// Progress markers for every task waiting on the engine, so no
    /// stream sees an empty step while work is outstanding.
    fn progress_all(&self) -> Vec<(TaskId, Chunk)> {
        self.in_flight
            .keys()
            .chain(self.pending.iter().map(|t| &t.task_id))
            .map(|tid| (tid.clone(), Chunk::progress(tid.clone())))
            .collect()
    }

    /// Start the SSE reader for `task` against the child's completion API.
    /// Raw TcpStream + manual chunked decode: reqwest::blocking cannot be
    /// trusted anywhere near a process that also runs a tokio runtime (its
    /// inner runtime panics on ambient-runtime detection).
    fn start_stream(&mut self, task: GenerationTask) -> InFlight {
        let tid = task.task_id.clone();
        let port: u16 = self
            .base
            .rsplit(':')
            .next()
            .and_then(|p| p.parse().ok())
            .unwrap_or(0);
        let seq = self.next_seq;
        self.next_seq += 1;
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut flight = InFlight {
            seq,
            retry: Some(task.clone()),
            socket: None,
            cancelled: cancelled.clone(),
            last_chunk_at: Instant::now(),
        };
        let out = self.tx.clone();
        let item_tid = tid.clone();
        let tx = move |r: EngineResult<(TaskId, Chunk)>| {
            let _ = out.send((item_tid.clone(), seq, StreamMsg::Item(r)));
        };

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
            // tool_choice only means anything alongside tools, but it is
            // validated unconditionally: a named choice without tools is a
            // caller bug that must not pass silently, and string forms are
            // forwarded for the child to apply. The API already 400s a
            // malformed one; this guards other callers and fails the task
            // as a final error chunk, like a connect failure below.
            if let Err(e) = apply_tool_choice(&mut body, task.tool_choice.as_ref()) {
                tx(Err(EngineError::InvalidConfig(e)));
                return flight;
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
        let body = body.to_string();
        let mut s = match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => s,
            Err(e) => {
                tx(Err(EngineError::Backend(format!("connect: {e}"))));
                return flight;
            }
        };
        let _ = s.set_read_timeout(Some(Duration::from_secs(300)));
        match s.try_clone() {
            Ok(socket) => flight.socket = Some(socket),
            Err(e) => {
                tx(Err(EngineError::Backend(format!(
                    "clone stream for cancellation: {e}"
                ))));
                return flight;
            }
        }

        let closed = self.tx.clone();
        let closed_tid = tid.clone();
        let read = move || {
            let send = |r: EngineResult<(TaskId, Chunk)>| tx(r);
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
            // Skip response headers.
            let mut chunked = false;
            let mut status = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    send(Err(EngineError::Backend("no response".into())));
                    return;
                }
                if status.is_empty() {
                    status = line.trim().to_string();
                }
                if line.to_lowercase().contains("transfer-encoding:")
                    && line.to_lowercase().contains("chunked")
                {
                    chunked = true;
                }
                if line == "\r\n" {
                    break;
                }
            }
            if !status.contains(" 200") {
                send(Err(EngineError::Backend(format!("server {status}"))));
                return;
            }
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
        };
        if let Err(e) = std::thread::Builder::new().spawn(move || {
            // sent on every exit, a panic included, so a reader that dies
            // without a final chunk is noticed now rather than at the stall
            // limit
            struct OnExit(Sender<StreamEnvelope>, TaskId, u64);
            impl Drop for OnExit {
                fn drop(&mut self) {
                    let _ = self.0.send((self.1.clone(), self.2, StreamMsg::Closed));
                }
            }
            let _on_exit = OnExit(closed, closed_tid, seq);
            read();
        }) {
            let _ = self.tx.send((
                task.task_id,
                seq,
                StreamMsg::Item(Err(EngineError::Backend(format!("start SSE reader: {e}")))),
            ));
        }
        flight
    }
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
    /// (reasoning or tool-call events, which emit no token chunk); the next
    /// token chunk carries them. Without timings it stays 0: no count is
    /// invented.
    uncounted: u32,
    /// Whether a token chunk has carried the prompt count yet.
    prompt_reported: bool,
    /// OpenAI `delta.tool_calls` fragments accumulated by call index.
    tool_calls: std::collections::BTreeMap<u64, ToolCallParts>,
}

/// One streaming tool call assembled from `delta.tool_calls` fragments.
#[derive(Default)]
struct ToolCallParts {
    name: String,
    arguments: String,
}

impl SseState {
    /// The tokens the next emitted token chunk carries (see `uncounted`).
    fn take_uncounted(&mut self) -> u32 {
        std::mem::take(&mut self.uncounted)
    }

    /// The accumulated calls re-encoded as `<tool_call>` text — the Hermes
    /// form the API's parse_tool_calls already understands — in call order.
    /// Drains the map: the stream-end paths ([DONE] and clean EOF) can both
    /// run, and a call must never be emitted twice.
    fn tool_call_blocks(&mut self) -> Vec<String> {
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
            })
            .collect()
    }

    /// The final chunk of a complete answer. Any assembled tool calls are
    /// its text, so the API's tool-call machinery sees them in-order, and it
    /// carries the tokens they took. Sent ahead of it on a chunk of their
    /// own, those tokens could reach the API's context window, and its cut
    /// there would drop the later calls and the real finish reason.
    fn final_chunk(&mut self, tid: &TaskId) -> Chunk {
        let calls = self.tool_call_blocks().concat();
        let n = if calls.is_empty() {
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
    // Structured tool calls arrive as OpenAI delta.tool_calls fragments
    // (index + id + function.name + function.arguments pieces, usually
    // without delta.content); accumulate them for the stream-end emit.
    let mut active = false;
    if let Some(calls) = v["choices"][0]["delta"]["tool_calls"].as_array() {
        active = true;
        for call in calls {
            let idx = call["index"].as_u64().unwrap_or(0);
            let parts = st.tool_calls.entry(idx).or_default();
            if let Some(f) = call.get("function") {
                if let Some(n) = f["name"].as_str() {
                    parts.name.push_str(n);
                }
                if let Some(a) = f["arguments"].as_str() {
                    parts.arguments.push_str(a);
                }
            }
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
    if text.is_empty() {
        if active {
            send(Ok((tid.clone(), Chunk::progress(tid.clone()))));
        }
        return true;
    }
    let n = st.take_uncounted();
    let mut c = Chunk::token(tid.clone(), st.token_id, text.to_string()).with_n_tokens(n);
    // the prompt count on the first token, as the token-streaming engines
    // send it, so the API's window cut counts the prompt too
    if let Some(p) = st.prompt_tokens.or(st.timings_prompt_tokens) {
        c = c.with_first_prompt_tokens(&mut st.prompt_reported, p);
    }
    st.token_id += 1;
    send(Ok((tid.clone(), c)));
    true
}

impl Engine for LlamaCppEngine {
    fn warmup(&mut self) {}

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        if self.in_flight.contains_key(&task.task_id)
            || self.pending.iter().any(|t| t.task_id == task.task_id)
        {
            return Ok(());
        }
        self.pending.push_back(task);
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // A child respawn in flight gates task pickup. The reload runs on a
        // helper thread (it may take the full load timeout); queued tasks
        // get progress markers so their streams stay alive meanwhile.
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
                    return Ok(match self.pending.pop_front() {
                        Some(task) => {
                            let tid = task.task_id;
                            vec![(
                                tid.clone(),
                                Chunk::error(tid, format!("llama-server respawn failed: {e}")),
                            )]
                        }
                        None => vec![],
                    });
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return Ok(self.progress_all()),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    // respawn thread died before answering; a task pickup
                    // below starts a fresh attempt
                    self.respawn = None;
                }
            }
        }
        // Fill free slots from the queue.
        if self.in_flight.len() < self.slots() && !self.pending.is_empty() {
            if self.child_dead() {
                if self.in_flight.is_empty() {
                    // the child crashed between tasks: respawn it and park
                    // the queue on progress markers until it is healthy
                    self.start_respawn();
                    return Ok(self.progress_all());
                }
                // requests still in flight: the death check below handles it
            } else {
                while self.in_flight.len() < self.slots() {
                    let Some(task) = self.pending.pop_front() else {
                        break;
                    };
                    let tid = task.task_id.clone();
                    let flight = self.start_stream(task);
                    self.in_flight.insert(tid, flight);
                }
            }
        }
        if self.in_flight.is_empty() {
            return Ok(vec![]);
        }
        // Wait briefly for the next chunk from any request. `step()` runs on
        // a runtime thread (the runner's ChunkStream polls it there), so it
        // must not block for a prefill or inter-token gap: poll for
        // STEP_POLL and hand back progress markers when nothing arrived —
        // the runner's no-progress watchdog counts them as work and the API
        // sends nothing for them — while the real stall limit is a wall
        // clock per request since its last chunk.
        let mut msgs = Vec::new();
        if let Ok(m) = self.rx.recv_timeout(STEP_POLL) {
            msgs.push(m);
            msgs.extend(self.rx.try_iter());
        }
        let mut out = Vec::new();
        // Request failures before the child answered anything; decided after
        // the batch (see below).
        let mut unstarted: Vec<(TaskId, EngineError)> = Vec::new();
        for (tid, seq, msg) in msgs {
            // a stale reader (cancelled or finished request) is dropped here:
            // the sequence number, not the task id, decides ownership
            let Some(f) = self.in_flight.get_mut(&tid).filter(|f| f.seq == seq) else {
                continue;
            };
            match msg {
                StreamMsg::Item(Err(e)) if f.retry.is_some() => unstarted.push((tid, e)),
                StreamMsg::Item(item) => {
                    f.retry = None;
                    f.last_chunk_at = Instant::now();
                    // A reader failure becomes a final error chunk on its
                    // own request (the API maps it to a 5xx) rather than an
                    // orphaned step() error.
                    let (ctid, chunk) = item.unwrap_or_else(|e| {
                        (tid.clone(), Chunk::error(tid.clone(), e.to_string()))
                    });
                    let is_final = chunk.is_final;
                    out.push((ctid, chunk));
                    if is_final {
                        self.finish(&tid);
                    }
                }
                StreamMsg::Closed if f.retry.is_some() => {
                    if !unstarted.iter().any(|(t, _)| *t == tid) {
                        unstarted.push((
                            tid,
                            EngineError::Backend("completion stream ended without [DONE]".into()),
                        ));
                    }
                }
                StreamMsg::Closed => {
                    let mut c = Chunk::token(tid.clone(), 0, "");
                    c.is_final = true;
                    c.error = Some("completion stream ended without [DONE]".into());
                    out.push((tid.clone(), c));
                    self.finish(&tid);
                }
            }
        }
        if !unstarted.is_empty() {
            // Nothing has reached these clients. If the child is gone the
            // requests hit a dying child between the death check at pickup
            // and the connect: requeue them for the respawn instead of
            // failing requests that never started.
            if self.child_died_soon() {
                out.extend(self.on_child_death());
                return Ok(out);
            }
            for (tid, e) in unstarted {
                out.push((tid.clone(), Chunk::error(tid.clone(), e.to_string())));
                self.finish(&tid);
            }
        }
        let stalled: Vec<TaskId> = self
            .in_flight
            .iter()
            .filter(|(_, f)| f.last_chunk_at.elapsed() >= STALL_LIMIT)
            .map(|(tid, _)| tid.clone())
            .collect();
        for tid in stalled {
            let mut c = Chunk::token(tid.clone(), 0, "");
            c.is_final = true;
            c.error = Some(format!(
                "completion stream stalled >{}s",
                STALL_LIMIT.as_secs()
            ));
            out.push((tid.clone(), c));
            self.finish(&tid);
        }
        // Child died mid-stream? Requests it never answered are retried on
        // the respawned child; ones with output already sent fail.
        if !self.in_flight.is_empty() && self.proc.exited() {
            out.extend(self.on_child_death());
        }
        if out.is_empty() {
            out = self.progress_all();
        }
        Ok(out)
    }

    fn cancel(&mut self, task_id: &TaskId) {
        self.pending.retain(|t| &t.task_id != task_id);
        self.finish(task_id);
    }

    fn close(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
        for (_, mut f) in self.in_flight.drain() {
            f.abort();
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

    #[test]
    fn sse_tool_call_fragments_emit_hermes_block_on_the_final() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        // fragmented delta.tool_calls, the way llama-server streams them
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]}}]}"#,
            &tid,
            &mut st,
        );
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"ci"}}]}}]}"#,
            &tid,
            &mut st,
        );
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\": \"Paris\"}"}}]},"finish_reason":"tool_calls"}]}"#,
            &tid,
            &mut st,
        );
        let (_go, out) = collect("data: [DONE]", &tid, &mut st);
        let chunks: Vec<Chunk> = out.into_iter().map(|r| r.unwrap().1).collect();
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].text,
            r#"<tool_call>{"arguments":{"city":"Paris"},"name":"get_weather"}</tool_call>"#
        );
        assert!(chunks[0].is_final);
        // unparseable arguments still surface as a string
        let tid2 = "t2".to_string();
        let mut st2 = SseState::default();
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"not-json"}}]}}]}"#,
            &tid2,
            &mut st2,
        );
        let (_go, out) = collect("data: [DONE]", &tid2, &mut st2);
        let text = &out[0].as_ref().unwrap().1.text;
        assert_eq!(
            text,
            r#"<tool_call>{"arguments":"not-json","name":"f"}</tool_call>"#
        );
    }

    /// [DONE] emits the assembled calls and drains them; the clean-EOF path
    /// that runs next must not emit them a second time.
    #[test]
    fn sse_tool_calls_emit_once_across_done_and_eof() {
        let tid = "t1".to_string();
        let mut st = SseState::default();
        collect(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            &tid,
            &mut st,
        );
        let (_go, out) = collect("data: [DONE]", &tid, &mut st);
        assert_eq!(
            out.iter()
                .filter(|r| r.as_ref().unwrap().1.text.contains("<tool_call>"))
                .count(),
            1
        );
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
            }
        }
        assert_eq!(
            total, 0,
            "no total is invented before successful completion"
        );
        let (_, out) = collect("data: [DONE]", &tid, &mut st);
        assert_eq!(out.len(), 1);
        assert!(out[0].as_ref().unwrap().1.text.contains("get_weather"));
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
        let sycl = Accelerator::Sycl;
        let (a, ngl) = llama_device_args("GPU", sycl, 99);
        assert_eq!(a, ["--device", "SYCL0"]);
        assert_eq!(ngl, 99);
        let (a, ngl) = llama_device_args("GPU.1", sycl, 99);
        assert_eq!(a, ["--device", "SYCL1"]);
        assert_eq!(ngl, 99);
        for cpu in ["CPU", "cpu", "Cpu"] {
            let (a, ngl) = llama_device_args(cpu, sycl, 99);
            assert_eq!(a, ["--device", "none"], "{cpu}");
            assert_eq!(ngl, 0, "{cpu}");
        }
        for verbatim in ["SYCL1", "Vulkan0", "SYCL0,SYCL1", "GPU.x"] {
            let (a, ngl) = llama_device_args(verbatim, sycl, 12);
            assert_eq!(a, ["--device", verbatim], "{verbatim}");
            assert_eq!(ngl, 12, "{verbatim}");
        }
    }

    #[test]
    fn listed_device_checks_each_index_and_uses_the_builds_hip_prefix() {
        let devices = parse_list_devices("HIP0: AMD (8192 MiB, 7000 MiB free)");
        let (args, _) = llama_device_args("HIP.0", Accelerator::Hip, 999);
        assert_eq!(
            listed_device(&args[1], Accelerator::Hip, &devices).unwrap(),
            "HIP0"
        );
        assert!(listed_device("HIP0,HIP1", Accelerator::Hip, &devices).is_err());
        assert_eq!(
            llama_device_args("Metal.1", Accelerator::Metal, 999).0[1],
            "MTL1"
        );
    }

    #[test]
    fn llama_device_args_follow_the_accelerator() {
        let cuda = Accelerator::Cuda;
        for (dev, want) in [
            ("GPU", "CUDA0"),
            ("GPU.1", "CUDA1"),
            ("CUDA", "CUDA0"),
            ("CUDA.0", "CUDA0"),
            ("cuda.2", "CUDA2"),
            ("CUDA0", "CUDA0"),
            ("CUDA0,CUDA1", "CUDA0,CUDA1"),
        ] {
            assert_eq!(
                llama_device_args(dev, cuda, 999).0,
                ["--device", want],
                "{dev}"
            );
        }
        assert_eq!(
            llama_device_args("GPU", Accelerator::Vulkan, 999).0[1],
            "Vulkan0"
        );
        assert_eq!(
            llama_device_args("GPU.1", Accelerator::Metal, 999).0[1],
            "MTL1"
        );
        assert_eq!(
            llama_device_args("GPU", Accelerator::Hip, 999).0[1],
            "ROCm0"
        );
        // a CPU accelerator keeps every layer on the host whatever --device says
        assert_eq!(
            llama_device_args("GPU", Accelerator::Cpu, 999),
            (vec!["--device".to_string(), "none".to_string()], 0)
        );
    }

    /// The warm-up sends one ~200-token prompt for a single token and
    /// succeeds only on a 200; anything else fails the load attempt.
    #[test]
    fn warm_up_sends_one_long_prompt_and_needs_a_200() {
        for (reply, ok) in [
            ("HTTP/1.1 200 OK", true),
            ("HTTP/1.1 503 Loading", false),
            ("HTTP/1.1 503 retry in 200 ms", false),
        ] {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let server = std::thread::spawn(move || {
                let (s, _) = l.accept().unwrap();
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut len = 0usize;
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = vec![0u8; len];
                r.read_exact(&mut body).unwrap();
                let mut s = s;
                s.write_all(format!("{reply}\r\n\r\n{{}}").as_bytes())
                    .unwrap();
                (
                    head,
                    serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
                )
            });
            let got = warm_up(port, Duration::from_secs(5), &AtomicBool::new(false));
            let (head, body) = server.join().unwrap();
            assert!(head.starts_with("POST /completion "), "{head}");
            assert_eq!(body["n_predict"], 1);
            assert_eq!(
                body["prompt"].as_str().unwrap().split_whitespace().count(),
                2 * WARMUP_WORDS
            );
            assert_eq!(got.is_ok(), ok, "{reply}: {got:?}");
        }
    }

    #[test]
    fn warm_up_obeys_deadline_and_abort_while_waiting_for_status() {
        for cancel in [false, true] {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let abort = Arc::new(AtomicBool::new(false));
            let flag = abort.clone();
            let server = std::thread::spawn(move || {
                let (mut s, _) = l.accept().unwrap();
                let mut buf = [0; 1024];
                s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                assert!(s.read(&mut buf).unwrap() > 0);
                flag.store(cancel, Ordering::Relaxed);
                while let Ok(n) = s.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                }
            });
            let timeout = if cancel {
                Duration::from_secs(5)
            } else {
                Duration::from_millis(250)
            };
            let err = warm_up(port, timeout, &abort).unwrap_err();
            assert!(
                err.contains(if cancel { "aborted" } else { "timeout" }),
                "{err}"
            );
            server.join().unwrap();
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
        let first = dir.path().join("m-00001-of-00002.gguf");
        for part in [&first, &dir.path().join("m-00002-of-00002.gguf")] {
            std::fs::File::create(part)
                .unwrap()
                .set_len(1 << 30)
                .unwrap();
        }
        assert_eq!(auto_load_timeout(&first), Duration::from_secs(76));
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
            "-np",
            "--parallel",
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
        test_engine_with_slots(port, 1)
    }

    #[test]
    fn warm_up_skips_small_or_unknown_windows_and_cpu_offload() {
        let mut cfg = cfg_for(PathBuf::from("/bin/true"), 0);
        cfg.accelerator = Accelerator::Cuda;
        cfg.ngl = 999;
        for ctx in [0, 128, 256] {
            cfg.ctx = ctx;
            assert!(!needs_warm_up(&cfg));
        }
        cfg.ctx = 4096;
        assert!(needs_warm_up(&cfg));
        cfg.ngl = 0;
        assert!(!needs_warm_up(&cfg));
    }

    fn test_engine_with_slots(port: u16, parallel: u32) -> LlamaCppEngine {
        let mut cfg = cfg_for(PathBuf::from("/bin/true"), 0);
        cfg.parallel = parallel;
        LlamaCppEngine::new(
            Arc::new(cfg),
            SpawnedChild {
                port,
                child: Command::new("sleep").arg("60").spawn().unwrap(),
                stderr_drain: None,
                #[cfg(windows)]
                _job: None,
            },
        )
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

    /// Tool calls reach the API when llama-server has ended the answer, so
    /// they and the tokens they took ride the final chunk: on a chunk of its
    /// own, a call could make the API's context-window cut end the answer
    /// there, without the calls after it and the real finish reason. The
    /// total stays what llama-server reports, with a `[DONE]` line and
    /// without one.
    #[test]
    fn engine_sends_whole_tool_calls_on_the_final_chunk() {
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
            assert_eq!(counts, [10, 140], "{case}");
            let last = &chunks[1];
            assert!(last.is_final, "{case}");
            assert!(
                last.text.contains("Paris") && last.text.contains("Rome"),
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

    /// Multi-connection mock of llama-server: every connection streams
    /// `tokens` SSE deltas `"<k>:<i> "`, `gap` apart, where `k` comes from
    /// the request's `req-<k>` user message. Tracks the peak number of
    /// open streams and which streams the client hung up on.
    struct MultiServer {
        port: u16,
        peak: Arc<std::sync::atomic::AtomicUsize>,
        hung_up: Arc<Mutex<Vec<u32>>>,
    }

    fn multi_server(requests: usize, tokens: usize, gap: Duration) -> MultiServer {
        use std::sync::atomic::AtomicUsize;
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let hung_up = Arc::new(Mutex::new(Vec::new()));
        let (p, h) = (peak.clone(), hung_up.clone());
        std::thread::spawn(move || {
            for conn in l.incoming().take(requests) {
                let Ok(mut s) = conn else { return };
                let (live, peak, hung_up) = (live.clone(), p.clone(), h.clone());
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(s.try_clone().unwrap());
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap();
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0u8; len];
                    reader.read_exact(&mut body).unwrap();
                    let body = String::from_utf8(body).unwrap();
                    let at = body.find("req-").unwrap() + 4;
                    let k: u32 = body[at..]
                        .chars()
                        .take_while(char::is_ascii_digit)
                        .collect::<String>()
                        .parse()
                        .unwrap();
                    let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    let mut send = |b: &[u8]| s.write_all(b).and_then(|()| s.flush());
                    let mut ok =
                        send(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").is_ok();
                    for i in 0..tokens {
                        if !ok {
                            break;
                        }
                        std::thread::sleep(gap);
                        let ev = format!(
                            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{k}:{i} \"}}}}]}}\n\n"
                        );
                        ok = send(ev.as_bytes()).is_ok();
                    }
                    if ok {
                        ok = send(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n").is_ok();
                    }
                    if !ok {
                        hung_up.lock().unwrap().push(k);
                    }
                    live.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        MultiServer {
            port,
            peak,
            hung_up,
        }
    }

    fn numbered_task(k: u32) -> GenerationTask {
        let mut t = GenerationTask::new(format!("task-{k}"), "ignored");
        t.messages = vec![ChatTurn {
            role: "user".into(),
            content: format!("req-{k}"),
            ..Default::default()
        }];
        t
    }

    /// Step until every task in `want` has a final chunk (or `deadline`),
    /// asserting no chunk ever lands on a task it does not belong to.
    fn drain_all(
        engine: &mut LlamaCppEngine,
        want: &[u32],
        mut on_step: impl FnMut(&mut LlamaCppEngine, &[(TaskId, Chunk)]),
    ) -> HashMap<TaskId, String> {
        let mut text: HashMap<TaskId, String> = HashMap::new();
        let mut finals = std::collections::HashSet::new();
        let deadline = Instant::now() + Duration::from_secs(30);
        while finals.len() < want.len() {
            assert!(Instant::now() < deadline, "timed out; finals {finals:?}");
            let batch = engine.step().unwrap();
            assert!(!batch.is_empty(), "empty step with work outstanding");
            for (tid, c) in &batch {
                assert_eq!(tid, &c.task_id, "chunk routed to the wrong task");
                assert!(c.error.is_none(), "{tid}: {:?}", c.error);
                if !c.text.is_empty() {
                    let k = tid.strip_prefix("task-").unwrap();
                    // zero cross-request leakage: every token names its own request
                    assert!(
                        c.text.starts_with(&format!("{k}:")),
                        "{tid} got {:?}",
                        c.text
                    );
                    text.entry(tid.clone()).or_default().push_str(&c.text);
                }
                if c.is_final {
                    assert!(finals.insert(tid.clone()), "{tid} finished twice");
                }
            }
            on_step(engine, &batch);
        }
        text
    }

    /// C=4 on 4 slots: all four requests stream at once (the server sees
    /// four open streams), each gets exactly its own tokens in order.
    #[test]
    fn engine_serves_four_overlapped_requests_without_leakage() {
        let srv = multi_server(4, 12, Duration::from_millis(15));
        let mut engine = test_engine_with_slots(srv.port, 4);
        for k in 0..4 {
            engine.submit(numbered_task(k)).unwrap();
        }
        let text = drain_all(&mut engine, &[0, 1, 2, 3], |_, _| {});
        assert_eq!(
            srv.peak.load(Ordering::SeqCst),
            4,
            "streams did not overlap"
        );
        for k in 0..4u32 {
            let want: String = (0..12).map(|i| format!("{k}:{i} ")).collect();
            assert_eq!(text[&format!("task-{k}")], want);
        }
        assert!(engine.in_flight.is_empty());
    }

    /// More requests than slots: the engine never opens more streams than
    /// `--parallel`, and the queued requests start as slots free up.
    #[test]
    fn engine_queues_requests_beyond_its_slots() {
        let srv = multi_server(5, 4, Duration::from_millis(10));
        let mut engine = test_engine_with_slots(srv.port, 2);
        for k in 0..5 {
            engine.submit(numbered_task(k)).unwrap();
        }
        let text = drain_all(&mut engine, &[0, 1, 2, 3, 4], |e, _| {
            assert!(e.in_flight.len() <= 2, "{} in flight", e.in_flight.len());
        });
        assert_eq!(srv.peak.load(Ordering::SeqCst), 2);
        assert_eq!(text.len(), 5);
    }

    /// Cancelling one of four overlapped requests ends only that stream:
    /// no chunk for it after `cancel`, the child sees the hang-up (and
    /// frees the slot), the other three finish intact.
    #[test]
    fn engine_cancel_one_of_four_stops_only_that_stream() {
        let srv = multi_server(4, 60, Duration::from_millis(10));
        let mut engine = test_engine_with_slots(srv.port, 4);
        for k in 0..4 {
            engine.submit(numbered_task(k)).unwrap();
        }
        let victim = "task-2".to_string();
        let mut cancelled = false;
        let text = drain_all(&mut engine, &[0, 1, 3], |e, batch| {
            if cancelled {
                assert!(
                    batch.iter().all(|(tid, _)| tid != &victim),
                    "chunk for a cancelled task"
                );
            } else if batch
                .iter()
                .any(|(tid, c)| tid == &victim && !c.text.is_empty())
            {
                e.cancel(&victim);
                cancelled = true;
                assert!(!e.in_flight.contains_key(&victim));
            }
        });
        assert!(cancelled);
        for k in [0u32, 1, 3] {
            let want: String = (0..60).map(|i| format!("{k}:{i} ")).collect();
            assert_eq!(text[&format!("task-{k}")], want);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !srv.hung_up.lock().unwrap().contains(&2) {
            assert!(Instant::now() < deadline, "server never saw the cancel");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(*srv.hung_up.lock().unwrap(), vec![2]);
    }

    #[test]
    fn stale_reader_cannot_finish_a_reused_task_id() {
        let srv = multi_server(2, 4, Duration::from_millis(10));
        let mut engine = test_engine(srv.port);
        let task = numbered_task(0);
        let tid = task.task_id.clone();
        engine.submit(task.clone()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !engine
            .step()
            .unwrap()
            .iter()
            .any(|(_, c)| !c.text.is_empty())
        {
            assert!(Instant::now() < deadline, "no token before cancellation");
        }
        let seq = engine.in_flight[&tid].seq;
        engine.cancel(&tid);
        engine
            .tx
            .send((tid.clone(), seq, StreamMsg::Closed))
            .unwrap();
        engine.submit(task).unwrap();
        let text = drain_all(&mut engine, &[0], |_, _| {});
        assert_eq!(text[&tid], "0:0 0:1 0:2 0:3 ");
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
        assert!(engine.in_flight.contains_key(&tid));
        // Past the stall limit since the last real chunk: a final error.
        engine.in_flight.get_mut(&tid).unwrap().last_chunk_at = Instant::now() - STALL_LIMIT;
        let out = engine.step().unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].1.is_final);
        assert!(
            out[0].1.error.as_deref().unwrap().contains("stalled"),
            "{:?}",
            out[0].1
        );
        assert!(engine.in_flight.is_empty());
        drop(engine);
        server.join().unwrap();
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
            accelerator: Accelerator::Sycl,
            ctx: 128,
            parallel: 1,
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
