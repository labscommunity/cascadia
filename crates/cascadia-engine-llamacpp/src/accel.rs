//! Vendor-neutral device selection for the llama.cpp engine.
//!
//! A llama-server build drives one GPU API (CUDA, HIP, SYCL, Metal, Vulkan)
//! or only the CPU. This module names that API ([`Accelerator`]) and reads
//! what a build and the host actually offer (`llama-server --list-devices`,
//! `nvidia-smi`). It also picks the slot count (`--parallel`) that fits the
//! device's free memory. The CLI runs the probes and passes their output in;
//! only the GGUF readers touch the disk.

use std::io::{BufReader, Read};
use std::path::Path;

/// The GPU API a llama-server build drives. `Auto` is only ever a request;
/// [`resolve_accelerator`] turns it into a concrete one before spawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accelerator {
    Auto,
    Cuda,
    Hip,
    Sycl,
    Metal,
    Vulkan,
    Cpu,
}

/// Auto-detection order: native vendor APIs first, Vulkan as the portable
/// fallback.
const AUTO_ORDER: [Accelerator; 5] = [
    Accelerator::Cuda,
    Accelerator::Hip,
    Accelerator::Sycl,
    Accelerator::Metal,
    Accelerator::Vulkan,
];

impl Accelerator {
    /// llama.cpp's device-name prefix for this API (`CUDA0`, `ROCm0`,
    /// `SYCL0`, `MTL0`, `Vulkan0`). `None` for CPU and Auto.
    pub fn llama_prefix(self) -> Option<&'static str> {
        match self {
            Self::Cuda => Some("CUDA"),
            Self::Hip => Some("ROCm"),
            Self::Sycl => Some("SYCL"),
            Self::Metal => Some("MTL"),
            Self::Vulkan => Some("Vulkan"),
            Self::Auto | Self::Cpu => None,
        }
    }

    /// The accelerator a llama.cpp device name (`CUDA0`, `SYCL1`, ...)
    /// belongs to.
    pub fn of_llama_device(name: &str) -> Option<Self> {
        let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
        AUTO_ORDER.into_iter().find(|a| {
            a.llama_prefix().is_some_and(|p| p.eq_ignore_ascii_case(stem))
                // HIP builds have named their devices both ways
                || (*a == Self::Hip && stem.eq_ignore_ascii_case("HIP"))
        })
    }
}

impl std::str::FromStr for Accelerator {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Ok(match raw.to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "cuda" => Self::Cuda,
            "hip" | "rocm" => Self::Hip,
            "sycl" => Self::Sycl,
            "metal" => Self::Metal,
            "vulkan" => Self::Vulkan,
            "cpu" => Self::Cpu,
            _ => {
                return Err(format!(
                    "invalid accelerator '{raw}' (expected auto, cuda, vulkan, metal, sycl, hip or cpu)"
                ))
            }
        })
    }
}

impl std::fmt::Display for Accelerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Sycl => "sycl",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        })
    }
}

/// One NVIDIA GPU as `nvidia-smi` reports it. Cascadia names it `CUDA.<index>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaGpu {
    pub index: u32,
    pub name: String,
    pub memory_total_mib: u64,
    pub memory_free_mib: u64,
    pub driver_version: String,
}

/// `nvidia-smi` arguments whose output [`parse_nvidia_smi`] reads.
pub const NVIDIA_SMI_ARGS: &[&str] = &[
    "--query-gpu=index,name,memory.total,memory.free,driver_version",
    "--format=csv,noheader,nounits",
];

/// Parse `nvidia-smi` CSV output (see [`NVIDIA_SMI_ARGS`]). Lines that do not
/// have five fields with numeric index and memory are skipped, so an error
/// message from a driver-less `nvidia-smi` yields no GPUs.
pub fn parse_nvidia_smi(out: &str) -> Vec<NvidiaGpu> {
    out.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, name, total, free, driver] = f.as_slice() else {
                return None;
            };
            Some(NvidiaGpu {
                index: index.parse().ok()?,
                name: name.to_string(),
                memory_total_mib: total.parse().ok()?,
                memory_free_mib: free.parse().ok()?,
                driver_version: driver.to_string(),
            })
        })
        .collect()
}

/// One device a llama-server build lists with `--list-devices`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaDevice {
    /// llama.cpp device name: `CUDA0`, `SYCL1`, `Vulkan0`, ...
    pub name: String,
    pub description: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// Parse `llama-server --list-devices` output. Device lines look like
/// `  CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8150 MiB, 7043 MiB free)`;
/// backend-loader and init lines around them are skipped.
pub fn parse_list_devices(out: &str) -> Vec<LlamaDevice> {
    out.lines()
        .filter_map(|line| {
            let (name, rest) = line.trim().split_once(": ")?;
            let valid_name = name.chars().all(|c| c.is_ascii_alphanumeric())
                && name.ends_with(|c: char| c.is_ascii_digit());
            if !valid_name {
                return None;
            }
            let open = rest.rfind('(')?;
            let mem = rest[open + 1..].trim_end_matches(')');
            let (total, free) = mem.split_once(',')?;
            Some(LlamaDevice {
                name: name.to_string(),
                description: rest[..open].trim().to_string(),
                total_mib: total.trim().strip_suffix("MiB")?.trim().parse().ok()?,
                free_mib: free.trim().strip_suffix("MiB free")?.trim().parse().ok()?,
            })
        })
        .collect()
}

/// The accelerator a cascadia `--device` value names on its own:
/// `CUDA.0` -> CUDA, `SYCL1` -> SYCL, `CPU` -> CPU. `GPU`/`GPU.N` name none.
fn accelerator_of_device(device: &str) -> Option<Accelerator> {
    if device.eq_ignore_ascii_case("cpu") || device.eq_ignore_ascii_case("none") {
        return Some(Accelerator::Cpu);
    }
    let stem = device.split(['.', ',']).next().unwrap_or(device);
    Accelerator::of_llama_device(stem).or_else(|| {
        stem.eq_ignore_ascii_case("metal")
            .then_some(Accelerator::Metal)
    })
}

/// Turn the requested accelerator into the one the child will use.
///
/// - `--device CPU` requires `auto` or `cpu`; a device that names an API
///   (`CUDA.0`, `SYCL1`) decides `auto`.
/// - `auto` takes the first API in [`AUTO_ORDER`] the build lists a device
///   for. A build that lists no device is CPU-only. When the listing could
///   not be read (`listed == None`, e.g. an older build), an NVIDIA GPU on
///   the host means CUDA, otherwise SYCL, the engine's historical default.
/// - An explicit API the build does not list is an error: the child would
///   otherwise fail at load with a less direct message, or run on the CPU.
pub fn resolve_accelerator(
    requested: Accelerator,
    device: &str,
    listed: Option<&[LlamaDevice]>,
    nvidia_present: bool,
) -> Result<Accelerator, String> {
    let from_device = accelerator_of_device(device);
    if requested != Accelerator::Auto
        && device
            .split(',')
            .any(|d| accelerator_of_device(d).is_some_and(|api| api != requested))
    {
        return Err(format!(
            "--accelerator {requested} conflicts with --device {device}; use --device GPU for GPU acceleration"
        ));
    }
    if from_device == Some(Accelerator::Cpu) || requested == Accelerator::Cpu {
        return Ok(Accelerator::Cpu);
    }
    let has = |a: Accelerator| {
        listed.is_some_and(|l| {
            l.iter()
                .any(|d| Accelerator::of_llama_device(&d.name) == Some(a))
        })
    };
    let chosen = match (requested, from_device) {
        (Accelerator::Auto, Some(a)) => a,
        (Accelerator::Auto, None) => {
            return Ok(match listed {
                Some([]) => Accelerator::Cpu,
                Some(_) => AUTO_ORDER
                    .into_iter()
                    .find(|a| has(*a))
                    .ok_or("no supported GPU API in --list-devices; use --accelerator cpu for CPU inference")?,
                None if nvidia_present => Accelerator::Cuda,
                None => Accelerator::Sycl,
            });
        }
        (explicit, _) => explicit,
    };
    if listed.is_some() && !has(chosen) {
        let names: Vec<&str> = listed
            .unwrap_or_default()
            .iter()
            .map(|d| d.name.as_str())
            .collect();
        return Err(format!(
            "this llama-server build offers no {chosen} device (it lists: {}); \
             use a {chosen} build of llama.cpp or pick --accelerator auto",
            if names.is_empty() {
                "none, CPU only".to_string()
            } else {
                names.join(", ")
            }
        ));
    }
    Ok(chosen)
}

/// Requested `--parallel` slot count: `auto` sizes it from free device
/// memory (see [`auto_parallel`]), a number is used as given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parallel {
    Auto,
    Slots(u32),
}

/// Most slots `auto` opens: llama-server's own auto default.
pub const AUTO_PARALLEL_MAX: u32 = 4;

/// Device memory `auto` keeps free for compute buffers and the CUDA/SYCL
/// context, beyond weights and KV.
const AUTO_PARALLEL_RESERVE_MIB: u64 = 1024;

impl std::str::FromStr for Parallel {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        match raw.parse::<u32>() {
            Ok(n @ 1..=256) => Ok(Self::Slots(n)),
            _ => Err(format!(
                "invalid --llama-parallel '{raw}' (expected 'auto' or 1..=256)"
            )),
        }
    }
}

impl std::fmt::Display for Parallel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Slots(n) => write!(f, "{n}"),
        }
    }
}

/// Slots that fit: free device memory, minus the weights (see
/// [`gguf_model_bytes`]) and a fixed reserve, divided by one slot's f16 KV
/// cache (`ctx` tokens), clamped to `1..=AUTO_PARALLEL_MAX`. Any unknown
/// input gives 1, the engine's historical value. This estimates attention
/// KV only, not recurrent state or extra draft models.
pub fn auto_parallel(
    free_mib: Option<u64>,
    model_bytes: Option<u64>,
    kv_bytes_per_token: Option<u64>,
    ctx: u32,
) -> u32 {
    let (Some(free), Some(model_bytes), Some(kv)) = (free_mib, model_bytes, kv_bytes_per_token)
    else {
        return 1;
    };
    if ctx == 0 || kv == 0 || model_bytes == 0 {
        return 1;
    }
    // llama.cpp pads the per-sequence cache to a multiple of 256.
    let padded = u64::from(ctx).next_multiple_of(256);
    let slot_mib = kv.saturating_mul(padded).div_ceil(1 << 20);
    let spare = free.saturating_sub(model_bytes.div_ceil(1 << 20) + AUTO_PARALLEL_RESERVE_MIB);
    (spare / slot_mib).clamp(1, u64::from(AUTO_PARALLEL_MAX)) as u32
}

/// Bytes the model's weights take on disk. A split GGUF names its first
/// shard (`<stem>-00001-of-00003.gguf`, llama.cpp's `gguf-split` naming)
/// and loads every shard, so all of them count. `None` when the file or
/// any shard is unreadable.
pub fn gguf_model_bytes(path: &Path) -> Option<u64> {
    let len = |p: &Path| {
        std::fs::metadata(p)
            .ok()
            .filter(|m| m.is_file() && m.len() > 0)
            .map(|m| m.len())
    };
    let name = path.file_name()?.to_str()?;
    // `<stem>-NNNNN-of-MMMMM.gguf`: 5-digit shard index and count
    let split = name.strip_suffix(".gguf").and_then(|rest| {
        let (head, count) = rest.rsplit_once("-of-")?;
        let (stem, index) = head.rsplit_once('-')?;
        let digits = |t: &str| t.len() == 5 && t.bytes().all(|b| b.is_ascii_digit());
        (digits(index) && digits(count)).then_some((stem, index, count))
    });
    let Some((stem, index, count)) = split else {
        return len(path);
    };
    let n: u32 = count.parse().ok()?;
    if !(1..=n).contains(&index.parse().ok()?) {
        return None;
    }
    (1..=n).try_fold(0u64, |sum, i| {
        sum.checked_add(len(
            &path.with_file_name(format!("{stem}-{i:05}-of-{count}.gguf"))
        )?)
    })
}

/// f16 KV cache bytes per token from a GGUF's attention metadata:
/// `sum over layers of head_count_kv * (key_length + value_length) * 2`.
/// `key_length`/`value_length` default to `embedding_length / head_count`.
/// `None` when the file is not GGUF or lacks the keys.
pub fn gguf_kv_bytes_per_token(path: &Path) -> Option<u64> {
    let meta = read_gguf_ints(path).ok()?;
    let arch = meta.arch.as_deref()?;
    let get = |k: &str| meta.ints.get(&format!("{arch}.{k}"));
    let scalar = |k: &str| match get(k)?.as_slice() {
        [x] if *x > 0 => Some(*x),
        _ => None,
    };
    let layers = scalar("block_count")?;
    let head_dim = || -> Option<u64> {
        let embd = scalar("embedding_length")?;
        let heads = scalar("attention.head_count")?;
        (embd % heads == 0).then_some(embd / heads)
    };
    let k =
        get("attention.key_length").map_or_else(head_dim, |_| scalar("attention.key_length"))?;
    let v = get("attention.value_length")
        .map_or_else(|| Some(k), |_| scalar("attention.value_length"))?;
    let kv_heads = get("attention.head_count_kv").or_else(|| get("attention.head_count"))?;
    // per-layer arrays (hybrid models) sum; a scalar applies to every layer
    let total_heads = match kv_heads.as_slice() {
        [heads] => heads.checked_mul(layers)?,
        heads if heads.len() as u64 == layers => {
            heads.iter().copied().try_fold(0u64, u64::checked_add)?
        }
        _ => return None,
    };
    let bytes = total_heads.checked_mul(k.checked_add(v)?)?.checked_mul(2)?;
    (bytes > 0).then_some(bytes)
}

/// Integer metadata of a GGUF header, plus `general.architecture`.
#[derive(Default)]
struct GgufInts {
    arch: Option<String>,
    /// Scalars as one-element vectors; integer arrays in full.
    ints: std::collections::HashMap<String, Vec<u64>>,
}

/// Walk a GGUF header's key/value section, keeping integer values and the
/// architecture string and seeking past everything else (the tokenizer
/// arrays run to megabytes).
fn read_gguf_ints(path: &Path) -> std::io::Result<GgufInts> {
    use std::io::{Error, ErrorKind};
    let bad = |m: &str| Error::new(ErrorKind::InvalidData, m.to_string());
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let skip = |r: &mut BufReader<std::fs::File>, n: u64| {
        r.seek_relative(i64::try_from(n).map_err(|_| bad("invalid GGUF length"))?)
    };
    let mut u32b = [0u8; 4];
    let mut u64b = [0u8; 8];
    let mut rd_u32 = |r: &mut BufReader<std::fs::File>| -> std::io::Result<u32> {
        r.read_exact(&mut u32b)?;
        Ok(u32::from_le_bytes(u32b))
    };
    let rd_u64 = |r: &mut BufReader<std::fs::File>, b: &mut [u8; 8]| -> std::io::Result<u64> {
        r.read_exact(b)?;
        Ok(u64::from_le_bytes(*b))
    };
    if rd_u32(&mut r)? != u32::from_le_bytes(*b"GGUF") {
        return Err(bad("not a GGUF file"));
    }
    if !matches!(rd_u32(&mut r)?, 2 | 3) {
        return Err(bad("unsupported GGUF version"));
    }
    let _tensors = rd_u64(&mut r, &mut u64b)?;
    let kv_count = rd_u64(&mut r, &mut u64b)?;
    let mut out = GgufInts::default();
    // fixed byte width of a scalar GGUF type; strings (8) and arrays (9)
    // are variable
    let width = |t: u32| match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    let read_int = |r: &mut BufReader<std::fs::File>, t: u32| -> std::io::Result<Option<u64>> {
        let mut b = [0u8; 8];
        Ok(match t {
            0 | 1 => {
                r.read_exact(&mut b[..1])?;
                Some(u64::from(b[0]))
            }
            2 | 3 => {
                r.read_exact(&mut b[..2])?;
                Some(u64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            4 | 5 => {
                r.read_exact(&mut b[..4])?;
                Some(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            10 | 11 => {
                r.read_exact(&mut b)?;
                Some(u64::from_le_bytes(b))
            }
            _ => None,
        })
    };
    for _ in 0..kv_count {
        let klen = rd_u64(&mut r, &mut u64b)?;
        if klen > 1 << 16 {
            return Err(bad("GGUF key too long"));
        }
        let mut key = vec![0u8; klen as usize];
        r.read_exact(&mut key)?;
        let key = String::from_utf8_lossy(&key).into_owned();
        let t = rd_u32(&mut r)?;
        match t {
            8 => {
                let n = rd_u64(&mut r, &mut u64b)?;
                if key == "general.architecture" && n < 256 {
                    let mut s = vec![0u8; n as usize];
                    r.read_exact(&mut s)?;
                    out.arch = Some(String::from_utf8_lossy(&s).into_owned());
                } else {
                    skip(&mut r, n)?;
                }
            }
            9 => {
                let et = rd_u32(&mut r)?;
                let n = rd_u64(&mut r, &mut u64b)?;
                if et == 8 {
                    for _ in 0..n {
                        let sl = rd_u64(&mut r, &mut u64b)?;
                        skip(&mut r, sl)?;
                    }
                } else if matches!(et, 0..=5 | 10 | 11) && n <= 4096 {
                    let mut vals = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        vals.extend(read_int(&mut r, et)?);
                    }
                    out.ints.insert(key, vals);
                } else {
                    let w = width(et).ok_or_else(|| bad("nested GGUF array"))?;
                    skip(
                        &mut r,
                        n.checked_mul(w)
                            .ok_or_else(|| bad("invalid GGUF array length"))?,
                    )?;
                }
            }
            _ => match read_int(&mut r, t)? {
                Some(v) => {
                    out.ints.insert(key, vec![v]);
                }
                None => {
                    let w = width(t).ok_or_else(|| bad("unknown GGUF value type"))?;
                    r.seek_relative(w as i64)?;
                }
            },
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_csv_parses_and_skips_junk() {
        let out = "0, NVIDIA GeForce RTX 5060 Laptop GPU, 8151, 7315, 610.88\n\
                   1, NVIDIA RTX 5070, 12227, 11800, 610.88\n\
                   NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n";
        let gpus = parse_nvidia_smi(out);
        assert_eq!(gpus.len(), 2);
        assert_eq!(
            gpus[0],
            NvidiaGpu {
                index: 0,
                name: "NVIDIA GeForce RTX 5060 Laptop GPU".into(),
                memory_total_mib: 8151,
                memory_free_mib: 7315,
                driver_version: "610.88".into(),
            }
        );
        assert_eq!(gpus[1].index, 1);
        assert!(parse_nvidia_smi("").is_empty());
        assert!(parse_nvidia_smi("[N/A], x, y, z, w").is_empty());
    }

    const HONOR_LIST: &str = "\
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8150 MiB):
  Device 0: NVIDIA GeForce RTX 5060 Laptop GPU, compute capability 12.0, VMM: yes, VRAM: 8150 MiB
load_backend: loaded CUDA backend from C:\\cascadia-cuda-test\\bin\\ggml-cuda.dll
load_backend: loaded CPU backend from C:\\cascadia-cuda-test\\bin\\ggml-cpu-alderlake.dll
Available devices:
  CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8150 MiB, 7043 MiB free)
";

    #[test]
    fn list_devices_parses_only_device_lines() {
        let d = parse_list_devices(HONOR_LIST);
        assert_eq!(
            d,
            vec![LlamaDevice {
                name: "CUDA0".into(),
                description: "NVIDIA GeForce RTX 5060 Laptop GPU".into(),
                total_mib: 8150,
                free_mib: 7043,
            }]
        );
        let sycl = parse_list_devices(
            "Available devices:\n  SYCL0: Intel(R) Arc(TM) Pro B70 Graphics (32656 MiB, 32000 MiB free)\n  SYCL1: Intel(R) Arc(TM) Pro B70 Graphics (32656 MiB, 31000 MiB free)\n",
        );
        assert_eq!(sycl.len(), 2);
        assert_eq!(sycl[1].name, "SYCL1");
        assert_eq!(sycl[0].description, "Intel(R) Arc(TM) Pro B70 Graphics");
    }

    #[test]
    fn device_names_map_to_accelerators() {
        assert_eq!(
            Accelerator::of_llama_device("CUDA0"),
            Some(Accelerator::Cuda)
        );
        assert_eq!(
            Accelerator::of_llama_device("SYCL12"),
            Some(Accelerator::Sycl)
        );
        assert_eq!(
            Accelerator::of_llama_device("Vulkan1"),
            Some(Accelerator::Vulkan)
        );
        assert_eq!(
            Accelerator::of_llama_device("MTL0"),
            Some(Accelerator::Metal)
        );
        assert_eq!(
            Accelerator::of_llama_device("ROCm0"),
            Some(Accelerator::Hip)
        );
        assert_eq!(Accelerator::of_llama_device("HIP0"), Some(Accelerator::Hip));
        assert_eq!(Accelerator::of_llama_device("BLAS"), None);
    }

    #[test]
    fn accelerator_parses_case_insensitively() {
        for (raw, want) in [
            ("auto", Accelerator::Auto),
            ("CUDA", Accelerator::Cuda),
            ("rocm", Accelerator::Hip),
            ("hip", Accelerator::Hip),
            ("Vulkan", Accelerator::Vulkan),
            ("metal", Accelerator::Metal),
            ("sycl", Accelerator::Sycl),
            ("cpu", Accelerator::Cpu),
        ] {
            assert_eq!(raw.parse::<Accelerator>(), Ok(want), "{raw}");
        }
        assert!("opencl".parse::<Accelerator>().is_err());
    }

    fn dev(name: &str) -> LlamaDevice {
        LlamaDevice {
            name: name.into(),
            description: String::new(),
            total_mib: 8000,
            free_mib: 7000,
        }
    }

    #[test]
    fn auto_prefers_cuda_then_falls_back_in_order() {
        let auto = Accelerator::Auto;
        let both = [dev("Vulkan0"), dev("CUDA0")];
        assert_eq!(
            resolve_accelerator(auto, "GPU", Some(&both), true),
            Ok(Accelerator::Cuda)
        );
        let intel = [dev("SYCL0"), dev("SYCL1")];
        assert_eq!(
            resolve_accelerator(auto, "GPU.1", Some(&intel), false),
            Ok(Accelerator::Sycl)
        );
        assert_eq!(
            resolve_accelerator(auto, "GPU", Some(&[dev("Vulkan0")]), false),
            Ok(Accelerator::Vulkan)
        );
        // a CPU-only build lists nothing
        assert_eq!(
            resolve_accelerator(auto, "GPU", Some(&[]), true),
            Ok(Accelerator::Cpu)
        );
        // unreadable listing: nvidia-smi decides, else the historical SYCL
        assert_eq!(
            resolve_accelerator(auto, "GPU", None, true),
            Ok(Accelerator::Cuda)
        );
        assert_eq!(
            resolve_accelerator(auto, "GPU", None, false),
            Ok(Accelerator::Sycl)
        );
        // a device that names an API decides auto
        assert_eq!(
            resolve_accelerator(auto, "CUDA.0", None, false),
            Ok(Accelerator::Cuda)
        );
        assert_eq!(
            resolve_accelerator(auto, "CPU", Some(&both), true),
            Ok(Accelerator::Cpu)
        );
    }

    #[test]
    fn explicit_accelerator_cannot_silently_run_on_another_backend() {
        let both = [dev("CUDA0"), dev("Vulkan0")];
        for device in ["CPU", "Vulkan0", "CUDA0,Vulkan0"] {
            assert!(resolve_accelerator(Accelerator::Cuda, device, Some(&both), true).is_err());
        }
        assert!(
            resolve_accelerator(Accelerator::Auto, "GPU", Some(&[dev("Other0")]), false).is_err()
        );
        assert_eq!(
            resolve_accelerator(Accelerator::Auto, "Metal.0", None, false),
            Ok(Accelerator::Metal)
        );
    }

    #[test]
    fn explicit_accelerator_must_be_offered_by_the_build() {
        let intel = [dev("SYCL0")];
        let err = resolve_accelerator(Accelerator::Cuda, "GPU", Some(&intel), true).unwrap_err();
        assert!(
            err.contains("no cuda device") && err.contains("SYCL0"),
            "{err}"
        );
        let err = resolve_accelerator(Accelerator::Cuda, "GPU", Some(&[]), true).unwrap_err();
        assert!(err.contains("CPU only"), "{err}");
        assert_eq!(
            resolve_accelerator(Accelerator::Cuda, "GPU", Some(&[dev("CUDA0")]), false),
            Ok(Accelerator::Cuda)
        );
        // unverifiable build: trust the operator
        assert_eq!(
            resolve_accelerator(Accelerator::Vulkan, "GPU", None, false),
            Ok(Accelerator::Vulkan)
        );
        assert_eq!(
            resolve_accelerator(Accelerator::Cpu, "GPU", Some(&intel), false),
            Ok(Accelerator::Cpu)
        );
    }

    #[test]
    fn parallel_parses_auto_and_bounds() {
        assert_eq!("auto".parse::<Parallel>(), Ok(Parallel::Auto));
        assert_eq!("4".parse::<Parallel>(), Ok(Parallel::Slots(4)));
        assert!("0".parse::<Parallel>().is_err());
        assert!("257".parse::<Parallel>().is_err());
        assert!("x".parse::<Parallel>().is_err());
    }

    #[test]
    fn unknown_or_oversized_windows_never_open_extra_slots() {
        for (kv, ctx) in [(1024, 0), (0, 4096), (u64::MAX, 4096)] {
            assert_eq!(auto_parallel(Some(8192), Some(1024), Some(kv), ctx), 1);
        }
        assert_eq!(
            auto_parallel(Some(1024 + 1 + 512), Some(1), Some(1 << 20), 257),
            1
        );
    }

    #[test]
    fn auto_parallel_fits_slots_in_free_memory() {
        const MIB: u64 = 1 << 20;
        // Qwen3-4B Q4_K_M on an 8 GB RTX 5060: 36 layers * 8 kv heads *
        // (128 + 128) * 2 B = 147456 B/token; 4096 ctx = 576 MiB per slot
        let kv = 36 * 8 * 256 * 2;
        let model = Some(2382 * MIB);
        assert_eq!(auto_parallel(Some(7043), model, Some(kv), 4096), 4);
        // little room left: 1 slot, never 0
        assert_eq!(auto_parallel(Some(3600), model, Some(kv), 4096), 1);
        assert_eq!(auto_parallel(Some(1000), model, Some(kv), 4096), 1);
        // room for exactly two
        assert_eq!(
            auto_parallel(Some(2382 + 1024 + 1152), model, Some(kv), 4096),
            2
        );
        // unknowns fall back to one slot
        assert_eq!(auto_parallel(None, model, Some(kv), 4096), 1);
        assert_eq!(auto_parallel(Some(80_000), None, Some(kv), 4096), 1);
        assert_eq!(auto_parallel(Some(80_000), Some(0), None, 4096), 1);
    }

    /// A split GGUF counts every shard: sizing from the first shard alone
    /// would leave the other shards' weights out and open too many slots.
    #[test]
    fn split_gguf_counts_every_shard() {
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let shard = |i: u32, mib: u64| {
            let p = dir.path().join(format!("m-{i:05}-of-00003.gguf"));
            std::fs::File::create(&p)
                .unwrap()
                .set_len(mib * MIB)
                .unwrap();
            p
        };
        let first = shard(1, 2000);
        shard(2, 2000);
        let last = shard(3, 1000);
        assert_eq!(gguf_model_bytes(&first), Some(5000 * MIB));
        assert_eq!(
            gguf_model_bytes(&dir.path().join("m-00004-of-00003.gguf")),
            None
        );
        assert_eq!(
            gguf_model_bytes(&dir.path().join("m-00001-of-00000.gguf")),
            None
        );
        // whichever shard is named, the whole model counts
        assert_eq!(gguf_model_bytes(&last), Some(5000 * MIB));
        // 7043 MiB free, 576 MiB per slot: one shard alone (2000 MiB) leaves
        // room for 4 slots, the whole model (5000 MiB) for 1
        let kv = Some(36 * 8 * 256 * 2);
        assert_eq!(auto_parallel(Some(7043), Some(2000 * MIB), kv, 4096), 4);
        assert_eq!(
            auto_parallel(Some(7043), gguf_model_bytes(&first), kv, 4096),
            1
        );
        // a missing shard makes the size unknown, so auto keeps one slot
        std::fs::remove_file(dir.path().join("m-00002-of-00003.gguf")).unwrap();
        assert_eq!(gguf_model_bytes(&first), None);
        // a plain file, and names that only look split, count alone
        for name in ["plain.gguf", "m-1-of-3.gguf", "m-00001-of-00003.GGUF"] {
            let p = dir.path().join(name);
            std::fs::File::create(&p).unwrap().set_len(MIB).unwrap();
            assert_eq!(gguf_model_bytes(&p), Some(MIB), "{name}");
        }
        assert_eq!(gguf_model_bytes(&dir.path().join("missing.gguf")), None);
    }

    /// Minimal GGUF v3 writer for the reader test.
    fn gguf(kvs: &[(&str, Value)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        let s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        for (k, v) in kvs {
            s(&mut b, k);
            match v {
                Value::U32(n) => {
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&n.to_le_bytes());
                }
                Value::F32(f) => {
                    b.extend_from_slice(&6u32.to_le_bytes());
                    b.extend_from_slice(&f.to_le_bytes());
                }
                Value::Str(t) => {
                    b.extend_from_slice(&8u32.to_le_bytes());
                    s(&mut b, t);
                }
                Value::StrArr(items) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&8u32.to_le_bytes());
                    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for t in items {
                        s(&mut b, t);
                    }
                }
                Value::I32Arr(items) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&5u32.to_le_bytes());
                    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for n in items {
                        b.extend_from_slice(&n.to_le_bytes());
                    }
                }
            }
        }
        b
    }

    enum Value {
        U32(u32),
        F32(f32),
        Str(&'static str),
        StrArr(Vec<&'static str>),
        I32Arr(Vec<i32>),
    }

    #[test]
    fn malformed_attention_metadata_does_not_underbudget_slots() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        for heads in [Value::I32Arr(vec![1, 2]), Value::U32(u32::MAX)] {
            std::fs::write(
                &p,
                gguf(&[
                    ("general.architecture", Value::Str("h")),
                    ("h.block_count", Value::U32(4)),
                    ("h.attention.key_length", Value::U32(u32::MAX)),
                    ("h.attention.head_count_kv", heads),
                ]),
            )
            .unwrap();
            assert_eq!(gguf_kv_bytes_per_token(&p), None);
        }
    }

    #[test]
    fn gguf_kv_bytes_reads_attention_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        std::fs::write(
            &p,
            gguf(&[
                ("general.architecture", Value::Str("qwen3")),
                (
                    "tokenizer.ggml.tokens",
                    Value::StrArr(vec!["a", "bb", "<|im_end|>"]),
                ),
                ("qwen3.rope.freq_base", Value::F32(1e6)),
                ("qwen3.block_count", Value::U32(36)),
                ("qwen3.attention.head_count", Value::U32(32)),
                ("qwen3.attention.head_count_kv", Value::U32(8)),
                ("qwen3.attention.key_length", Value::U32(128)),
                ("qwen3.attention.value_length", Value::U32(128)),
            ]),
        )
        .unwrap();
        assert_eq!(gguf_kv_bytes_per_token(&p), Some(36 * 8 * 256 * 2));

        // per-layer kv heads (hybrid: 0 = no attention in that layer) sum;
        // head dim falls back to embedding_length / head_count
        std::fs::write(
            &p,
            gguf(&[
                ("general.architecture", Value::Str("h")),
                ("h.block_count", Value::U32(4)),
                ("h.embedding_length", Value::U32(2048)),
                ("h.attention.head_count", Value::U32(16)),
                ("h.attention.head_count_kv", Value::I32Arr(vec![0, 4, 0, 4])),
            ]),
        )
        .unwrap();
        assert_eq!(gguf_kv_bytes_per_token(&p), Some(8 * 256 * 2));

        std::fs::write(&p, b"not a gguf").unwrap();
        assert_eq!(gguf_kv_bytes_per_token(&p), None);
        assert_eq!(gguf_kv_bytes_per_token(&dir.path().join("missing")), None);
    }
}
