//! Vendor-neutral device selection for the llama.cpp engine.
//!
//! A llama-server build drives one GPU API (CUDA, HIP, SYCL, Metal, Vulkan)
//! or only the CPU. This module names that API ([`Accelerator`]) and reads
//! what a build and the host actually offer (`llama-server --list-devices`,
//! `nvidia-smi`). Every function here is pure: the CLI runs the probes and
//! passes their output in.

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
}
