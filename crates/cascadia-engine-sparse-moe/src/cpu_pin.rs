//! Pick the fast cores of a hybrid CPU and pin rayon's workers to them.
//!
//! On a Core Ultra 7 258V (Lunar Lake) the 4 low-power E-cores sit on their
//! own island with a separate last-level cache; letting rayon workers run there
//! makes every parallel region wait on the slowest core (8 threads: 8.8 tok/s;
//! 4 threads pinned to the P-cores: 13.0 tok/s on Qwen4 decode). Selection is a
//! pure function over the CPU-set list so it is unit-tested on every OS; only
//! the reader and the affinity call are Windows-specific.

/// One logical processor as Windows reports it (`SYSTEM_CPU_SET_INFORMATION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuSet {
    pub id: u32,
    pub group: u16,
    /// Logical processor index within `group`.
    pub lp: u8,
    pub core: u8,
    /// Last-level cache index.
    pub llc: u8,
    /// Efficiency class: higher is faster.
    pub class: u8,
}

/// The logical processors to pin to, and the number of distinct cores among them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FastSet {
    pub lps: Vec<u8>,
    pub cores: usize,
}

impl FastSet {
    /// Affinity bitmask of [`FastSet::lps`] (every lp is `< 64`).
    pub fn mask(&self) -> u64 {
        self.lps.iter().fold(0u64, |m, &lp| m | (1u64 << lp))
    }
}

/// The CPUs sharing a last-level cache with the highest efficiency class, or
/// `None` (do not pin) when that is every CPU, the list is empty, or any CPU
/// lies outside processor group 0 / the first 64 logical processors (a single
/// `u64` affinity mask cannot describe it).
pub(crate) fn select_fast(cpus: &[CpuSet]) -> Option<FastSet> {
    if cpus.is_empty() || cpus.iter().any(|c| c.group != 0 || c.lp >= 64) {
        return None;
    }
    let maxc = cpus.iter().map(|c| c.class).max()?;
    let mut fast_llcs: Vec<u8> = cpus
        .iter()
        .filter(|c| c.class == maxc)
        .map(|c| c.llc)
        .collect();
    fast_llcs.sort_unstable();
    fast_llcs.dedup();
    let fast: Vec<&CpuSet> = cpus.iter().filter(|c| fast_llcs.contains(&c.llc)).collect();
    if fast.len() == cpus.len() {
        return None;
    }
    let mut lps: Vec<u8> = fast.iter().map(|c| c.lp).collect();
    lps.sort_unstable();
    lps.dedup();
    let mut cores: Vec<u8> = fast.iter().map(|c| c.core).collect();
    cores.sort_unstable();
    cores.dedup();
    Some(FastSet {
        lps,
        cores: cores.len(),
    })
}

/// Why [`decide_pin`] does not pin the rayon pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PinSkip {
    /// `CASCADIA_RAYON_PIN` turns pinning off.
    OffByEnv,
    /// The CPU is not an Intel x86_64 CPU.
    NotIntel,
    /// [`select_fast`] found no fast-core set.
    NoFastSet,
    /// The process affinity does not include every fast core.
    AffinityExcludes { mask: u64, process: u64 },
    /// The process affinity could not be read.
    AffinityUnreadable,
}

/// The fast-core set to pin the rayon pool to, or why not to pin.
/// `init_thread_pool` and the benches both use this decision. The
/// closures read the CPU sets and the process affinity only when the
/// decision needs them.
pub(crate) fn decide_pin(
    pin_allowed: bool,
    is_intel: bool,
    cpus: impl FnOnce() -> Vec<CpuSet>,
    process_mask: impl FnOnce() -> Option<u64>,
) -> Result<FastSet, PinSkip> {
    if !pin_allowed {
        return Err(PinSkip::OffByEnv);
    }
    if !is_intel {
        return Err(PinSkip::NotIntel);
    }
    let fast = select_fast(&cpus()).ok_or(PinSkip::NoFastSet)?;
    let mask = fast.mask();
    match process_mask() {
        Some(process) if mask & !process == 0 => Ok(fast),
        Some(process) => Err(PinSkip::AffinityExcludes { mask, process }),
        None => Err(PinSkip::AffinityUnreadable),
    }
}

/// Whether the CPU is an Intel one (`cpuid` leaf 0 vendor `GenuineIntel`).
/// Pinning is gated on this: the "keep the CPUs sharing the fastest cores'
/// last-level cache" rule was measured only on Intel's LP E-core island, and on
/// other hybrid layouts (AMD Strix Point's Zen5 / Zen5c on two L3s) it would cut
/// the pool to a fraction of the cores. `false` on every other architecture.
#[cfg(target_arch = "x86_64")]
pub(crate) fn is_intel() -> bool {
    // SAFETY: `cpuid` leaf 0 exists on every x86_64 CPU. (`__cpuid` is a safe
    // fn on newer toolchains, hence the `allow`.)
    #[allow(unused_unsafe)]
    let r = unsafe { std::arch::x86_64::__cpuid(0) };
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&r.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&r.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&r.ecx.to_le_bytes());
    &vendor == b"GenuineIntel"
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn is_intel() -> bool {
    false
}

/// The system's CPU sets; empty on any failure and on non-Windows targets.
#[cfg(windows)]
pub(crate) fn read_cpu_sets() -> Vec<CpuSet> {
    win::read_cpu_sets()
}

#[cfg(not(windows))]
pub(crate) fn read_cpu_sets() -> Vec<CpuSet> {
    Vec::new()
}

/// The process affinity mask, or `None` when it cannot be read (the call
/// failed) and on non-Windows targets (where nothing is ever pinned).
#[cfg(windows)]
pub(crate) fn process_affinity_mask() -> Option<u64> {
    win::process_affinity_mask()
}

#[cfg(not(windows))]
pub(crate) fn process_affinity_mask() -> Option<u64> {
    None
}

/// Restrict the calling thread to `mask`; `false` if the OS refused (e.g. the
/// mask is not a subset of the process affinity). Always `true` (a no-op) on
/// non-Windows targets.
#[cfg(windows)]
pub(crate) fn set_current_thread_affinity(mask: u64) -> bool {
    win::set_current_thread_affinity(mask)
}

#[cfg(not(windows))]
pub(crate) fn set_current_thread_affinity(_mask: u64) -> bool {
    true
}

/// `SYSTEM_CPU_SET_INFORMATION.Type` value for a CPU-set entry.
#[cfg_attr(not(windows), allow(dead_code))]
const CPU_SET_INFORMATION: u32 = 0;

/// Parse a `GetSystemCpuSetInformation` buffer, walking the variable-size
/// entries by their `Size` field. Layout: `Size: u32 @0, Type: u32 @4`, then
/// for `Type == 0` the CpuSet struct: `Id: u32 @8, Group: u16 @12,
/// LogicalProcessorIndex: u8 @14, CoreIndex: u8 @15, LastLevelCacheIndex: u8
/// @16, NumaNodeIndex: u8 @17, EfficiencyClass: u8 @18`. Entries of another
/// `Type` are skipped. A malformed buffer (an entry with `Size < 8`, one that
/// runs past the end, or a CPU-set entry too short for its fields) yields an
/// empty list, i.e. no pinning.
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_cpu_sets(buf: &[u8]) -> Vec<CpuSet> {
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let size = u32_at(off) as usize;
        if size < 8 || off + size > buf.len() {
            return Vec::new();
        }
        if u32_at(off + 4) == CPU_SET_INFORMATION {
            if size < 19 {
                return Vec::new();
            }
            let e = off;
            out.push(CpuSet {
                id: u32_at(e + 8),
                group: u16::from_le_bytes([buf[e + 12], buf[e + 13]]),
                lp: buf[e + 14],
                core: buf[e + 15],
                llc: buf[e + 16],
                class: buf[e + 18],
            });
        }
        off += size;
    }
    out
}

/// Minimal FFI for `GetSystemCpuSetInformation`, `GetProcessAffinityMask` and
/// `SetThreadAffinityMask`, declared directly (kernel32 exports all of them)
/// to stay dependency-free.
#[cfg(windows)]
mod win {
    use super::CpuSet;

    #[link(name = "kernel32")]
    extern "system" {
        /// `BOOL GetSystemCpuSetInformation(PSYSTEM_CPU_SET_INFORMATION Information,
        /// ULONG BufferLength, PULONG ReturnedLength, HANDLE Process, ULONG Flags)`.
        fn GetSystemCpuSetInformation(
            information: *mut u8,
            buffer_length: u32,
            returned_length: *mut u32,
            process: isize,
            flags: u32,
        ) -> i32;
        /// `HANDLE GetCurrentProcess(void)` — the current-process pseudo handle.
        fn GetCurrentProcess() -> isize;
        /// `BOOL GetProcessAffinityMask(HANDLE, PDWORD_PTR lpProcessAffinityMask,
        /// PDWORD_PTR lpSystemAffinityMask)`.
        fn GetProcessAffinityMask(
            process: isize,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
        /// `HANDLE GetCurrentThread(void)` — the current-thread pseudo handle.
        fn GetCurrentThread() -> isize;
        /// `DWORD_PTR SetThreadAffinityMask(HANDLE, DWORD_PTR)` — previous mask, 0 on failure.
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }

    pub(super) fn read_cpu_sets() -> Vec<CpuSet> {
        let mut len: u32 = 0;
        // SAFETY: a null buffer of length 0 only asks for the required size.
        unsafe {
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, 0, 0);
        }
        if len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; len as usize];
        let mut got: u32 = 0;
        // SAFETY: `buf` is `len` writable bytes; `got` receives the bytes written.
        let ok = unsafe { GetSystemCpuSetInformation(buf.as_mut_ptr(), len, &mut got, 0, 0) };
        if ok == 0 {
            return Vec::new();
        }
        super::parse_cpu_sets(&buf[..(got as usize).min(buf.len())])
    }

    pub(super) fn process_affinity_mask() -> Option<u64> {
        let mut process_mask: usize = 0;
        let mut system_mask: usize = 0;
        // SAFETY: the pseudo handle is always valid; both out-pointers are live locals.
        let ok = unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask)
        };
        (ok != 0).then_some(process_mask as u64)
    }

    pub(super) fn set_current_thread_affinity(mask: u64) -> bool {
        // SAFETY: the pseudo handle is always valid for the calling thread.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask as usize) != 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(lp: u8, core: u8, llc: u8, class: u8) -> CpuSet {
        CpuSet {
            id: 256 + u32::from(lp),
            group: 0,
            lp,
            core,
            llc,
            class,
        }
    }

    #[test]
    fn lunar_lake_258v_picks_the_p_cores() {
        let cpus: Vec<CpuSet> = (0..8)
            .map(|i| {
                if i < 4 {
                    cpu(i, i, 0, 1)
                } else {
                    cpu(i, i, 4, 0)
                }
            })
            .collect();
        let f = select_fast(&cpus).expect("pin");
        assert_eq!(f.lps, vec![0, 1, 2, 3]);
        assert_eq!(f.cores, 4);
        assert_eq!(f.mask(), 0xF);
    }

    #[test]
    fn non_hybrid_does_not_pin() {
        let cpus: Vec<CpuSet> = (0..8).map(|i| cpu(i, i, 0, 0)).collect();
        assert_eq!(select_fast(&cpus), None);
    }

    #[test]
    fn empty_does_not_pin() {
        assert_eq!(select_fast(&[]), None);
    }

    #[test]
    fn arrow_lake_keeps_the_main_e_cores_and_drops_the_lp_island() {
        let mut cpus = Vec::new();
        for i in 0..6 {
            cpus.push(cpu(i, i, 0, 1));
        }
        for i in 6..14 {
            cpus.push(cpu(i, i, 0, 0));
        }
        for i in 14..16 {
            cpus.push(cpu(i, i, 2, 0));
        }
        let f = select_fast(&cpus).expect("pin");
        assert_eq!(f.lps, (0..14).collect::<Vec<u8>>());
        assert_eq!(f.cores, 14);
        assert_eq!(f.mask(), 0x3FFF);
    }

    #[test]
    fn smt_counts_distinct_cores() {
        // 2 P-cores with 2 threads each, plus 2 LP E-cores on their own cache.
        let cpus = vec![
            cpu(0, 0, 0, 1),
            cpu(1, 0, 0, 1),
            cpu(2, 1, 0, 1),
            cpu(3, 1, 0, 1),
            cpu(4, 2, 1, 0),
            cpu(5, 3, 1, 0),
        ];
        let f = select_fast(&cpus).expect("pin");
        assert_eq!(f.lps, vec![0, 1, 2, 3]);
        assert_eq!(f.cores, 2);
    }

    #[test]
    fn a_cpu_outside_group_0_does_not_pin() {
        let mut cpus: Vec<CpuSet> = (0..8)
            .map(|i| {
                if i < 4 {
                    cpu(i, i, 0, 1)
                } else {
                    cpu(i, i, 4, 0)
                }
            })
            .collect();
        cpus.push(CpuSet {
            group: 1,
            ..cpu(0, 8, 0, 1)
        });
        assert_eq!(select_fast(&cpus), None);
    }

    #[test]
    fn an_lp_at_or_above_64_does_not_pin() {
        let mut cpus: Vec<CpuSet> = (0..4).map(|i| cpu(i, i, 0, 1)).collect();
        cpus.push(cpu(64, 64, 1, 0));
        assert_eq!(select_fast(&cpus), None);
    }

    #[test]
    fn one_class_over_two_caches_does_not_pin() {
        // AMD 2-CCD desktop: every core the same class, split over two L3s.
        let cpus: Vec<CpuSet> = (0..16).map(|i| cpu(i, i, i / 8, 0)).collect();
        assert_eq!(select_fast(&cpus), None);
    }

    #[test]
    fn strix_point_shape_would_pin_to_the_4_zen5_cores() {
        // AMD Strix Point: 4 Zen5 on one L3, 8 Zen5c on another. `select_fast`
        // alone keeps only the 4 Zen5 cores; the `is_intel` gate in
        // `decide_pin` is what keeps this layout on the full physical-core pool.
        let cpus: Vec<CpuSet> = (0..12)
            .map(|i| {
                if i < 4 {
                    cpu(i, i, 0, 1)
                } else {
                    cpu(i, i, 1, 0)
                }
            })
            .collect();
        let f = select_fast(&cpus).expect("select_fast alone would pin");
        assert_eq!(f.lps, vec![0, 1, 2, 3]);
        assert_eq!(f.cores, 4);
    }

    /// 4 P-cores on one cache and 4 LP E-cores on another (Core Ultra 7 258V).
    fn lunar_lake_258v() -> Vec<CpuSet> {
        (0..8)
            .map(|i| {
                if i < 4 {
                    cpu(i, i, 0, 1)
                } else {
                    cpu(i, i, 4, 0)
                }
            })
            .collect()
    }

    #[test]
    fn decide_pins_the_258v_p_cores() {
        let f = decide_pin(true, true, lunar_lake_258v, || Some(0xFF)).expect("pin");
        assert_eq!(f.cores, 4);
        assert_eq!(f.mask(), 0xF);
    }

    #[test]
    fn decide_pins_when_the_affinity_equals_the_fast_cores() {
        let f = decide_pin(true, true, lunar_lake_258v, || Some(0xF)).expect("pin");
        assert_eq!(f.mask(), 0xF);
    }

    #[test]
    fn decide_env_opt_out_does_not_pin_or_read_the_cpus() {
        let r = decide_pin(
            false,
            true,
            || panic!("cpu sets read"),
            || panic!("affinity read"),
        );
        assert_eq!(r, Err(PinSkip::OffByEnv));
    }

    #[test]
    fn decide_non_intel_strix_point_does_not_pin() {
        let strix = || {
            (0..12)
                .map(|i| {
                    if i < 4 {
                        cpu(i, i, 0, 1)
                    } else {
                        cpu(i, i, 1, 0)
                    }
                })
                .collect()
        };
        assert_eq!(
            decide_pin(true, false, strix, || Some(0xFFF)),
            Err(PinSkip::NotIntel)
        );
    }

    #[test]
    fn decide_non_hybrid_does_not_pin() {
        let flat = || (0..8).map(|i| cpu(i, i, 0, 0)).collect();
        assert_eq!(
            decide_pin(true, true, flat, || Some(0xFF)),
            Err(PinSkip::NoFastSet)
        );
    }

    #[test]
    fn decide_affinity_that_excludes_a_fast_core_does_not_pin() {
        // The process may run on lps 1..=7: lp 0, a fast core, is missing.
        assert_eq!(
            decide_pin(true, true, lunar_lake_258v, || Some(0xFE)),
            Err(PinSkip::AffinityExcludes {
                mask: 0xF,
                process: 0xFE
            })
        );
    }

    #[test]
    fn decide_affinity_inside_the_fast_cores_does_not_pin() {
        // The process may run only on lps 0..=1, a strict subset of the fast cores.
        assert_eq!(
            decide_pin(true, true, lunar_lake_258v, || Some(0x3)),
            Err(PinSkip::AffinityExcludes {
                mask: 0xF,
                process: 0x3
            })
        );
    }

    #[test]
    fn decide_unreadable_affinity_does_not_pin() {
        assert_eq!(
            decide_pin(true, true, lunar_lake_258v, || None),
            Err(PinSkip::AffinityUnreadable)
        );
    }

    /// One `SYSTEM_CPU_SET_INFORMATION` entry of `size` bytes (at least 19).
    fn entry(size: u32, ty: u32, c: CpuSet) -> Vec<u8> {
        let mut b = vec![0u8; size as usize];
        b[0..4].copy_from_slice(&size.to_le_bytes());
        b[4..8].copy_from_slice(&ty.to_le_bytes());
        b[8..12].copy_from_slice(&c.id.to_le_bytes());
        b[12..14].copy_from_slice(&c.group.to_le_bytes());
        b[14] = c.lp;
        b[15] = c.core;
        b[16] = c.llc;
        b[17] = 0; // NumaNodeIndex
        b[18] = c.class;
        b
    }

    #[test]
    fn parse_two_entries() {
        let a = CpuSet {
            id: 256,
            group: 0,
            lp: 0,
            core: 0,
            llc: 0,
            class: 1,
        };
        let b = CpuSet {
            id: 0x0102_0304,
            group: 0x0201,
            lp: 7,
            core: 6,
            llc: 4,
            class: 0,
        };
        let mut buf = entry(32, 0, a);
        buf.extend(entry(32, 0, b));
        assert_eq!(parse_cpu_sets(&buf), vec![a, b]);
    }

    #[test]
    fn parse_skips_other_types_by_their_size() {
        let a = cpu(0, 0, 0, 1);
        let b = cpu(1, 1, 0, 1);
        let mut buf = entry(32, 0, a);
        // A non-CpuSet entry of a different size (its payload is garbage).
        let mut other = entry(40, 1, cpu(9, 9, 9, 9));
        other[20..40].fill(0xAA);
        buf.extend(other);
        buf.extend(entry(32, 0, b));
        assert_eq!(parse_cpu_sets(&buf), vec![a, b]);
    }

    #[test]
    fn parse_truncated_tail_entry_is_empty() {
        let mut buf = entry(32, 0, cpu(0, 0, 0, 1));
        let tail = entry(32, 0, cpu(1, 1, 0, 1));
        buf.extend_from_slice(&tail[..20]);
        assert_eq!(parse_cpu_sets(&buf), Vec::new());
    }

    #[test]
    fn parse_size_below_8_is_empty() {
        let mut buf = entry(32, 0, cpu(0, 0, 0, 1));
        buf[0..4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(parse_cpu_sets(&buf), Vec::new());
    }
}
