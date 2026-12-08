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

/// The system's CPU sets; empty on any failure and on non-Windows targets.
#[cfg(windows)]
pub(crate) fn read_cpu_sets() -> Vec<CpuSet> {
    win::read_cpu_sets()
}

#[cfg(not(windows))]
pub(crate) fn read_cpu_sets() -> Vec<CpuSet> {
    Vec::new()
}

/// Restrict the calling thread to `mask`. No-op on non-Windows targets.
#[cfg(windows)]
pub(crate) fn set_current_thread_affinity(mask: u64) {
    win::set_current_thread_affinity(mask);
}

#[cfg(not(windows))]
pub(crate) fn set_current_thread_affinity(_mask: u64) {}

/// Minimal FFI for `GetSystemCpuSetInformation` and `SetThreadAffinityMask`,
/// declared directly (kernel32 exports both) to stay dependency-free.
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
        /// `HANDLE GetCurrentThread(void)` — the current-thread pseudo handle.
        fn GetCurrentThread() -> isize;
        /// `DWORD_PTR SetThreadAffinityMask(HANDLE, DWORD_PTR)` — previous mask, 0 on failure.
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }

    /// `SYSTEM_CPU_SET_INFORMATION.Type` value for a CPU-set entry.
    const CPU_SET_INFORMATION: u32 = 0;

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
        parse(&buf[..(got as usize).min(buf.len())])
    }

    /// Walk the variable-size entries by their `Size` field. Layout:
    /// `Size: u32 @0, Type: u32 @4`, then for `Type == 0` the CpuSet struct:
    /// `Id: u32 @8, Group: u16 @12, LogicalProcessorIndex: u8 @14,
    /// CoreIndex: u8 @15, LastLevelCacheIndex: u8 @16, NumaNodeIndex: u8 @17,
    /// EfficiencyClass: u8 @18`.
    fn parse(buf: &[u8]) -> Vec<CpuSet> {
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

    pub(super) fn set_current_thread_affinity(mask: u64) {
        // SAFETY: the pseudo handle is always valid for the calling thread.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), mask as usize);
        }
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
}
