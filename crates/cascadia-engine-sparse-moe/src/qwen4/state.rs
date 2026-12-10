//! Hybrid stage state snapshot, LRU prefix cache, and binary serialization for
//! Qwen4-35B-A3B (`GDN recurrent + conv state` + `QSA KV + indexer pool` +
//! `Layer-1 PLE conv ring + last-2 tokens`).
//!
//! Enables:
//! - Lockstep distributed multi-PC prefix caching via `PipelineEngine`
//!   (`StagedRunner::restore_prefix` / `cache_prefix`)
//! - Lossless snapshot serialization (`to_bytes` / `from_bytes`) for KV
//!   failover / prefix migration across nodes.

use super::gdn::GdnState;
use super::ple::PleState;
use super::qsa::QsaState;

const SNAP_MAGIC: &[u8; 8] = b"CSQ4ST01";

#[derive(Clone, Debug)]
pub enum LayerStateSnapshot {
    Gdn(GdnState),
    Qsa(QsaState),
}

#[derive(Clone, Debug)]
pub struct StageStateSnapshot {
    pub pos: usize,
    pub ple: Option<PleState>,
    pub layers: Vec<LayerStateSnapshot>,
}

impl StageStateSnapshot {
    pub fn bytes_used(&self) -> usize {
        let ple_b = self
            .ple
            .as_ref()
            .map_or(0, |p| p.conv_ring.len() * std::mem::size_of::<f32>());
        let layer_b: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerStateSnapshot::Gdn(g) => g.bytes_used(),
                LayerStateSnapshot::Qsa(q) => q.bytes_used(),
            })
            .sum();
        ple_b + layer_b
    }

    /// Serialize this stage's full hybrid state (PLE + GDN + QSA KV + indexer
    /// pool) into a self-checking binary blob with FNV-1a integrity trailer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes_used() + 256);
        out.extend_from_slice(SNAP_MAGIC);
        out.extend_from_slice(&(self.pos as u64).to_le_bytes());
        out.push(u8::from(self.ple.is_some()));
        if let Some(p) = &self.ple {
            out.extend_from_slice(&p.prev1.to_le_bytes());
            out.extend_from_slice(&p.prev2.to_le_bytes());
            out.extend_from_slice(&(p.delay as u32).to_le_bytes());
            out.extend_from_slice(&(p.width as u32).to_le_bytes());
            out.extend_from_slice(&(p.ring_pos as u32).to_le_bytes());
            out.extend_from_slice(&(p.conv_ring.len() as u64).to_le_bytes());
            for &v in &p.conv_ring {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for layer in &self.layers {
            match layer {
                LayerStateSnapshot::Gdn(g) => {
                    out.push(0);
                    out.extend_from_slice(&(g.conv_slots as u32).to_le_bytes());
                    out.extend_from_slice(&(g.qkv_dim as u32).to_le_bytes());
                    out.extend_from_slice(&(g.hv as u32).to_le_bytes());
                    out.extend_from_slice(&(g.dk as u32).to_le_bytes());
                    out.extend_from_slice(&(g.dv as u32).to_le_bytes());
                    for &v in &g.conv_buf {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &g.s_state {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                LayerStateSnapshot::Qsa(q) => {
                    out.push(1);
                    out.extend_from_slice(&(q.len as u64).to_le_bytes());
                    out.extend_from_slice(&(q.hkv as u32).to_le_bytes());
                    out.extend_from_slice(&(q.head_dim as u32).to_le_bytes());
                    out.extend_from_slice(&(q.idx_d as u32).to_le_bytes());
                    out.extend_from_slice(&(q.idx_compress as u32).to_le_bytes());
                    out.extend_from_slice(&(q.idx_group_fill as u32).to_le_bytes());
                    out.extend_from_slice(&(q.k_cache.len() as u64).to_le_bytes());
                    for &b in &q.k_cache {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    out.extend_from_slice(&(q.v_cache.len() as u64).to_le_bytes());
                    for &b in &q.v_cache {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    out.extend_from_slice(&(q.idx_k_pool.len() as u64).to_le_bytes());
                    for &b in &q.idx_k_pool {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    for &v in &q.idx_group_buf {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let csum = fnv1a_64(&out);
        out.extend_from_slice(&csum.to_le_bytes());
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("snapshot too short".into());
        }
        let payload = &data[..data.len() - 8];
        let expected = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());
        let actual = fnv1a_64(payload);
        if expected != actual {
            return Err(format!(
                "snapshot checksum mismatch (expected {expected:#x}, got {actual:#x})"
            ));
        }
        let mut cur = Cursor(payload);
        if cur.take(8)? != SNAP_MAGIC {
            return Err("bad Qwen4 snapshot magic".into());
        }
        let pos = usize::try_from(cur.u64()?).map_err(|_| "snapshot pos overflow")?;
        let has_ple = cur.u8()? != 0;
        let ple = if has_ple {
            let prev1 = cur.i64()?;
            let prev2 = cur.i64()?;
            let delay = cur.u32()? as usize;
            let width = cur.u32()? as usize;
            let ring_pos = cur.u32()? as usize;
            let ring_len = usize::try_from(cur.u64()?).map_err(|_| "PLE ring_len overflow")?;
            let expected_ring = delay.checked_mul(width).ok_or("PLE delay*width overflow")?;
            if ring_len != expected_ring {
                return Err("corrupt PLE conv_ring length".into());
            }
            if (delay == 0 && ring_pos != 0) || (delay > 0 && ring_pos >= delay) {
                return Err("corrupt PLE ring_pos".into());
            }
            let conv_ring = cur.f32_vec(ring_len)?;
            Some(PleState {
                prev1,
                prev2,
                delay,
                width,
                conv_ring,
                ring_pos,
            })
        } else {
            None
        };
        let n_layers = cur.u32()? as usize;
        // Minimum serialized size per layer is 1 (tag) + 5*4 = 21 bytes; reject forged counts
        // before pre-allocating so a small malformed blob cannot OOM.
        let max_possible_layers = cur.0.len() / 21;
        if n_layers > max_possible_layers {
            return Err(format!(
                "snapshot claims {n_layers} layers but only {} bytes remain",
                cur.0.len()
            ));
        }
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match cur.u8()? {
                0 => {
                    let conv_slots = cur.u32()? as usize;
                    let qkv_dim = cur.u32()? as usize;
                    let hv = cur.u32()? as usize;
                    let dk = cur.u32()? as usize;
                    let dv = cur.u32()? as usize;
                    let conv_len = conv_slots
                        .checked_mul(qkv_dim)
                        .ok_or("GDN conv_buf size overflow")?;
                    let s_len = hv
                        .checked_mul(dk)
                        .and_then(|v| v.checked_mul(dv))
                        .ok_or("GDN s_state size overflow")?;
                    let conv_buf = cur.f32_vec(conv_len)?;
                    let s_state = cur.f32_vec(s_len)?;
                    layers.push(LayerStateSnapshot::Gdn(GdnState {
                        conv_buf,
                        s_state,
                        conv_slots,
                        qkv_dim,
                        hv,
                        dk,
                        dv,
                    }));
                }
                1 => {
                    let len = usize::try_from(cur.u64()?).map_err(|_| "QSA len overflow")?;
                    let hkv = cur.u32()? as usize;
                    let head_dim = cur.u32()? as usize;
                    let idx_d = cur.u32()? as usize;
                    let idx_compress = cur.u32()? as usize;
                    let idx_group_fill = cur.u32()? as usize;
                    if idx_compress == 0 {
                        return Err("corrupt QSA idx_compress == 0".into());
                    }
                    if idx_group_fill >= idx_compress {
                        return Err(format!(
                            "corrupt QSA idx_group_fill {idx_group_fill} >= idx_compress {idx_compress}"
                        ));
                    }
                    if len != pos {
                        return Err(format!("QSA state len {len} != snapshot pos {pos}"));
                    }
                    if idx_group_fill != len % idx_compress {
                        return Err(format!(
                            "QSA idx_group_fill {idx_group_fill} != len % idx_compress ({})",
                            len % idx_compress
                        ));
                    }
                    let expected_kv = len
                        .checked_mul(hkv)
                        .and_then(|v| v.checked_mul(head_dim))
                        .ok_or("QSA KV length overflow")?;
                    let expected_pool = (len / idx_compress)
                        .checked_mul(idx_d)
                        .ok_or("QSA indexer pool length overflow")?;
                    let group_buf_len = idx_compress
                        .checked_mul(idx_d)
                        .ok_or("QSA idx_group_buf length overflow")?;
                    let k_len = usize::try_from(cur.u64()?).map_err(|_| "QSA k_len overflow")?;
                    if k_len != expected_kv {
                        return Err(format!("corrupt QSA k_len {k_len} != {expected_kv}"));
                    }
                    let k_cache = cur.u16_vec(k_len)?;
                    let v_len = usize::try_from(cur.u64()?).map_err(|_| "QSA v_len overflow")?;
                    if v_len != expected_kv {
                        return Err(format!("corrupt QSA v_len {v_len} != {expected_kv}"));
                    }
                    let v_cache = cur.u16_vec(v_len)?;
                    let p_len = usize::try_from(cur.u64()?).map_err(|_| "QSA p_len overflow")?;
                    if p_len != expected_pool {
                        return Err(format!("corrupt QSA p_len {p_len} != {expected_pool}"));
                    }
                    let idx_k_pool = cur.u16_vec(p_len)?;
                    let idx_group_buf = cur.f32_vec(group_buf_len)?;
                    layers.push(LayerStateSnapshot::Qsa(QsaState {
                        len,
                        hkv,
                        head_dim,
                        idx_d,
                        idx_compress,
                        k_cache,
                        v_cache,
                        idx_k_pool,
                        idx_group_buf,
                        idx_group_fill,
                    }));
                }
                other => return Err(format!("unknown layer state tag {other}")),
            }
        }
        if !cur.0.is_empty() {
            return Err("trailing bytes in Qwen4 snapshot".into());
        }
        Ok(Self { pos, ple, layers })
    }
}

/// Per-rank LRU cache of hybrid stage states keyed by `u64` prefix hash.
pub struct SliceHybridCache {
    entries: Vec<(u64, StageStateSnapshot)>,
    cap: usize,
}

impl SliceHybridCache {
    pub fn new(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            cap,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cap > 0
    }

    /// The snapshot cached under `key`, without changing the LRU order.
    pub fn get(&self, key: u64) -> Option<&StageStateSnapshot> {
        self.entries.iter().find(|(k, _)| *k == key).map(|(_, s)| s)
    }

    pub fn take(&mut self, key: u64) -> Option<StageStateSnapshot> {
        self.entries
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| self.entries.remove(i).1)
    }

    pub fn insert(&mut self, key: u64, snap: StageStateSnapshot) {
        if self.cap == 0 {
            return;
        }
        if let Some(i) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(i);
        }
        self.entries.push((key, snap));
        while self.entries.len() > self.cap {
            self.entries.remove(0);
        }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err(format!(
                "unexpected EOF (needed {n}, have {})",
                self.0.len()
            ));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u16_vec(&mut self, n: usize) -> Result<Vec<u16>, String> {
        let raw = self.take(n.checked_mul(2).ok_or("u16_vec overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for &c in raw.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(c));
        }
        Ok(out)
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n.checked_mul(4).ok_or("f32_vec overflow")?)?;
        let mut out = Vec::with_capacity(n);
        for &c in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `get` (what `restore_prefix` reads through) must not move the entry to
    /// MRU: rank 0's token index never refreshes on a hit, so a refresh here
    /// would make the ranks evict a different key than the index does.
    #[test]
    fn slice_hybrid_cache_get_keeps_lru_order() {
        let snap = |pos| StageStateSnapshot {
            pos,
            ple: None,
            layers: Vec::new(),
        };
        let mut c = SliceHybridCache::new(2);
        c.insert(10, snap(3)); // oldest
        c.insert(11, snap(4));
        assert_eq!(c.get(10).map(|s| s.pos), Some(3));
        c.insert(12, snap(5));
        assert!(c.get(10).is_none(), "a read must not save the oldest entry");
        assert_eq!(c.get(11).map(|s| s.pos), Some(4));
        assert_eq!(c.get(12).map(|s| s.pos), Some(5));
    }

    #[test]
    fn hybrid_snapshot_roundtrips_and_detects_corruption() {
        let snap = StageStateSnapshot {
            pos: 2,
            ple: Some(PleState {
                prev1: 42,
                prev2: 248044,
                delay: 3,
                width: 4,
                conv_ring: vec![
                    1.0, -2.0, 3.0, 4.0, 0.5, 0.25, -0.5, 0.0, 9.0, 8.0, 7.0, 6.0,
                ],
                ring_pos: 2,
            }),
            layers: vec![
                LayerStateSnapshot::Gdn(GdnState {
                    conv_buf: vec![0.1, 0.2, 0.3, 0.4],
                    s_state: vec![1.5, -0.5, 2.0, 3.0],
                    conv_slots: 2,
                    qkv_dim: 2,
                    hv: 1,
                    dk: 2,
                    dv: 2,
                }),
                LayerStateSnapshot::Qsa(QsaState {
                    len: 2,
                    hkv: 1,
                    head_dim: 2,
                    idx_d: 2,
                    idx_compress: 2,
                    k_cache: vec![0x3f80, 0x4000, 0xbf80, 0x0000],
                    v_cache: vec![0x3f80, 0x3f00, 0x4040, 0x4080],
                    idx_k_pool: vec![0x3f80, 0xbf80],
                    idx_group_buf: vec![0.0, 0.0, 0.0, 0.0],
                    idx_group_fill: 0,
                }),
            ],
        };
        let mut bytes = snap.to_bytes();
        let dec = StageStateSnapshot::from_bytes(&bytes).expect("roundtrip ok");
        assert_eq!(dec.pos, 2);
        assert_eq!(dec.ple.as_ref().unwrap().prev1, 42);
        assert_eq!(dec.layers.len(), 2);

        // Flip one payload bit -> checksum fails closed
        bytes[12] ^= 0x01;
        assert!(StageStateSnapshot::from_bytes(&bytes).is_err());

        // Forged huge n_layers with valid checksum must fail cleanly without OOM.
        let mut forged = Vec::new();
        forged.extend_from_slice(SNAP_MAGIC);
        forged.extend_from_slice(&0u64.to_le_bytes()); // pos
        forged.push(0); // has_ple = false
        forged.extend_from_slice(&u32::MAX.to_le_bytes()); // n_layers
        let csum = fnv1a_64(&forged);
        forged.extend_from_slice(&csum.to_le_bytes());
        assert!(StageStateSnapshot::from_bytes(&forged).is_err());

        // Invalid QSA idx_group_fill >= idx_compress must be rejected.
        let mut bad_qsa = snap.clone();
        if let LayerStateSnapshot::Qsa(ref mut q) = bad_qsa.layers[1] {
            q.idx_group_fill = q.idx_compress;
        }
        assert!(StageStateSnapshot::from_bytes(&bad_qsa.to_bytes()).is_err());

        // Mismatched QSA len != pos must be rejected.
        let mut bad_pos = snap;
        bad_pos.pos = 7;
        assert!(StageStateSnapshot::from_bytes(&bad_pos.to_bytes()).is_err());
    }
}
