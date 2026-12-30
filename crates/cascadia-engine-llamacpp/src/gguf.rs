//! Reads single metadata values, such as `tokenizer.chat_template`, from a
//! GGUF file's header, without loading the model.
//!
//! The layout follows ggml's `docs/gguf.md` (ggml master, checked
//! 2026-12-02): all little-endian, the magic `GGUF`, a `u32` version, a
//! `u64` tensor count, a `u64` key-value count, then each pair as a string
//! key (`u64` length, bytes), a `u32` value type and the value. Versions 2
//! and 3 share this layout; version 1 used 32-bit counts and is not read.
//! A split GGUF carries its metadata in the first shard: the reader reads
//! only the file it is given.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// The metadata key llama.cpp renders chat prompts from.
pub const CHAT_TEMPLATE_KEY: &str = "tokenizer.chat_template";

/// Longest string value read or skipped (chat templates are a few KiB).
const MAX_STRING: u64 = 16 << 20;
/// Longest key (the spec caps keys at 65535 bytes).
const MAX_KEY: u64 = 64 << 10;

/// The chat template stored in the GGUF at `path`, or `None` when the file
/// has none or cannot be read as GGUF v2/v3.
pub fn read_chat_template(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    find_string(&mut BufReader::new(file), CHAT_TEMPLATE_KEY)
}

/// Why llama-server would answer this GGUF's embeddings requests with wrong
/// vectors, or none at all; `None` when nothing in the file says so.
/// `pooling_set`: the child is told how to pool.
pub fn embedding_fault(path: &Path, pooling_set: bool) -> Option<&'static str> {
    let open = || std::fs::File::open(path).ok().map(BufReader::new);
    let arch = find_string(&mut open()?, "general.architecture")?;
    let int = |key: &str| find_u32(&mut open()?, &format!("{arch}.{key}"));
    match int("pooling_type") {
        Some(POOLING_RANK) => {
            return Some("the model is a reranker, which gives scores and no embeddings")
        }
        None | Some(POOLING_NONE) if !pooling_set => {
            return Some(
                "the GGUF does not say how the model pools its token vectors. Set the pooling \
                 its model card names (--embedding-pooling cls, mean or last)",
            )
        }
        _ => {}
    }
    // The converter leaves them out unless told otherwise.
    if arch == "gemma-embedding" && int("dense_2_feat_out").is_none() {
        return Some(
            "the GGUF lacks the model's dense layers; convert it again with \
             --sentence-transformers-dense-modules",
        );
    }
    None
}

/// llama.cpp's `LLAMA_POOLING_TYPE_NONE` and `LLAMA_POOLING_TYPE_RANK`.
const POOLING_NONE: u32 = 0;
const POOLING_RANK: u32 = 4;

/// Deepest array nesting skipped (real files nest none).
const MAX_DEPTH: u32 = 4;

const T_UINT32: u32 = 4;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;

/// The string value of `key`; `None` when it is missing or oversized.
fn find_string<R: BufRead>(r: &mut R, key: &str) -> Option<String> {
    if find(r, key)? != T_STRING {
        return None;
    }
    let len = read_u64(r)?;
    if len > MAX_STRING {
        return None;
    }
    let mut value = vec![0u8; len as usize];
    r.read_exact(&mut value).ok()?;
    String::from_utf8(value).ok()
}

fn find_u32<R: BufRead>(r: &mut R, key: &str) -> Option<u32> {
    (find(r, key)? == T_UINT32).then(|| read_u32(r))?
}

/// Leaves `r` at the value of `key` and returns its type, scanning the
/// header's pairs in order; `None` on any malformed or truncated input.
fn find<R: BufRead>(r: &mut R, key: &str) -> Option<u32> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || !matches!(read_u32(r)?, 2 | 3) {
        return None;
    }
    let _tensors = read_u64(r)?;
    let pairs = read_u64(r)?;
    for _ in 0..pairs {
        let len = read_u64(r)?;
        if len > MAX_KEY {
            return None;
        }
        let mut name = vec![0u8; len as usize];
        r.read_exact(&mut name).ok()?;
        let ty = read_u32(r)?;
        if name == key.as_bytes() {
            return Some(ty);
        }
        skip_value(r, ty, 0)?;
    }
    None
}

/// Moves past one value of type `ty` without keeping it.
fn skip_value<R: BufRead>(r: &mut R, ty: u32, depth: u32) -> Option<()> {
    match ty {
        T_STRING => {
            let len = read_u64(r)?;
            if len > MAX_STRING {
                return None;
            }
            skip(r, len)
        }
        T_ARRAY => {
            if depth >= MAX_DEPTH {
                return None;
            }
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            match fixed_size(elem) {
                // A fixed-size array is skipped in one go; a length past the
                // end of the file comes out as a short skip.
                Some(size) => skip(r, count.checked_mul(size)?),
                None => (0..count).try_for_each(|_| skip_value(r, elem, depth + 1)),
            }
        }
        _ => skip(r, fixed_size(ty)?),
    }
}

/// Bytes in one value of a fixed-size type; `None` for strings, arrays and
/// types the spec does not define.
fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Discards exactly `n` bytes; `None` when the input ends first.
fn skip<R: BufRead>(r: &mut R, n: u64) -> Option<()> {
    let skipped = std::io::copy(&mut r.by_ref().take(n), &mut std::io::sink()).ok()?;
    (skipped == n).then_some(())
}

fn read_u32<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const T_U8: u32 = 0;
    const T_I16: u32 = 3;
    const T_U32: u32 = 4;
    const T_F32: u32 = 6;
    const T_BOOL: u32 = 7;
    const T_STRING: u32 = 8;
    const T_ARRAY: u32 = 9;
    const T_U64: u32 = 10;
    const T_F64: u32 = 12;

    /// A GGUF header under construction: `kv` pairs appended in order.
    struct Gguf {
        version: u32,
        kvs: Vec<Vec<u8>>,
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    impl Gguf {
        fn new(version: u32) -> Self {
            Self {
                version,
                kvs: Vec::new(),
            }
        }
        /// A pair whose value is `ty` followed by the raw `value` bytes.
        fn kv(mut self, key: &str, ty: u32, value: &[u8]) -> Self {
            let mut out = Vec::new();
            string(&mut out, key);
            out.extend(ty.to_le_bytes());
            out.extend(value);
            self.kvs.push(out);
            self
        }
        fn str_kv(self, key: &str, value: &str) -> Self {
            let mut v = Vec::new();
            string(&mut v, value);
            self.kv(key, T_STRING, &v)
        }
        fn bytes(&self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend(self.version.to_le_bytes());
            out.extend(0u64.to_le_bytes());
            out.extend((self.kvs.len() as u64).to_le_bytes());
            for kv in &self.kvs {
                out.extend(kv);
            }
            out
        }
    }

    fn read(bytes: &[u8]) -> Option<String> {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        read_chat_template(f.path())
    }

    const TEMPLATE: &str =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";

    /// Pairs of every fixed-size type, a 150k-entry string array, a nested
    /// array and a scalar array, all before the template, as a real
    /// tokenizer section lays them out.
    fn realistic(version: u32) -> Gguf {
        let mut tokens = Vec::new();
        tokens.extend(T_STRING.to_le_bytes());
        tokens.extend(150_000u64.to_le_bytes());
        for i in 0..150_000u32 {
            string(&mut tokens, &format!("tok{i}"));
        }
        let mut scores = Vec::new();
        scores.extend(T_F32.to_le_bytes());
        scores.extend(3u64.to_le_bytes());
        for s in [0.5f32, 1.0, 2.0] {
            scores.extend(s.to_le_bytes());
        }
        // An array of two arrays of u8.
        let mut nested = Vec::new();
        nested.extend(T_ARRAY.to_le_bytes());
        nested.extend(2u64.to_le_bytes());
        for n in [1u64, 2] {
            nested.extend(T_U8.to_le_bytes());
            nested.extend(n.to_le_bytes());
            nested.extend(std::iter::repeat_n(7u8, n as usize));
        }
        Gguf::new(version)
            .str_kv("general.architecture", "qwen2")
            .kv("general.file_type", T_U32, &15u32.to_le_bytes())
            .kv("x.i16", T_I16, &(-3i16).to_le_bytes())
            .kv("x.bool", T_BOOL, &[1])
            .kv("x.u64", T_U64, &9u64.to_le_bytes())
            .kv("x.f64", T_F64, &1.5f64.to_le_bytes())
            .kv("tokenizer.ggml.tokens", T_ARRAY, &tokens)
            .kv("tokenizer.ggml.scores", T_ARRAY, &scores)
            .kv("x.nested", T_ARRAY, &nested)
            .str_kv(CHAT_TEMPLATE_KEY, TEMPLATE)
            .kv("tokenizer.ggml.eos_token_id", T_U32, &2u32.to_le_bytes())
    }

    #[test]
    fn finds_the_template_after_large_arrays_in_v2_and_v3() {
        for version in [2, 3] {
            assert_eq!(
                read(&realistic(version).bytes()).as_deref(),
                Some(TEMPLATE),
                "v{version}"
            );
        }
    }

    #[test]
    fn a_gguf_that_would_embed_wrongly_is_told() {
        let told = |arch: &str, keys: &[(&str, u32)], pooling_set: bool| {
            let mut g = Gguf::new(3).str_kv("general.architecture", arch);
            for (key, n) in keys {
                g = g.kv(&format!("{arch}.{key}"), T_U32, &n.to_le_bytes());
            }
            let mut f = tempfile::NamedTempFile::new().unwrap();
            f.write_all(&g.bytes()).unwrap();
            embedding_fault(f.path(), pooling_set).unwrap_or_default()
        };
        let fault = |arch: &str, keys: &[(&str, u32)]| told(arch, keys, false);
        assert_eq!(fault("bert", &[("pooling_type", 1)]), "");
        assert!(fault("llama", &[]).contains("--embedding-pooling"));
        assert!(fault("bert", &[("pooling_type", 0)]).contains("--embedding-pooling"));
        assert_eq!(told("llama", &[], true), "");
        assert!(told("bert", &[("pooling_type", 4)], true).contains("reranker"));
        assert!(fault("bert", &[("pooling_type", 4)]).contains("reranker"));
        let gemma = "gemma-embedding";
        assert!(fault(gemma, &[("pooling_type", 1)]).contains("dense"));
        assert_eq!(
            fault(gemma, &[("pooling_type", 1), ("dense_2_feat_out", 3072)]),
            ""
        );
        assert_eq!(embedding_fault(Path::new("/nonexistent"), false), None);
    }

    #[test]
    fn a_file_without_the_key_has_no_template() {
        let g = Gguf::new(3).str_kv("general.architecture", "llama").kv(
            "general.file_type",
            T_U32,
            &15u32.to_le_bytes(),
        );
        assert_eq!(read(&g.bytes()), None);
    }

    #[test]
    fn a_bad_magic_or_unsupported_version_has_no_template() {
        let mut bytes = realistic(3).bytes();
        bytes[..4].copy_from_slice(b"GGML");
        assert_eq!(read(&bytes), None);
        // v1 used 32-bit counts: not read.
        assert_eq!(read(&realistic(1).bytes()), None);
        // A big-endian v3 file reads as version 0x03000000 here.
        let mut be = realistic(3).bytes();
        be[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(read(&be), None);
        assert_eq!(read(b""), None);
        assert_eq!(read(b"GGU"), None);
    }

    #[test]
    fn a_truncated_file_has_no_template() {
        let bytes = realistic(3).bytes();
        let at = bytes
            .windows(CHAT_TEMPLATE_KEY.len())
            .position(|w| w == CHAT_TEMPLATE_KEY.as_bytes())
            .unwrap();
        // Cut inside the tokens array, inside the key, inside the value.
        for cut in [1000, at + 4, at + CHAT_TEMPLATE_KEY.len() + 20] {
            assert_eq!(read(&bytes[..cut]), None, "cut at {cut}");
        }
        // The whole template present (only later pairs cut) still reads.
        let end = bytes.len() - 4;
        assert_eq!(read(&bytes[..end]).as_deref(), Some(TEMPLATE));
    }

    #[test]
    fn an_oversized_length_or_unknown_type_has_no_template() {
        // A string value claiming 1 TiB.
        let mut huge = Vec::new();
        huge.extend((1u64 << 40).to_le_bytes());
        let g = Gguf::new(3)
            .kv("x.big", T_STRING, &huge)
            .str_kv(CHAT_TEMPLATE_KEY, TEMPLATE);
        assert_eq!(read(&g.bytes()), None);
        // The template itself over the string cap.
        let mut over = Vec::new();
        over.extend((MAX_STRING + 1).to_le_bytes());
        let g = Gguf::new(3).kv(CHAT_TEMPLATE_KEY, T_STRING, &over);
        assert_eq!(read(&g.bytes()), None);
        // A key over the key cap.
        let mut bytes = Gguf::new(3).bytes();
        bytes[16..24].copy_from_slice(&1u64.to_le_bytes());
        bytes.extend((MAX_KEY + 1).to_le_bytes());
        assert_eq!(read(&bytes), None);
        // An array claiming u64::MAX elements of u32.
        let mut arr = Vec::new();
        arr.extend(T_U32.to_le_bytes());
        arr.extend(u64::MAX.to_le_bytes());
        let g = Gguf::new(3)
            .kv("x.arr", T_ARRAY, &arr)
            .str_kv(CHAT_TEMPLATE_KEY, TEMPLATE);
        assert_eq!(read(&g.bytes()), None);
        // A value type the spec does not define.
        let g = Gguf::new(3)
            .kv("x.what", 13, &[0; 8])
            .str_kv(CHAT_TEMPLATE_KEY, TEMPLATE);
        assert_eq!(read(&g.bytes()), None);
        // A template that is not UTF-8.
        let mut bad = Vec::new();
        bad.extend(2u64.to_le_bytes());
        bad.extend([0xff, 0xfe]);
        let g = Gguf::new(3).kv(CHAT_TEMPLATE_KEY, T_STRING, &bad);
        assert_eq!(read(&g.bytes()), None);
        // The template key with a non-string value.
        let g = Gguf::new(3).kv(CHAT_TEMPLATE_KEY, T_U32, &1u32.to_le_bytes());
        assert_eq!(read(&g.bytes()), None);
    }

    #[test]
    fn a_missing_file_has_no_template() {
        assert_eq!(read_chat_template(Path::new("/nonexistent/m.gguf")), None);
    }
}
