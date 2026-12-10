//! Stage-selective loader for `qwen4_moe` exports emitted by `tools/export_qwen4.py`.
//!
//! Directory layout:
//! ```text
//! <dir>/manifest.json
//! <dir>/embed.safetensors                # embed.weight [vocab, hidden] (Rank 0 only)
//! <dir>/head.safetensors                 # lm_head.weight, hc_norm, down, up (Last rank only)
//! <dir>/ple/ple_meta.safetensors         # PLE weights (Stage holding ple_layer_id ONLY)
//! <dir>/ple/ngram_table.bin              # XE4NGR1 flat N-gram table (Stage holding ple_layer_id ONLY)
//! <dir>/shells/layer_NN.safetensors      # HC + (GDN or QSA) + router + shared_expert
//! <dir>/experts/layer_NN/expert_EEE.bin  # int4_bin routed experts (or .safetensors in bf16 mode)
//! ```

use std::path::Path;

use half::bf16;
use serde::Deserialize;

use crate::dsv4::expert_mmap::MmapExpert;
use crate::dsv4::loader::{ExpertsMode, LoadError};
use crate::dsv4::st::{MappedBf16, StFile};
use crate::inkling::ov_head::OvHead;

use super::gdn::{GdnLayer, GdnWeights};
use super::hc::HcBlock;
use super::math::RopeCache;
use super::moe::{PrefetchGate, Qwen4Expert, Qwen4Moe};
use super::ple::{NgramTable, PleLayer, PleState};
use super::qlinear::{QLinear, ShellQuant};
use super::qsa::{QsaLayer, QsaWeights};

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Manifest {
    pub arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub eos_token_ids: Vec<i64>,
    pub max_position_embeddings: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    pub layer_types: Vec<String>,
    // GDN linear attention
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    // QSA sparse attention + indexer
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f64,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_experts_format")]
    pub experts_format: String,
    // PLE (0-based layer index; layer 1 for Qwen4-35B-A3B)
    #[serde(default = "default_ple_layer_id")]
    pub ple_layer_id: usize,
    #[serde(default = "default_ple_embed_dim")]
    pub ple_embed_dim: usize,
    #[serde(default = "default_ple_conv_k")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ple_conv_dilation")]
    pub ple_conv_dilation: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default)]
    pub has_ple: bool,
}

fn default_experts_format() -> String {
    "int4_bin".to_string()
}
fn default_ple_layer_id() -> usize {
    1
}
fn default_ple_embed_dim() -> usize {
    2048
}
fn default_ple_conv_k() -> usize {
    4
}
fn default_ple_conv_dilation() -> usize {
    3
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}

impl Qwen4Manifest {
    pub fn rot_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    pub fn is_qsa(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|t| t == "full_attention")
            .unwrap_or((layer_idx + 1).is_multiple_of(self.full_attention_interval.max(1)))
    }

    pub fn ple_total_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }
}

pub fn read_manifest(model_dir: &Path) -> Result<Qwen4Manifest, LoadError> {
    let raw = std::fs::read_to_string(model_dir.join("manifest.json"))?;
    serde_json::from_str(&raw).map_err(|e| LoadError::Manifest(e.to_string()))
}

pub enum AttnKind {
    Gdn(GdnLayer),
    Qsa(QsaLayer),
}

pub struct Qwen4Layer {
    pub layer_idx: usize,
    pub attn_hc: HcBlock,
    pub attn: AttnKind,
    pub mlp_hc: HcBlock,
    pub moe: Qwen4Moe,
}

pub struct Qwen4Head {
    pub mixer: HcBlock,
    pub lm_head: QLinear,
    /// Optional OpenVINO compressed-FC head (`<model_dir>/head_ov/openvino_model.xml`)
    /// for iGPU/NPU offload, enabled via `CASCADIA_QWEN4_OV_HEAD=1`
    /// (`CASCADIA_QWEN4_OV_HEAD_DEVICE`, default `"GPU"`). Falls back to
    /// `lm_head` on CPU if absent or if the device refuses a call.
    pub ov_head: Option<OvHead>,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

fn load_qwen4_ov_head(model_dir: &Path, vocab_size: usize) -> Option<OvHead> {
    if !crate::glm::env_flag("CASCADIA_QWEN4_OV_HEAD") {
        return None;
    }
    let xml = model_dir.join("head_ov").join("openvino_model.xml");
    if !xml.is_file() {
        tracing::warn!(
            path = %xml.display(),
            "CASCADIA_QWEN4_OV_HEAD set but model has no head_ov/ IR \
             (run tools/export_qwen4.py --out <dir> --ov-head); keeping CPU lm_head"
        );
        return None;
    }
    let device = std::env::var("CASCADIA_QWEN4_OV_HEAD_DEVICE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "GPU".into());
    tracing::info!(
        target: "cascadia::qwen4",
        event = "ov_head_config",
        device = %device,
        path = %xml.display(),
    );
    let ov = OvHead::new(xml, device, vocab_size);
    if !ov.warm() {
        return None;
    }
    Some(ov)
}

pub enum MappedBf16OrOwned {
    Mapped(MappedBf16),
    Owned(Vec<u16>),
}

impl MappedBf16OrOwned {
    pub fn as_slice(&self) -> &[u16] {
        match self {
            Self::Mapped(m) => m.as_slice(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub struct Qwen4StageModel {
    pub manifest: Qwen4Manifest,
    pub lo: usize,
    pub hi: usize,
    pub shell_quant: ShellQuant,
    pub embed: Option<MappedBf16OrOwned>,
    pub ple: Option<PleLayer>,
    pub layers: Vec<Qwen4Layer>,
    pub head: Option<Qwen4Head>,
    pub rope: RopeCache,
}

/// Reject a tensor whose stored shape differs from the shape the manifest implies,
/// so a short or transposed file fails at load instead of panicking at serve time.
fn expect_shape(st: &StFile, name: &str, expected: &[usize]) -> Result<(), LoadError> {
    let got = &st.info(name)?.shape;
    if got.as_slice() != expected {
        return Err(LoadError::Manifest(format!(
            "tensor {name} has shape {got:?}, manifest implies {expected:?}"
        )));
    }
    Ok(())
}

/// Read a `[out_dim, in_dim]` BF16 matrix after checking its shape.
fn bf16_2d(st: &StFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<u16>, LoadError> {
    expect_shape(st, name, &[out_dim, in_dim])?;
    Ok(st.bf16_bits(name)?.1)
}

fn load_bf16_from_st(
    st: &StFile,
    name: &str,
    shape: [usize; 2],
) -> Result<MappedBf16OrOwned, LoadError> {
    expect_shape(st, name, &shape)?;
    if let Some(m) = st.mapped_bf16(name)? {
        Ok(MappedBf16OrOwned::Mapped(m))
    } else {
        let (_, bits) = st.bf16_bits(name)?;
        Ok(MappedBf16OrOwned::Owned(bits))
    }
}

fn load_bf16_mapped_or_owned(
    path: &Path,
    name: &str,
    shape: [usize; 2],
) -> Result<MappedBf16OrOwned, LoadError> {
    let st = StFile::open_mmap(path)?;
    load_bf16_from_st(&st, name, shape)
}

fn load_hc(
    st: &StFile,
    prefix: &str,
    m: &Qwen4Manifest,
    has_inject: bool,
) -> Result<HcBlock, LoadError> {
    let (_, hc_norm) = st.f32(&format!("{prefix}.hc_norm.weight"))?;
    let (_, down) = st.bf16_bits(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let (_, up) = st.bf16_bits(&format!("{prefix}.input_mix_weight_up.weight"))?;
    let inject = if has_inject {
        let (_, w) = st.bf16_bits(&format!("{prefix}.block_inject_weight.weight"))?;
        Some(w)
    } else {
        None
    };
    Ok(HcBlock {
        hc_norm,
        down,
        up,
        inject,
        hc_count: m.hc_count,
        hidden_size: m.hidden_size,
        lowrank: m.hc_lowrank,
        eps: m.rms_norm_eps,
    })
}

fn dequant_int4_section(
    buf: &[u8],
    off: &mut usize,
    out_dim: usize,
    in_dim: usize,
    name: &str,
) -> Result<Vec<f32>, LoadError> {
    const G: usize = 32;
    if !in_dim.is_multiple_of(G) {
        return Err(LoadError::Manifest(format!(
            "int4 expert {name} in_dim={in_dim} must be a multiple of group size {G}"
        )));
    }
    let packed_len = out_dim
        .checked_mul(in_dim / 2)
        .ok_or_else(|| LoadError::ExpertBin(name.into(), buf.len()))?;
    let scale_len = out_dim
        .checked_mul(in_dim / G)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| LoadError::ExpertBin(name.into(), buf.len()))?;
    let section_end = off
        .checked_add(packed_len)
        .and_then(|v| v.checked_add(scale_len))
        .ok_or_else(|| LoadError::ExpertBin(name.into(), buf.len()))?;
    if buf.len() < section_end {
        return Err(LoadError::ExpertBin(name.into(), buf.len()));
    }
    let packed = &buf[*off..*off + packed_len];
    let scales = &buf[*off + packed_len..section_end];
    *off = section_end;
    let ng = in_dim / G;
    let mut w = vec![0.0f32; out_dim * in_dim];
    for o in 0..out_dim {
        for g in 0..ng {
            let s = bf16::from_le_bytes([scales[(o * ng + g) * 2], scales[(o * ng + g) * 2 + 1]])
                .to_f32();
            for i in 0..G / 2 {
                let byte = packed[o * in_dim / 2 + g * G / 2 + i];
                let lo = (byte & 0x0F) as i32 - 8;
                let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                w[o * in_dim + g * G + 2 * i] = lo as f32 * s;
                w[o * in_dim + g * G + 2 * i + 1] = hi as f32 * s;
            }
        }
    }
    Ok(w)
}

fn load_expert(
    model_dir: &Path,
    layer_idx: usize,
    eid: usize,
    m: &Qwen4Manifest,
    mode: ExpertsMode,
) -> Result<Qwen4Expert, LoadError> {
    let dir = model_dir
        .join("experts")
        .join(format!("layer_{layer_idx:02}"));
    if m.experts_format == "bf16_st" {
        let st = StFile::open(&dir.join(format!("expert_{eid:03}.safetensors")))?;
        let (h, inter) = (m.hidden_size, m.moe_intermediate_size);
        let wg = bf16_2d(&st, "gate_proj.weight", inter, h)?;
        let wu = bf16_2d(&st, "up_proj.weight", inter, h)?;
        let wd = bf16_2d(&st, "down_proj.weight", h, inter)?;
        return Ok(Qwen4Expert::Bf16 { wg, wu, wd });
    }
    let path = dir.join(format!("expert_{eid:03}.bin"));
    match mode {
        ExpertsMode::Mmap => {
            let mm = MmapExpert::open(&path, m.hidden_size, m.moe_intermediate_size)?;
            Ok(Qwen4Expert::Mmap(mm))
        }
        ExpertsMode::Eager => {
            let buf = std::fs::read(&path)?;
            let mut off = 0;
            let name = path.display().to_string();
            let wg = dequant_int4_section(
                &buf,
                &mut off,
                m.moe_intermediate_size,
                m.hidden_size,
                &name,
            )?;
            let wu = dequant_int4_section(
                &buf,
                &mut off,
                m.moe_intermediate_size,
                m.hidden_size,
                &name,
            )?;
            let wd = dequant_int4_section(
                &buf,
                &mut off,
                m.hidden_size,
                m.moe_intermediate_size,
                &name,
            )?;
            Ok(Qwen4Expert::EagerF32 { wg, wu, wd })
        }
    }
}

/// Load ONLY the slice `[lo, hi)` needed by this pipeline stage.
/// - `embed.safetensors` is opened ONLY when `is_first`.
/// - `ple/` is opened ONLY when `m.has_ple && lo <= m.ple_layer_id && m.ple_layer_id < hi`.
/// - `head.safetensors` is opened ONLY when `is_last`.
pub fn load_stage_model(
    model_dir: &Path,
    max_seq: usize,
    lo: usize,
    hi: usize,
    is_first: bool,
    is_last: bool,
    mode: ExpertsMode,
) -> Result<Qwen4StageModel, LoadError> {
    load_stage_model_with_quant(model_dir, max_seq, lo, hi, is_first, is_last, mode, None)
}

/// Same as [`load_stage_model`], with an optional explicit [`ShellQuant`] override
/// (used by tests to exercise INT4 shells without mutating process env vars).
#[allow(clippy::too_many_arguments)]
pub fn load_stage_model_with_quant(
    model_dir: &Path,
    max_seq: usize,
    lo: usize,
    hi: usize,
    is_first: bool,
    is_last: bool,
    mode: ExpertsMode,
    shell_quant_override: Option<ShellQuant>,
) -> Result<Qwen4StageModel, LoadError> {
    let m = read_manifest(model_dir)?;
    let shell_quant = shell_quant_override.unwrap_or_else(|| ShellQuant::resolve(m.hidden_size));
    if m.arch != "qwen4_moe" {
        return Err(LoadError::Manifest(format!(
            "expected arch \"qwen4_moe\", got \"{}\"",
            m.arch
        )));
    }
    if m.experts_format != "int4_bin" && m.experts_format != "bf16_st" {
        return Err(LoadError::Manifest(format!(
            "unsupported experts_format \"{}\"; expected \"int4_bin\" or \"bf16_st\"",
            m.experts_format
        )));
    }
    if m.hc_count == 0 || m.hidden_size == 0 || m.vocab_size == 0 || m.num_layers == 0 {
        return Err(LoadError::Manifest(
            "hc_count, hidden_size, vocab_size, and num_layers must all be > 0".into(),
        ));
    }
    if m.linear_num_key_heads == 0
        || m.linear_key_head_dim == 0
        || m.linear_num_value_heads == 0
        || m.linear_value_head_dim == 0
        || !m
            .linear_num_value_heads
            .is_multiple_of(m.linear_num_key_heads)
        || m.linear_conv_kernel_dim == 0
    {
        return Err(LoadError::Manifest(
            "invalid GDN head/conv dimensions in manifest".into(),
        ));
    }
    if m.num_key_value_heads == 0
        || m.num_attention_heads == 0
        || !m.num_attention_heads.is_multiple_of(m.num_key_value_heads)
        || m.head_dim == 0
        || m.indexer_head_dim == 0
        || m.indexer_compress_ratio == 0
    {
        return Err(LoadError::Manifest(
            "invalid QSA/indexer dimensions in manifest".into(),
        ));
    }
    let rot_dim = m.rot_dim();
    if !rot_dim.is_multiple_of(2) || rot_dim > m.head_dim.min(m.indexer_head_dim) {
        return Err(LoadError::Manifest(format!(
            "invalid rot_dim={rot_dim} for head_dim={} indexer_head_dim={}",
            m.head_dim, m.indexer_head_dim
        )));
    }
    if m.num_experts == 0
        || m.num_experts_per_tok == 0
        || m.num_experts_per_tok > m.num_experts
        || m.moe_intermediate_size == 0
        || m.shared_expert_intermediate_size == 0
    {
        return Err(LoadError::Manifest(format!(
            "invalid MoE expert counts/dims: num_experts={}, top_k={}, moe_inter={}, shared_inter={}",
            m.num_experts,
            m.num_experts_per_tok,
            m.moe_intermediate_size,
            m.shared_expert_intermediate_size
        )));
    }
    if lo >= hi || hi > m.num_layers {
        return Err(LoadError::Manifest(format!(
            "invalid layer range [{lo}, {hi}) for num_layers={}",
            m.num_layers
        )));
    }

    let embed = if is_first {
        Some(load_bf16_mapped_or_owned(
            &model_dir.join("embed.safetensors"),
            "embed.weight",
            [m.vocab_size, m.hidden_size],
        )?)
    } else {
        None
    };

    // PLE strictly confined to the stage owning `ple_layer_id` (always Stage 0).
    let ple = if m.has_ple && lo <= m.ple_layer_id && m.ple_layer_id < hi {
        if m.ple_conv_kernel_size == 0 || m.ple_conv_dilation == 0 {
            return Err(LoadError::Manifest(
                "ple_conv_kernel_size and ple_conv_dilation must be >= 1".into(),
            ));
        }
        let ple_dir = model_dir.join("ple");
        let table = NgramTable::open(&ple_dir.join("ngram_table.bin"), m.ple_total_heads())?;
        if table.header.head_dim * m.ple_total_heads() != m.ple_embed_dim {
            return Err(LoadError::Manifest(format!(
                "PLE ngram table dim ({} * {}) != manifest ple_embed_dim ({})",
                table.header.head_dim,
                m.ple_total_heads(),
                m.ple_embed_dim
            )));
        }
        let st = StFile::open(&ple_dir.join("ple_meta.safetensors"))?;
        let (_, key_proj) = st.bf16_bits("key_proj.weight")?;
        let (_, value_proj) = st.bf16_bits("value_proj.weight")?;
        let (_, norm_key) = st.f32("norm_key.weight")?;
        let (_, norm_query) = st.f32("norm_query.weight")?;
        let (_, norm_conv) = st.f32("norm_conv.weight")?;
        let (_, conv1d_w) = st.f32("conv1d.weight")?;
        let width = m.hc_count * m.hidden_size;
        let state = PleState::new(
            table.header.eos_id,
            m.ple_conv_kernel_size,
            m.ple_conv_dilation,
            width,
        );
        Some(PleLayer {
            table,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_w,
            hc_count: m.hc_count,
            hidden_size: m.hidden_size,
            ple_dim: m.ple_embed_dim,
            conv_k: m.ple_conv_kernel_size,
            dilation: m.ple_conv_dilation,
            eps: m.rms_norm_eps,
            state,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(hi - lo);
    for li in lo..hi {
        let st = StFile::open(
            &model_dir
                .join("shells")
                .join(format!("layer_{li:02}.safetensors")),
        )?;
        let attn_hc = load_hc(&st, "attn_hyper_connection", &m, true)?;
        let mlp_hc = load_hc(&st, "mlp_hyper_connection", &m, true)?;

        let attn = if m.is_qsa(li) {
            let q_out = m.num_attention_heads * 2 * m.head_dim;
            let kv_out = m.num_key_value_heads * m.head_dim;
            let o_in = m.num_attention_heads * m.head_dim;
            let idx_out = (m.indexer_n_heads + 1) * m.indexer_head_dim;
            let q_proj = bf16_2d(&st, "self_attn.q_proj.weight", q_out, m.hidden_size)?;
            let k_proj = bf16_2d(&st, "self_attn.k_proj.weight", kv_out, m.hidden_size)?;
            let v_proj = bf16_2d(&st, "self_attn.v_proj.weight", kv_out, m.hidden_size)?;
            let o_proj = bf16_2d(&st, "self_attn.o_proj.weight", m.hidden_size, o_in)?;
            let (_, q_norm) = st.f32("self_attn.q_norm.weight")?;
            let (_, k_norm) = st.f32("self_attn.k_norm.weight")?;
            let idx_qk_proj = bf16_2d(
                &st,
                "self_attn.indexer.index_qk_proj.weight",
                idx_out,
                m.hidden_size,
            )?;
            let (_, idx_q_norm) = st.f32("self_attn.indexer.q_layernorm.weight")?;
            let (_, idx_k_norm) = st.f32("self_attn.indexer.k_layernorm.weight")?;
            AttnKind::Qsa(QsaLayer::new(QsaWeights {
                q_proj: QLinear::from_bf16_vec(q_proj, q_out, m.hidden_size, shell_quant),
                k_proj: QLinear::from_bf16_vec(k_proj, kv_out, m.hidden_size, shell_quant),
                v_proj: QLinear::from_bf16_vec(v_proj, kv_out, m.hidden_size, shell_quant),
                o_proj: QLinear::from_bf16_vec(o_proj, m.hidden_size, o_in, shell_quant),
                q_norm,
                k_norm,
                idx_qk_proj: QLinear::from_bf16_vec(
                    idx_qk_proj,
                    idx_out,
                    m.hidden_size,
                    shell_quant,
                ),
                idx_q_norm,
                idx_k_norm,
                hidden_size: m.hidden_size,
                hq: m.num_attention_heads,
                hkv: m.num_key_value_heads,
                head_dim: m.head_dim,
                idx_hq: m.indexer_n_heads,
                idx_d: m.indexer_head_dim,
                idx_budget: m.indexer_budget,
                idx_compress: m.indexer_compress_ratio,
                eps: m.rms_norm_eps,
            }))
        } else {
            let qkv_dim = m.linear_num_key_heads * m.linear_key_head_dim * 2
                + m.linear_num_value_heads * m.linear_value_head_dim;
            let v_dim = m.linear_num_value_heads * m.linear_value_head_dim;
            let hv = m.linear_num_value_heads;
            let in_proj_qkv = bf16_2d(
                &st,
                "linear_attn.in_proj_qkv.weight",
                qkv_dim,
                m.hidden_size,
            )?;
            let in_proj_z = bf16_2d(&st, "linear_attn.in_proj_z.weight", v_dim, m.hidden_size)?;
            let in_proj_a = bf16_2d(&st, "linear_attn.in_proj_a.weight", hv, m.hidden_size)?;
            let in_proj_b = bf16_2d(&st, "linear_attn.in_proj_b.weight", hv, m.hidden_size)?;
            let (_, conv1d_w) = st.f32("linear_attn.conv1d.weight")?;
            let (_, a_log) = st.f32("linear_attn.A_log")?;
            let (_, dt_bias) = st.f32("linear_attn.dt_bias")?;
            let (_, norm) = st.f32("linear_attn.norm.weight")?;
            let out_proj = bf16_2d(&st, "linear_attn.out_proj.weight", m.hidden_size, v_dim)?;
            AttnKind::Gdn(GdnLayer::new(GdnWeights {
                in_proj_qkv: QLinear::from_bf16_vec(
                    in_proj_qkv,
                    qkv_dim,
                    m.hidden_size,
                    shell_quant,
                ),
                in_proj_z: QLinear::from_bf16_vec(in_proj_z, v_dim, m.hidden_size, shell_quant),
                // Keep tiny decay/beta projections BF16 to preserve exact recurrence gates.
                in_proj_a: QLinear::from_bf16_vec(
                    in_proj_a,
                    m.linear_num_value_heads,
                    m.hidden_size,
                    ShellQuant::Bf16,
                ),
                in_proj_b: QLinear::from_bf16_vec(
                    in_proj_b,
                    m.linear_num_value_heads,
                    m.hidden_size,
                    ShellQuant::Bf16,
                ),
                conv1d_w,
                a_log,
                dt_bias,
                norm,
                out_proj: QLinear::from_bf16_vec(out_proj, m.hidden_size, v_dim, shell_quant),
                hidden_size: m.hidden_size,
                hk: m.linear_num_key_heads,
                dk: m.linear_key_head_dim,
                hv: m.linear_num_value_heads,
                dv: m.linear_value_head_dim,
                conv_k: m.linear_conv_kernel_dim,
                eps: m.rms_norm_eps,
            }))
        };

        let (h, sh) = (m.hidden_size, m.shared_expert_intermediate_size);
        let router = bf16_2d(&st, "mlp.gate.weight", m.num_experts, h)?;
        let (_, shared_expert_gate) = st.bf16_bits("mlp.shared_expert_gate.weight")?;
        let shared_wg = bf16_2d(&st, "mlp.shared_expert.gate_proj.weight", sh, h)?;
        let shared_wu = bf16_2d(&st, "mlp.shared_expert.up_proj.weight", sh, h)?;
        let shared_wd = bf16_2d(&st, "mlp.shared_expert.down_proj.weight", h, sh)?;
        let mut experts = Vec::with_capacity(m.num_experts);
        for eid in 0..m.num_experts {
            experts.push(load_expert(model_dir, li, eid, &m, mode)?);
        }

        layers.push(Qwen4Layer {
            layer_idx: li,
            attn_hc,
            attn,
            mlp_hc,
            moe: Qwen4Moe {
                // Keep router BF16 (~1 MB/layer) so top-8 expert selection is unperturbed.
                router: QLinear::from_bf16_vec(
                    router,
                    m.num_experts,
                    m.hidden_size,
                    ShellQuant::Bf16,
                ),
                shared_expert_gate,
                shared_wg: QLinear::from_bf16_vec(
                    shared_wg,
                    m.shared_expert_intermediate_size,
                    m.hidden_size,
                    shell_quant,
                ),
                shared_wu: QLinear::from_bf16_vec(
                    shared_wu,
                    m.shared_expert_intermediate_size,
                    m.hidden_size,
                    shell_quant,
                ),
                shared_wd: QLinear::from_bf16_vec(
                    shared_wd,
                    m.hidden_size,
                    m.shared_expert_intermediate_size,
                    shell_quant,
                ),
                experts,
                hidden_size: m.hidden_size,
                moe_inter: m.moe_intermediate_size,
                shared_inter: m.shared_expert_intermediate_size,
                top_k: m.num_experts_per_tok,
                prefetch_gate: PrefetchGate::new(m.num_experts),
            },
        });
    }

    let head = if is_last {
        let head_path = model_dir.join("head.safetensors");
        // Open head.safetensors once via mmap so we never heap-read the ~1 GiB
        // lm_head.weight; when `shell_quant == Int4`, quantize straight from the
        // mapping to ~286 MiB and release the 1 GiB mapping immediately.
        let st = StFile::open_mmap(&head_path)?;
        let mixer = load_hc(&st, "hyper_connection_mixer", &m, false)?;
        let lm_head = match load_bf16_from_st(&st, "lm_head.weight", [m.vocab_size, m.hidden_size])?
        {
            MappedBf16OrOwned::Mapped(mm) => {
                QLinear::from_mapped_bf16(mm, m.vocab_size, m.hidden_size, shell_quant)
            }
            MappedBf16OrOwned::Owned(v) => {
                QLinear::from_bf16_vec(v, m.vocab_size, m.hidden_size, shell_quant)
            }
        };
        let ov_head = load_qwen4_ov_head(model_dir, m.vocab_size);
        Some(Qwen4Head {
            mixer,
            lm_head,
            ov_head,
            vocab_size: m.vocab_size,
            hidden_size: m.hidden_size,
        })
    } else {
        None
    };

    let rope = RopeCache::new(max_seq, m.rot_dim(), m.rope_theta);

    Ok(Qwen4StageModel {
        manifest: m,
        lo,
        hi,
        shell_quant,
        embed,
        ple,
        layers,
        head,
        rope,
    })
}

/// A one-layer `qwen4_moe` manifest with the given native window.
#[cfg(test)]
pub(crate) fn test_manifest_json(vocab: usize, hidden: usize, window: usize) -> serde_json::Value {
    serde_json::json!({
        "arch": "qwen4_moe", "num_layers": 1, "hidden_size": hidden,
        "vocab_size": vocab, "eos_token_ids": [0], "max_position_embeddings": window,
        "hc_count": 2, "hc_lowrank": 2, "rms_norm_eps": 1e-6,
        "full_attention_interval": 4, "layer_types": ["linear_attention"],
        "linear_num_key_heads": 1, "linear_key_head_dim": 4,
        "linear_num_value_heads": 1, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4, "num_attention_heads": 1,
        "num_key_value_heads": 1, "head_dim": 4, "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0, "indexer_n_heads": 1, "indexer_kv_heads": 1,
        "indexer_head_dim": 4, "indexer_budget": 4, "indexer_compress_ratio": 1,
        "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 4
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write a one-tensor BF16 safetensors file with the given shape (zeros).
    fn write_bf16_st(path: &Path, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let header = serde_json::json!({
            name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, n * 2]}
        })
        .to_string();
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(header.as_bytes());
        buf.extend(std::iter::repeat_n(0u8, n * 2));
        std::fs::write(path, buf).unwrap();
    }

    fn write_manifest(dir: &Path, vocab: usize, hidden: usize) {
        let m = test_manifest_json(vocab, hidden, 64);
        std::fs::write(dir.join("manifest.json"), m.to_string()).unwrap();
    }

    #[test]
    fn short_embed_is_a_load_error_not_a_serve_panic() {
        let dir = tempfile::tempdir().unwrap();
        let (vocab, hidden) = (16, 8);
        write_manifest(dir.path(), vocab, hidden);
        // One row short of [vocab, hidden].
        write_bf16_st(
            &dir.path().join("embed.safetensors"),
            "embed.weight",
            &[vocab - 1, hidden],
        );
        let err = match load_stage_model(dir.path(), 64, 0, 1, true, false, ExpertsMode::Eager) {
            Ok(_) => panic!("short embed.weight loaded"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("embed.weight") && err.contains("[15, 8]") && err.contains("[16, 8]"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn short_lm_head_is_a_load_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("head.safetensors");
        write_bf16_st(&path, "lm_head.weight", &[15, 8]);
        let st = StFile::open_mmap(&path).unwrap();
        let err = match load_bf16_from_st(&st, "lm_head.weight", [16, 8]) {
            Ok(_) => panic!("short lm_head.weight loaded"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("lm_head.weight"), "unexpected error: {err}");
    }
}
