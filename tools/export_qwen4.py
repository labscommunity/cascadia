#!/usr/bin/env python3
"""Export Qwen4-MoE (`Qwen/Qwen4-35B-A3B`, arch `qwen4_moe`) into Cascadia's
sparse-MoE layout for single-node and multi-PC pipeline-parallel serving.

Output layout:
    <out>/manifest.json
    <out>/tokenizer.json, tokenizer_config.json, chat_template.jinja
    <out>/embed.safetensors                    # embed.weight [vocab, hidden] BF16 (Stage 0 only)
    <out>/head.safetensors                     # hyper_connection_mixer.* + lm_head.weight (Last stage only)
    <out>/ple/ple_meta.safetensors             # Layer-1 PLE weights (Stage 0 only)
    <out>/ple/ngram_table.bin                  # XE4NGR1 flat N-gram table (Stage 0 only, zero-RAM pread)
    <out>/shells/layer_NN.safetensors          # HC + (GDN or QSA+indexer) + router + shared_expert (BF16)
    <out>/experts/layer_NN/expert_EEE.bin      # Routed experts in Cascadia int4_bin (group=32) format
    <out>/reference.json                       # --tiny only (exact PyTorch BF16 reference logits/tokens)

Usage:
    # Deterministic synthetic tiny model + PyTorch reference for parity/wire tests:
    python tools/export_qwen4.py --tiny --out /tmp/qwen4_tiny

    # Real Qwen4-35B-A3B checkpoint (reusing an existing XE4NGR1 n-gram table if present):
    python tools/export_qwen4.py --model /path/to/Qwen4-35B-A3B --out /path/to/qwen4-35b-export \
        --ngram-bin /path/to/ngram_int4_had128.bin

    # Add optional OpenVINO iGPU/NPU lm_head IR to an existing export (no PyTorch needed):
    python tools/export_qwen4.py --out /path/to/qwen4-35b-export --ov-head --ov-head-weights int8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    safe_open = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

NGRAM_MAGIC = b"XE4NGR1\x00"
NGRAM_DATA_OFFSET = 4096
INT4_GROUP = 32


def make_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h * (n ** -0.5)


def pack_ngram_header(
    fmt: int,
    num_rows: int,
    head_dim: int,
    row_bytes: int,
    eos_id: int,
    mult: list[int],
    vsz: list[int],
    offs: list[int],
) -> bytes:
    vsz16 = list(vsz) + [0] * (16 - len(vsz))
    offs16 = list(offs) + [0] * (16 - len(offs))
    buf = struct.pack(
        "<8sIIQIIq3q16Q16Q8Q",
        NGRAM_MAGIC,
        1,
        fmt,
        num_rows,
        head_dim,
        row_bytes,
        eos_id,
        *mult,
        *vsz16,
        *offs16,
        *([0] * 8),
    )
    assert len(buf) <= NGRAM_DATA_OFFSET
    return buf + b"\x00" * (NGRAM_DATA_OFFSET - len(buf))


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def pack_int4_grouped(w: np.ndarray) -> bytes:
    """[out, in] fp32 -> packed u8 [out, in/2] + bf16-LE scales [out, in/32]."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    out, inn = w.shape
    assert inn % INT4_GROUP == 0, f"in_dim {inn} not divisible by {INT4_GROUP}"
    wg = w.reshape(out, inn // INT4_GROUP, INT4_GROUP)
    max_abs = np.abs(wg).max(axis=2)
    s = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.round(wg / s[:, :, None]), -8, 7).astype(np.int32)
    nib = (q + 8).astype(np.uint8).reshape(out, inn)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    bf = _f32_to_bf16_u16(s)
    return packed.tobytes() + bf.tobytes()


def write_expert_bin(wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(pack_int4_grouped(wg))
        f.write(pack_int4_grouped(wu))
        f.write(pack_int4_grouped(wd))


# ---------------------------------------------------------------------------
# Pure-PyTorch Qwen4-MoE reference (for --tiny golden generation)
# ---------------------------------------------------------------------------
def _gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None):
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out = out.flatten(-2)
    else:
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + w.float())).to(torch.bfloat16)


def _rmsnorm_gated(x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor, eps: float):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = w * xf.to(torch.bfloat16)
    return (out * torch.sigmoid(gate.float())).to(torch.bfloat16)


def _rotate_half(x: torch.Tensor):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    r = cos.shape[-1]
    xr, xn = x[..., :r], x[..., r:]
    xr = (xr * cos) + (_rotate_half(xr) * sin)
    return torch.cat((xr, xn), dim=-1)


def _build_rope(t_len: int, rot_dim: int, theta: float):
    pos = torch.arange(t_len, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def _ref_ngram_ids(tokens: list[int], mult: list[int], vsz: list[int], offs: list[int], eos_id: int):
    half = len(vsz) // 2
    out = []
    for p, t0 in enumerate(tokens):
        t1 = tokens[p - 1] if p >= 1 else eos_id
        t2 = tokens[p - 2] if p >= 2 else eos_id
        if t1 == eos_id:
            t2 = eos_id
        b2 = ((t0 * mult[0]) ^ (t1 * mult[1])) & 0xFFFFFFFFFFFFFFFF
        b3 = (((t0 * mult[0]) ^ (t1 * mult[1]) ^ (t2 * mult[2]))) & 0xFFFFFFFFFFFFFFFF
        row = [(b2 % vsz[h]) + offs[h] for h in range(half)] + [
            (b3 % vsz[h]) + offs[h] for h in range(half, len(vsz))
        ]
        out.append(row)
    return out


def _ref_forward(
    cfg: dict,
    weights: dict,
    ngram_table: torch.Tensor,
    mult: list[int],
    vsz: list[int],
    offs: list[int],
    tokens: list[int],
) -> torch.Tensor:
    """Exact BF16 PyTorch forward returning logits [T, vocab] in f32."""
    T = len(tokens)
    H = cfg["hidden_size"]
    hc = cfg["hc_count"]
    eps = cfg["rms_norm_eps"]
    rot_dim = int(round(cfg["head_dim"] * cfg["partial_rotary_factor"]))
    cos, sin = _build_rope(T, rot_dim, cfg["rope_theta"])

    tok_t = torch.tensor(tokens, dtype=torch.long)
    x = weights["embed"][tok_t]  # [T, H] bf16
    h = x.repeat(1, hc).contiguous()  # [T, hc*H] bf16

    def hc_mix(hc_w, cur_h, use_combine=True):
        hn = _gemma_rmsnorm(cur_h, hc_w["hc_norm"], eps, group_size=H)
        mix = F.silu(F.linear(hn, hc_w["down"]) / float(hc))
        mix = torch.sigmoid(F.linear(mix, hc_w["up"])).unflatten(-1, (hc, H))
        mixed = (mix * hn.unflatten(-1, (hc, H))).mean(dim=-2)
        if not use_combine:
            return mixed
        inj = 2.0 * torch.sigmoid(F.linear(hn, hc_w["inject"]) / float(hc))
        return mixed, inj

    for li in range(cfg["num_layers"]):
        if cfg["has_ple"] and li == cfg["ple_layer_id"]:
            ple_w = weights["ple"]
            ids = _ref_ngram_ids(tokens, mult, vsz, offs, cfg["eos_token_ids"][0])
            embs = torch.stack(
                [ngram_table[row].reshape(-1) for row in ids], dim=0
            )  # [T, ple_embed_dim] bf16
            kn = _gemma_rmsnorm(F.linear(embs, ple_w["key_proj"]), ple_w["norm_key"], eps, H).unflatten(-1, (hc, H))
            val = F.linear(embs, ple_w["value_proj"])  # [T, H]
            qn = _gemma_rmsnorm(h, ple_w["norm_query"], eps, H).unflatten(-1, (hc, H))
            gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(float(H))
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
            gvn = _gemma_rmsnorm(gv, ple_w["norm_conv"], eps, H)
            dil = cfg["ple_conv_dilation"]
            k = cfg["ple_conv_kernel_size"]
            pad = (k - 1) * dil
            conv_in = gvn.transpose(0, 1).unsqueeze(0)  # [1, hc*H, T]
            conv_out = F.silu(
                F.conv1d(F.pad(conv_in, (pad, 0)), ple_w["conv1d"].unsqueeze(1), dilation=dil, groups=hc * H)
            ).squeeze(0).transpose(0, 1)
            h = h + gv + conv_out

        lw = weights["layers"][li]
        mixed, inj = hc_mix(lw["attn_hc"], h, True)
        if cfg["layer_types"][li] == "linear_attention":
            g = lw["attn"]
            hk, dk = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
            hv, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
            qkv_dim = 2 * hk * dk + hv * dv
            qkv = F.linear(mixed, g["in_proj_qkv"]).transpose(0, 1).unsqueeze(0)
            qkv = F.silu(
                F.conv1d(F.pad(qkv, (cfg["linear_conv_kernel_dim"] - 1, 0)), g["conv1d"].unsqueeze(1), groups=qkv_dim)
            ).squeeze(0).transpose(0, 1)
            q, k, v = torch.split(qkv, [hk * dk, hk * dk, hv * dv], dim=-1)
            q = q.view(T, hk, dk).repeat_interleave(hv // hk, dim=1).float()
            k = k.view(T, hk, dk).repeat_interleave(hv // hk, dim=1).float()
            v = v.view(T, hv, dv).float()
            q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (dk ** -0.5)
            k = F.normalize(k, p=2, dim=-1, eps=1e-6)
            z = F.linear(mixed, g["in_proj_z"]).view(T, hv, dv)
            a = F.linear(mixed, g["in_proj_a"]).float()
            b = F.linear(mixed, g["in_proj_b"]).float()
            beta = torch.sigmoid(b)
            gg = -g["A_log"].float().exp() * F.softplus(a + g["dt_bias"].float())
            S = torch.zeros((hv, dk, dv), dtype=torch.float32)
            outs = []
            for t in range(T):
                decay = gg[t].exp()[:, None, None]
                S = S * decay
                kv_mem = torch.einsum("hdv,hd->hv", S, k[t])
                delta = (v[t] - kv_mem) * beta[t, :, None]
                S = S + torch.einsum("hd,hv->hdv", k[t], delta)
                ot = torch.einsum("hdv,hd->hv", S, q[t]).to(torch.bfloat16)
                outs.append(ot)
            o = torch.stack(outs, dim=0)
            y = _rmsnorm_gated(o, g["norm"], z, eps).reshape(T, hv * dv)
            attn_out = F.linear(y, g["out_proj"])
        else:
            s = lw["attn"]
            hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
            qg = F.linear(mixed, s["q_proj"]).view(T, hq, 2 * d)
            q, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(T, hq * d)
            q = _apply_partial_rope(_gemma_rmsnorm(q, s["q_norm"], eps), cos[:, None, :], sin[:, None, :])
            k = _apply_partial_rope(
                _gemma_rmsnorm(F.linear(mixed, s["k_proj"]).view(T, hkv, d), s["k_norm"], eps),
                cos[:, None, :],
                sin[:, None, :],
            )
            v = F.linear(mixed, s["v_proj"]).view(T, hkv, d)

            idx_hq = cfg["indexer_n_heads"]
            idx_d = cfg["indexer_head_dim"]
            idx_c = cfg["indexer_compress_ratio"]
            idx_max_g = cfg["indexer_budget"] // idx_c
            iqk = F.linear(mixed, s["idx_qk_proj"])
            iq, ik = torch.split(iqk, [idx_hq * idx_d, idx_d], dim=-1)
            iq = _apply_partial_rope(
                _gemma_rmsnorm(iq.view(T, idx_hq, idx_d), s["idx_q_norm"], eps),
                cos[:, None, :],
                sin[:, None, :],
            )
            n_grp = T // idx_c
            if n_grp > 0:
                kg = ik[: n_grp * idx_c].view(n_grp, idx_c, idx_d).float().mean(dim=1).to(torch.bfloat16)
                kg = _apply_partial_rope(
                    _gemma_rmsnorm(kg, s["idx_k_norm"], eps),
                    cos[: n_grp * idx_c : idx_c],
                    sin[: n_grp * idx_c : idx_c],
                )
            else:
                kg = None

            q_t = q.transpose(0, 1).unsqueeze(0)  # [1, hq, T, d]
            k_rep = k.transpose(0, 1).repeat_interleave(hq // hkv, dim=0).unsqueeze(0)
            v_rep = v.transpose(0, 1).repeat_interleave(hq // hkv, dim=0).unsqueeze(0)

            mask = torch.zeros((T, T), dtype=torch.bool)
            for t in range(T):
                comp_g = (t + 1) // idx_c
                if comp_g <= idx_max_g:
                    mask[t, : t + 1] = True
                else:
                    sc = torch.einsum("hd,gd->hg", iq[t].float(), kg[:comp_g].float()).relu().sum(dim=0) / math.sqrt(float(idx_d))
                    _, top_g = torch.sort(sc, descending=True, stable=True)
                    for gidx in top_g[:idx_max_g].tolist():
                        mask[t, gidx * idx_c : (gidx + 1) * idx_c] = True
                    mask[t, comp_g * idx_c : t + 1] = True
            ao = F.scaled_dot_product_attention(q_t, k_rep, v_rep, attn_mask=mask[None, None, :, :], scale=d ** -0.5)
            ao = ao.squeeze(0).transpose(0, 1).reshape(T, hq * d) * torch.sigmoid(gate)
            attn_out = F.linear(ao.to(torch.bfloat16), s["o_proj"])

        h = h + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        mixed_m, inj_m = hc_mix(lw["mlp_hc"], h, True)
        m = lw["moe"]
        sh = F.linear(F.silu(F.linear(mixed_m, m["sh_g"])) * F.linear(mixed_m, m["sh_u"]), m["sh_d"])
        sh = torch.sigmoid(F.linear(mixed_m, m["sh_gate"])) * sh
        r_probs = F.softmax(F.linear(mixed_m, m["router"]), dim=-1, dtype=torch.float32)
        # The bf16 router linear yields exactly tied logits, and torch.topk breaks
        # ties in an implementation-defined order. A stable descending sort keeps
        # tied experts in id order (lowest id first), the engine's tie rule.
        tk_w, tk_i = torch.sort(r_probs, dim=-1, descending=True, stable=True)
        tk_w = tk_w[..., : cfg["num_experts_per_tok"]]
        tk_i = tk_i[..., : cfg["num_experts_per_tok"]]
        tk_w = (tk_w / tk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
        routed = torch.zeros_like(mixed_m)
        for t in range(T):
            for j in range(cfg["num_experts_per_tok"]):
                eid = int(tk_i[t, j])
                ew = tk_w[t, j]
                eg, eu, ed = m["experts"][eid]
                ey = F.linear(F.silu(F.linear(mixed_m[t], eg)) * F.linear(mixed_m[t], eu), ed)
                routed[t] = routed[t] + (ey * ew).to(torch.bfloat16)
        h = h + ((routed + sh).unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)

    final_h = hc_mix(weights["head"]["mixer"], h, False)
    return F.linear(final_h, weights["head"]["lm_head"]).float()


def export_tiny(out_dir: Path, ple_format: str = "bf16", experts_format: str = "bf16_st") -> None:
    """Create a deterministic tiny Qwen4-MoE export + reference.json for parity & wire tests."""
    torch.manual_seed(20261205)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "arch": "qwen4_moe",
        "num_layers": 8,
        "hidden_size": 64,
        "vocab_size": 256,
        "eos_token_ids": [254, 255],
        "max_position_embeddings": 1048576,
        "hc_count": 4,
        "hc_lowrank": 16,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "experts_format": experts_format,
        "ple_layer_id": 1,
        "ple_embed_dim": 64,
        "ple_conv_kernel_size": 4,
        "ple_conv_dilation": 3,
        "ngram_size": 3,
        "heads_per_ngram": 4,
        "has_ple": True,
    }
    H = cfg["hidden_size"]
    hc = cfg["hc_count"]
    W = hc * H

    def rbf16(*shape, scale=0.05):
        return (torch.randn(*shape, dtype=torch.float32) * scale).to(torch.bfloat16)

    def make_hc(use_inj=True):
        d = {
            "hc_norm": rbf16(W, scale=0.02),
            "down": rbf16(cfg["hc_lowrank"], W),
            "up": rbf16(W, cfg["hc_lowrank"]),
        }
        if use_inj:
            d["inject"] = rbf16(hc, W)
        return d

    weights = {
        "embed": rbf16(cfg["vocab_size"], H, scale=0.1),
        "ple": {
            "key_proj": rbf16(W, cfg["ple_embed_dim"]),
            "value_proj": rbf16(H, cfg["ple_embed_dim"]),
            "norm_key": rbf16(W, scale=0.02),
            "norm_query": rbf16(W, scale=0.02),
            "norm_conv": rbf16(W, scale=0.02),
            "conv1d": rbf16(W, cfg["ple_conv_kernel_size"], scale=0.1),
        },
        "layers": [],
        "head": {
            "mixer": make_hc(False),
            "lm_head": rbf16(cfg["vocab_size"], H, scale=0.05),
        },
    }

    # Tiny N-gram table: 8 total heads, head_dim = 8 (8*8 = 64 = ple_embed_dim), 64 rows/head = 512 rows
    total_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]  # 8
    ng_dim = cfg["ple_embed_dim"] // total_heads  # 8
    vsz = [64] * total_heads
    offs = [h * 64 for h in range(total_heads)]
    mult = [1000003, 2000003, 3000017]
    num_rows = sum(vsz)
    ngram_table = rbf16(num_rows, ng_dim, scale=0.08)

    for li in range(cfg["num_layers"]):
        if cfg["layer_types"][li] == "linear_attention":
            hk, dk = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
            hv, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
            qkv_dim = 2 * hk * dk + hv * dv
            attn = {
                "in_proj_qkv": rbf16(qkv_dim, H),
                "in_proj_z": rbf16(hv * dv, H),
                "in_proj_a": rbf16(hv, H),
                "in_proj_b": rbf16(hv, H),
                "conv1d": rbf16(qkv_dim, cfg["linear_conv_kernel_dim"], scale=0.1),
                "A_log": rbf16(hv, scale=0.2),
                "dt_bias": rbf16(hv, scale=0.1),
                "norm": (torch.ones(dv) + rbf16(dv, scale=0.05).float()).to(torch.bfloat16),
                "out_proj": rbf16(H, hv * dv),
            }
        else:
            hq, hkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
            idx_hq, idx_d = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
            attn = {
                "q_proj": rbf16(hq * 2 * d, H),
                "k_proj": rbf16(hkv * d, H),
                "v_proj": rbf16(hkv * d, H),
                "o_proj": rbf16(H, hq * d),
                "q_norm": rbf16(d, scale=0.02),
                "k_norm": rbf16(d, scale=0.02),
                "idx_qk_proj": rbf16((idx_hq + 1) * idx_d, H),
                "idx_q_norm": rbf16(idx_d, scale=0.02),
                "idx_k_norm": rbf16(idx_d, scale=0.02),
            }
        experts = [
            (
                rbf16(cfg["moe_intermediate_size"], H),
                rbf16(cfg["moe_intermediate_size"], H),
                rbf16(H, cfg["moe_intermediate_size"]),
            )
            for _ in range(cfg["num_experts"])
        ]
        weights["layers"].append(
            {
                "attn_hc": make_hc(True),
                "mlp_hc": make_hc(True),
                "attn": attn,
                "moe": {
                    "router": rbf16(cfg["num_experts"], H),
                    "sh_gate": rbf16(1, H),
                    "sh_g": rbf16(cfg["shared_expert_intermediate_size"], H),
                    "sh_u": rbf16(cfg["shared_expert_intermediate_size"], H),
                    "sh_d": rbf16(H, cfg["shared_expert_intermediate_size"]),
                    "experts": experts,
                },
            }
        )

    # Save manifest, embed, head, ple, shells, experts
    (out_dir / "manifest.json").write_text(json.dumps(cfg, indent=2))
    save_file({"embed.weight": weights["embed"]}, str(out_dir / "embed.safetensors"))
    save_file(
        {
            "hyper_connection_mixer.hc_norm.weight": weights["head"]["mixer"]["hc_norm"],
            "hyper_connection_mixer.input_mix_weight_down.weight": weights["head"]["mixer"]["down"],
            "hyper_connection_mixer.input_mix_weight_up.weight": weights["head"]["mixer"]["up"],
            "lm_head.weight": weights["head"]["lm_head"],
        },
        str(out_dir / "head.safetensors"),
    )

    ple_dir = out_dir / "ple"
    ple_dir.mkdir(exist_ok=True)
    save_file(
        {
            "key_proj.weight": weights["ple"]["key_proj"],
            "value_proj.weight": weights["ple"]["value_proj"],
            "norm_key.weight": weights["ple"]["norm_key"],
            "norm_query.weight": weights["ple"]["norm_query"],
            "norm_conv.weight": weights["ple"]["norm_conv"],
            "conv1d.weight": weights["ple"]["conv1d"],
        },
        str(ple_dir / "ple_meta.safetensors"),
    )

    # Write XE4NGR1 table and compute exact table that Rust will decode (so reference matches quantization format)
    fmt_code = {"bf16": 0, "int8": 1, "int4": 2}[ple_format]
    row_bytes = {0: ng_dim * 2, 1: ng_dim + 2, 2: ng_dim // 2 + 2}[fmt_code]
    hdr = pack_ngram_header(
        fmt_code, num_rows, ng_dim, row_bytes, cfg["eos_token_ids"][0], mult, vsz, offs
    )
    ng_f32 = ngram_table.float().numpy()
    with open(ple_dir / "ngram_table.bin", "wb") as f:
        f.write(hdr)
        if fmt_code == 0:
            f.write(ngram_table.view(torch.uint16).numpy().tobytes())
            eff_table = ngram_table
        elif fmt_code == 1:
            s = np.maximum(np.abs(ng_f32).max(axis=1, keepdims=True) / 127.0, 1e-12)
            s_bf = torch.from_numpy(s).to(torch.bfloat16)
            q = np.clip(np.round(ng_f32 / s_bf.float().numpy()), -127, 127).astype(np.int8)
            out_arr = np.empty((num_rows, ng_dim + 2), dtype=np.uint8)
            out_arr[:, :ng_dim] = q.view(np.uint8)
            out_arr[:, ng_dim:] = s_bf.view(torch.uint16).numpy().view(np.uint8).reshape(-1, 2)
            f.write(out_arr.tobytes())
            eff_table = (torch.from_numpy(q.astype(np.float32)) * s_bf.float()).to(torch.bfloat16)
        else:
            Hn = make_hadamard(ng_dim)
            xr = ng_f32 @ Hn
            s = np.maximum(np.abs(xr).max(axis=1, keepdims=True) / 7.0, 1e-12)
            s_bf = torch.from_numpy(s).to(torch.bfloat16)
            q = np.clip(np.round(xr / s_bf.float().numpy()), -7, 7).astype(np.int32)
            nib = (q + 8).astype(np.uint8)
            pk = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
            out_arr = np.empty((num_rows, ng_dim // 2 + 2), dtype=np.uint8)
            out_arr[:, : ng_dim // 2] = pk
            out_arr[:, ng_dim // 2 :] = s_bf.view(torch.uint16).numpy().view(np.uint8).reshape(-1, 2)
            f.write(out_arr.tobytes())
            rec = (q.astype(np.float32) * s_bf.float().numpy()) @ Hn
            eff_table = torch.from_numpy(rec).to(torch.bfloat16)

    shells_dir = out_dir / "shells"
    shells_dir.mkdir(exist_ok=True)
    for li, lw in enumerate(weights["layers"]):
        st = {
            "attn_hyper_connection.hc_norm.weight": lw["attn_hc"]["hc_norm"],
            "attn_hyper_connection.input_mix_weight_down.weight": lw["attn_hc"]["down"],
            "attn_hyper_connection.input_mix_weight_up.weight": lw["attn_hc"]["up"],
            "attn_hyper_connection.block_inject_weight.weight": lw["attn_hc"]["inject"],
            "mlp_hyper_connection.hc_norm.weight": lw["mlp_hc"]["hc_norm"],
            "mlp_hyper_connection.input_mix_weight_down.weight": lw["mlp_hc"]["down"],
            "mlp_hyper_connection.input_mix_weight_up.weight": lw["mlp_hc"]["up"],
            "mlp_hyper_connection.block_inject_weight.weight": lw["mlp_hc"]["inject"],
            "mlp.gate.weight": lw["moe"]["router"],
            "mlp.shared_expert_gate.weight": lw["moe"]["sh_gate"],
            "mlp.shared_expert.gate_proj.weight": lw["moe"]["sh_g"],
            "mlp.shared_expert.up_proj.weight": lw["moe"]["sh_u"],
            "mlp.shared_expert.down_proj.weight": lw["moe"]["sh_d"],
        }
        if cfg["layer_types"][li] == "linear_attention":
            g = lw["attn"]
            st.update(
                {
                    "linear_attn.in_proj_qkv.weight": g["in_proj_qkv"],
                    "linear_attn.in_proj_z.weight": g["in_proj_z"],
                    "linear_attn.in_proj_a.weight": g["in_proj_a"],
                    "linear_attn.in_proj_b.weight": g["in_proj_b"],
                    "linear_attn.conv1d.weight": g["conv1d"],
                    "linear_attn.A_log": g["A_log"],
                    "linear_attn.dt_bias": g["dt_bias"],
                    "linear_attn.norm.weight": g["norm"],
                    "linear_attn.out_proj.weight": g["out_proj"],
                }
            )
        else:
            s = lw["attn"]
            st.update(
                {
                    "self_attn.q_proj.weight": s["q_proj"],
                    "self_attn.k_proj.weight": s["k_proj"],
                    "self_attn.v_proj.weight": s["v_proj"],
                    "self_attn.o_proj.weight": s["o_proj"],
                    "self_attn.q_norm.weight": s["q_norm"],
                    "self_attn.k_norm.weight": s["k_norm"],
                    "self_attn.indexer.index_qk_proj.weight": s["idx_qk_proj"],
                    "self_attn.indexer.q_layernorm.weight": s["idx_q_norm"],
                    "self_attn.indexer.k_layernorm.weight": s["idx_k_norm"],
                }
            )
        save_file(st, str(shells_dir / f"layer_{li:02d}.safetensors"))

        exp_dir = out_dir / "experts" / f"layer_{li:02d}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        for eid, (eg, eu, ed) in enumerate(lw["moe"]["experts"]):
            if experts_format == "bf16_st":
                save_file(
                    {"gate_proj.weight": eg, "up_proj.weight": eu, "down_proj.weight": ed},
                    str(exp_dir / f"expert_{eid:03d}.safetensors"),
                )
            else:
                write_expert_bin(
                    eg.float().numpy(),
                    eu.float().numpy(),
                    ed.float().numpy(),
                    exp_dir / f"expert_{eid:03d}.bin",
                )

    # Generate reference tokens + logits for BOTH short (dense QSA) and long (sparse QSA indexer!) prompts
    short_prompt = [5, 17, 42, 254, 11, 99]
    long_prompt = [(i * 19 + 7) % 240 for i in range(26)]
    long_prompt[12] = 254  # mid-sequence EOS to exercise PLE segment reset too

    def greedy_gen(prompt: list[int], steps: int):
        seq = list(prompt)
        gen = []
        last_logits = None
        for _ in range(steps):
            lg = _ref_forward(cfg, weights, eff_table, mult, vsz, offs, seq)
            if last_logits is None:
                last_logits = lg[-1].tolist()
            nxt = int(lg[-1].argmax())
            gen.append(nxt)
            seq.append(nxt)
        return gen, last_logits

    short_gen, short_logits = greedy_gen(short_prompt, 6)
    long_gen, long_logits = greedy_gen(long_prompt, 4)

    ref = {
        "short_prompt": short_prompt,
        "short_gen": short_gen,
        "short_first_logits": short_logits,
        "long_prompt": long_prompt,
        "long_gen": long_gen,
        "long_first_logits": long_logits,
    }
    (out_dir / "reference.json").write_text(json.dumps(ref, indent=2))
    print(f"Wrote tiny Qwen4-MoE export to {out_dir} (ple={ple_format}, experts={experts_format})")


# ---------------------------------------------------------------------------
# Real Qwen4-35B-A3B HF checkpoint exporter
# ---------------------------------------------------------------------------
class _ShardPool:
    def __init__(self, root: Path, max_open: int = 4):
        self.root = root
        self.wmap = json.load(open(root / "model.safetensors.index.json"))["weight_map"]
        self.fhs: dict[str, object] = {}
        self.max_open = max_open

    def get(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self.fhs:
            if len(self.fhs) >= self.max_open:
                old = next(iter(self.fhs))
                self.fhs[old].__exit__(None, None, None)
                del self.fhs[old]
            fh = safe_open(str(self.root / fn), framework="pt", device="cpu")
            fh.__enter__()
            self.fhs[fn] = fh
        return self.fhs[fn].get_tensor(key)

    def close(self):
        for fh in self.fhs.values():
            fh.__exit__(None, None, None)
        self.fhs.clear()


def _export_ngram_table_from_hf(
    pool: _ShardPool, out_path: Path, ple_format: str, eos_id: int, ple_layer_id: int
):
    p = f"model.language_model.layers.{ple_layer_id}.ple.ple_embedding"
    mult = pool.get(f"{p}.layer_multipliers").tolist()
    vsz = pool.get(f"{p}.ngram_heads_vocab_sizes").tolist()
    offs = pool.get(f"{p}.ngram_heads_offsets").tolist()

    shard_prefix = f"{p}.ngram_embedding.shard_"
    shard_suffix = ".weight"
    shard_indices = sorted(
        int(k[len(shard_prefix) : -len(shard_suffix)])
        for k in pool.wmap
        if k.startswith(shard_prefix) and k.endswith(shard_suffix)
    )
    if not shard_indices:
        raise KeyError(f"no n-gram embedding shards found under prefix {shard_prefix}")
    n_shards = len(shard_indices)
    shapes = []
    for si in shard_indices:
        k = f"{shard_prefix}{si}{shard_suffix}"
        fn = pool.wmap[k]
        with safe_open(str(pool.root / fn), framework="pt", device="cpu") as fh:
            shapes.append(tuple(fh.get_slice(k).get_shape()))
    total_rows = sum(s[0] for s in shapes)
    head_dim = shapes[0][1]
    fmt_code = {"bf16": 0, "int8": 1, "int4": 2}[ple_format]
    row_bytes = {0: head_dim * 2, 1: head_dim + 2, 2: head_dim // 2 + 2}[fmt_code]
    hdr = pack_ngram_header(fmt_code, total_rows, head_dim, row_bytes, eos_id, mult, vsz, offs)
    Hn = make_hadamard(head_dim) if fmt_code == 2 else None

    t0 = time.time()
    with open(out_path, "wb") as f:
        f.write(hdr)
        for idx, si in enumerate(shard_indices):
            w = pool.get(f"{shard_prefix}{si}{shard_suffix}")
            if fmt_code == 0:
                f.write(w.view(torch.uint16).numpy().tobytes())
            elif fmt_code == 1:
                x = w.float().numpy()
                s = np.maximum(np.abs(x).max(axis=1, keepdims=True) / 127.0, 1e-12)
                s_u16 = _f32_to_bf16_u16(s)
                s_f = (s_u16.astype(np.uint32) << 16).view(np.float32)
                q = np.clip(np.round(x / s_f), -127, 127).astype(np.int8)
                arr = np.empty((x.shape[0], head_dim + 2), dtype=np.uint8)
                arr[:, :head_dim] = q.view(np.uint8)
                arr[:, head_dim:] = s_u16.view(np.uint8).reshape(-1, 2)
                f.write(arr.tobytes())
            else:
                x = w.float().numpy() @ Hn
                s = np.maximum(np.abs(x).max(axis=1, keepdims=True) / 7.0, 1e-12)
                s_u16 = _f32_to_bf16_u16(s)
                s_f = (s_u16.astype(np.uint32) << 16).view(np.float32)
                q = np.clip(np.round(x / s_f), -7, 7).astype(np.int32)
                nib = (q + 8).astype(np.uint8)
                pk = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
                arr = np.empty((x.shape[0], head_dim // 2 + 2), dtype=np.uint8)
                arr[:, : head_dim // 2] = pk
                arr[:, head_dim // 2 :] = s_u16.view(np.uint8).reshape(-1, 2)
                f.write(arr.tobytes())
            if (idx + 1) % 32 == 0 or idx == n_shards - 1:
                print(f"  ngram shard {idx+1:3d}/{n_shards} ({time.time()-t0:.1f}s)", flush=True)


def _tokenizer_src(model_dir: Path) -> Path:
    """Directory to copy tokenizer files from; tokenizer-compat/ wins when it has them.

    Rank 0 of the served model cannot start without tokenizer.json, so a checkpoint
    without one is an export error, not a silent skip. (--tiny goes through
    export_tiny and ships no tokenizer by design; this is only the --model path.)
    """
    compat = model_dir / "tokenizer-compat"
    for d in (compat, model_dir):
        if (d / "tokenizer.json").is_file():
            return compat if compat.is_dir() else model_dir
    raise FileNotFoundError(
        f"no tokenizer.json in {model_dir} or {compat}: the exported model's rank 0 "
        "needs it to load. Add the checkpoint's tokenizer.json and re-run the export."
    )


def export_hf_model(
    model_dir: Path,
    out_dir: Path,
    ple_format: str,
    experts_format: str,
    ngram_bin: Path | None,
    copy_ngram: bool,
    layer_range: tuple[int, int] | None,
    workers: int,
) -> None:
    t_start = time.time()
    # Fail before writing anything when the tokenizer is missing.
    tok_src = _tokenizer_src(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.load(open(model_dir / "config.json"))
    tc = raw_cfg.get("text_config", raw_cfg)
    gen_cfg_path = model_dir / "generation_config.json"
    eos_ids = [tc.get("eos_token_id", 248044)]
    if gen_cfg_path.exists():
        gc = json.load(open(gen_cfg_path))
        ge = gc.get("eos_token_id")
        if isinstance(ge, list):
            eos_ids = [int(x) for x in ge]
        elif isinstance(ge, int):
            eos_ids = [ge]
    # Keep 248044 as the PLE EOS sentinel if present; generation stops on any in eos_ids.
    ple_eos = int(tc.get("eos_token_id", 248044))

    num_layers = int(tc["num_hidden_layers"])
    lo, hi = layer_range if layer_range else (0, num_layers)
    if not (0 <= lo < hi <= num_layers):
        raise ValueError(
            f"--layers range [{lo}, {hi - 1}] out of bounds for num_hidden_layers={num_layers}"
        )
    if ngram_bin is not None and not ngram_bin.is_file():
        raise FileNotFoundError(f"--ngram-bin does not exist or is not a file: {ngram_bin}")
    ple_ids = tc.get("ple_layer_ids", [2])
    # HF config uses 1-based layer numbering (ple_layer_ids=[2] -> weights live at layers.1.ple)
    ple_layer_id = int(ple_ids[0]) - 1 if ple_ids else 1

    rope_params = tc.get("rope_parameters", {})
    manifest = {
        "arch": "qwen4_moe",
        "num_layers": num_layers,
        "hidden_size": int(tc["hidden_size"]),
        "vocab_size": int(tc["vocab_size"]),
        "eos_token_ids": eos_ids,
        "max_position_embeddings": int(tc.get("max_position_embeddings", 1048576)),
        "hc_count": int(tc.get("hc_count", 4)),
        "hc_lowrank": int(tc.get("hc_lowrank", 256)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "full_attention_interval": int(tc.get("full_attention_interval", 4)),
        "layer_types": list(tc["layer_types"]),
        "linear_num_key_heads": int(tc["linear_num_key_heads"]),
        "linear_key_head_dim": int(tc["linear_key_head_dim"]),
        "linear_num_value_heads": int(tc["linear_num_value_heads"]),
        "linear_value_head_dim": int(tc["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(tc.get("linear_conv_kernel_dim", 4)),
        "num_attention_heads": int(tc["num_attention_heads"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "partial_rotary_factor": float(
            rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
        ),
        "rope_theta": float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0))),
        "indexer_n_heads": int(tc["indexer_n_heads"]),
        "indexer_kv_heads": int(tc.get("indexer_kv_heads", 1)),
        "indexer_head_dim": int(tc["indexer_head_dim"]),
        "indexer_budget": int(tc["indexer_budget"]),
        "indexer_compress_ratio": int(tc.get("indexer_compress_ratio", 4)),
        "num_experts": int(tc["num_experts"]),
        "num_experts_per_tok": int(tc["num_experts_per_tok"]),
        "moe_intermediate_size": int(tc["moe_intermediate_size"]),
        "shared_expert_intermediate_size": int(tc["shared_expert_intermediate_size"]),
        "experts_format": experts_format,
        "ple_layer_id": ple_layer_id,
        "ple_embed_dim": int(tc.get("ple_embed_dim", 2048)),
        "ple_conv_kernel_size": int(tc.get("ple_conv_kernel_size", 4)),
        "ple_conv_dilation": 3,
        "ngram_size": int(tc.get("ngram_size", 3)),
        "heads_per_ngram": int(tc.get("heads_per_ngram", 8)),
        "has_ple": bool(ple_ids),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Copy tokenizer files (prefer tokenizer-compat/ which ships standard HF tokenizer.json + chat_template.jinja)
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = tok_src / fname
        if not src.exists():
            src = model_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    # The server reads its default temperature / top_p from this file.
    if gen_cfg_path.exists():
        shutil.copy2(gen_cfg_path, out_dir / "generation_config.json")

    pool = _ShardPool(model_dir, max_open=4)
    try:
        if lo == 0:
            print("Exporting embed.safetensors...", flush=True)
            save_file(
                {"embed.weight": pool.get("model.language_model.embed_tokens.weight")},
                str(out_dir / "embed.safetensors"),
            )
        if hi == num_layers:
            print("Exporting head.safetensors...", flush=True)
            save_file(
                {
                    "hyper_connection_mixer.hc_norm.weight": pool.get(
                        "model.language_model.hyper_connection_mixer.hc_norm.weight"
                    ),
                    "hyper_connection_mixer.input_mix_weight_down.weight": pool.get(
                        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
                    ),
                    "hyper_connection_mixer.input_mix_weight_up.weight": pool.get(
                        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
                    ),
                    "lm_head.weight": pool.get("lm_head.weight"),
                },
                str(out_dir / "head.safetensors"),
            )
        if manifest["has_ple"] and lo <= ple_layer_id < hi:
            ple_dir = out_dir / "ple"
            ple_dir.mkdir(exist_ok=True)
            print("Exporting ple/ple_meta.safetensors...", flush=True)
            pp = f"model.language_model.layers.{ple_layer_id}.ple"
            save_file(
                {
                    "key_proj.weight": pool.get(f"{pp}.key_proj.weight"),
                    "value_proj.weight": pool.get(f"{pp}.value_proj.weight"),
                    "norm_key.weight": pool.get(f"{pp}.norm_key.weight"),
                    "norm_query.weight": pool.get(f"{pp}.norm_query.weight"),
                    "norm_conv.weight": pool.get(f"{pp}.norm_conv.weight"),
                    "conv1d.weight": pool.get(f"{pp}.conv1d.weight").squeeze(1).contiguous(),
                },
                str(ple_dir / "ple_meta.safetensors"),
            )
            dst_ng = ple_dir / "ngram_table.bin"
            if ngram_bin is not None:
                if dst_ng.exists() or dst_ng.is_symlink():
                    dst_ng.unlink()
                if copy_ngram:
                    shutil.copy2(ngram_bin, dst_ng)
                else:
                    try:
                        os.link(ngram_bin, dst_ng)
                    except OSError:
                        os.symlink(ngram_bin.resolve(), dst_ng)
                print(f"Linked pre-exported n-gram table -> {dst_ng}", flush=True)
            else:
                print(f"Exporting ple/ngram_table.bin ({ple_format})...", flush=True)
                _export_ngram_table_from_hf(pool, dst_ng, ple_format, ple_eos, ple_layer_id)

        shells_dir = out_dir / "shells"
        shells_dir.mkdir(exist_ok=True)
        inter = manifest["moe_intermediate_size"]
        n_exp = manifest["num_experts"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for li in range(lo, hi):
                tl = time.time()
                lp = f"model.language_model.layers.{li}"
                st = {
                    "attn_hyper_connection.hc_norm.weight": pool.get(f"{lp}.attn_hyper_connection.hc_norm.weight"),
                    "attn_hyper_connection.input_mix_weight_down.weight": pool.get(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
                    "attn_hyper_connection.input_mix_weight_up.weight": pool.get(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
                    "attn_hyper_connection.block_inject_weight.weight": pool.get(f"{lp}.attn_hyper_connection.block_inject_weight.weight"),
                    "mlp_hyper_connection.hc_norm.weight": pool.get(f"{lp}.mlp_hyper_connection.hc_norm.weight"),
                    "mlp_hyper_connection.input_mix_weight_down.weight": pool.get(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
                    "mlp_hyper_connection.input_mix_weight_up.weight": pool.get(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
                    "mlp_hyper_connection.block_inject_weight.weight": pool.get(f"{lp}.mlp_hyper_connection.block_inject_weight.weight"),
                    "mlp.gate.weight": pool.get(f"{lp}.mlp.gate.weight"),
                    "mlp.shared_expert_gate.weight": pool.get(f"{lp}.mlp.shared_expert_gate.weight"),
                    "mlp.shared_expert.gate_proj.weight": pool.get(f"{lp}.mlp.shared_expert.gate_proj.weight"),
                    "mlp.shared_expert.up_proj.weight": pool.get(f"{lp}.mlp.shared_expert.up_proj.weight"),
                    "mlp.shared_expert.down_proj.weight": pool.get(f"{lp}.mlp.shared_expert.down_proj.weight"),
                }
                if manifest["layer_types"][li] == "linear_attention":
                    st.update(
                        {
                            "linear_attn.in_proj_qkv.weight": pool.get(f"{lp}.linear_attn.in_proj_qkv.weight"),
                            "linear_attn.in_proj_z.weight": pool.get(f"{lp}.linear_attn.in_proj_z.weight"),
                            "linear_attn.in_proj_a.weight": pool.get(f"{lp}.linear_attn.in_proj_a.weight"),
                            "linear_attn.in_proj_b.weight": pool.get(f"{lp}.linear_attn.in_proj_b.weight"),
                            "linear_attn.conv1d.weight": pool.get(f"{lp}.linear_attn.conv1d.weight").squeeze(1).contiguous(),
                            "linear_attn.A_log": pool.get(f"{lp}.linear_attn.A_log"),
                            "linear_attn.dt_bias": pool.get(f"{lp}.linear_attn.dt_bias"),
                            "linear_attn.norm.weight": pool.get(f"{lp}.linear_attn.norm.weight"),
                            "linear_attn.out_proj.weight": pool.get(f"{lp}.linear_attn.out_proj.weight"),
                        }
                    )
                else:
                    st.update(
                        {
                            "self_attn.q_proj.weight": pool.get(f"{lp}.self_attn.q_proj.weight"),
                            "self_attn.k_proj.weight": pool.get(f"{lp}.self_attn.k_proj.weight"),
                            "self_attn.v_proj.weight": pool.get(f"{lp}.self_attn.v_proj.weight"),
                            "self_attn.o_proj.weight": pool.get(f"{lp}.self_attn.o_proj.weight"),
                            "self_attn.q_norm.weight": pool.get(f"{lp}.self_attn.q_norm.weight"),
                            "self_attn.k_norm.weight": pool.get(f"{lp}.self_attn.k_norm.weight"),
                            "self_attn.indexer.index_qk_proj.weight": pool.get(f"{lp}.self_attn.indexer.index_qk_proj.weight"),
                            "self_attn.indexer.q_layernorm.weight": pool.get(f"{lp}.self_attn.indexer.q_layernorm.weight"),
                            "self_attn.indexer.k_layernorm.weight": pool.get(f"{lp}.self_attn.indexer.k_layernorm.weight"),
                        }
                    )
                save_file(st, str(shells_dir / f"layer_{li:02d}.safetensors"))

                gu_t = pool.get(f"{lp}.mlp.experts.gate_up_proj")  # [256, 2*inter, H]
                dn_t = pool.get(f"{lp}.mlp.experts.down_proj")     # [256, H, inter]
                exp_dir = out_dir / "experts" / f"layer_{li:02d}"
                exp_dir.mkdir(parents=True, exist_ok=True)

                if experts_format == "bf16_st":
                    for eid in range(n_exp):
                        save_file(
                            {
                                "gate_proj.weight": gu_t[eid, :inter, :].to(torch.bfloat16).contiguous(),
                                "up_proj.weight": gu_t[eid, inter:, :].to(torch.bfloat16).contiguous(),
                                "down_proj.weight": dn_t[eid].to(torch.bfloat16).contiguous(),
                            },
                            str(exp_dir / f"expert_{eid:03d}.safetensors"),
                        )
                    del gu_t, dn_t
                else:
                    gu_all = gu_t.float().numpy()
                    dn_all = dn_t.float().numpy()
                    del gu_t, dn_t

                    def _pack_one(eid: int):
                        write_expert_bin(
                            gu_all[eid, :inter, :],
                            gu_all[eid, inter:, :],
                            dn_all[eid],
                            exp_dir / f"expert_{eid:03d}.bin",
                        )

                    list(ex.map(_pack_one, range(n_exp)))
                    del gu_all, dn_all
                print(
                    f"  layer {li:02d}/{num_layers-1} ({manifest['layer_types'][li][:6]}) "
                    f"done in {time.time()-tl:.1f}s (total {time.time()-t_start:.1f}s)",
                    flush=True,
                )
    finally:
        pool.close()
    print(f"Export complete in {time.time()-t_start:.1f}s -> {out_dir}", flush=True)


def _read_safetensors_bf16_f32(path: Path, tensor_name: str) -> np.ndarray:
    """Minimal pure-Python safetensors BF16/F32 reader (no PyTorch dependency)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[tensor_name]
        start, end = meta["data_offsets"]
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    dtype = meta["dtype"]
    shape = meta["shape"]
    if dtype == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, np.float32).reshape(shape).copy()
    raise ValueError(f"{path}:{tensor_name}: expected BF16 or F32, got {dtype}")


def export_ov_head(export_dir: Path, weights: str = "int8") -> Path:
    """Export `<export_dir>/head.safetensors` `lm_head.weight` as a compressed-FC
    OpenVINO IR at `<export_dir>/head_ov/openvino_model.{xml,bin}` for iGPU/NPU
    offload (`CASCADIA_QWEN4_OV_HEAD=1`).

    Uses per-row symmetric `int8` (`u8` + `f16` scale, ~485 MiB for 248k x 2048;
    `cos = 0.99996` vs BF16 and saturates iGPU bandwidth at ~5.8 ms on Arc 140T)
    or `f16` (~970 MiB, `cos = 1.00000`)."""
    import openvino as ov
    from openvino import Model, PartialShape, Type
    from openvino import opset15 as ops

    head_st = export_dir / "head.safetensors"
    if not head_st.is_file():
        raise FileNotFoundError(f"missing {head_st}; export the model first")
    t0 = time.time()
    w = _read_safetensors_bf16_f32(head_st, "lm_head.weight")
    vocab, hidden = w.shape

    if weights == "f16":
        w_node = ops.convert(ops.constant(w.astype(np.float16)), Type.f32)
    elif weights == "int8":
        mx = np.abs(w).max(-1)
        s_f16 = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float16)
        s = s_f16.astype(np.float32)
        q = (np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int16) + 128).astype(np.uint8)
        wc = ops.constant(q)
        zp = ops.constant(np.full((vocab, 1), 128, np.uint8))
        x_w = ops.subtract(ops.convert(wc, Type.f16), ops.convert(zp, Type.f16))
        x_w = ops.multiply(x_w, ops.constant(s_f16.reshape(vocab, 1)))
        w_node = ops.convert(x_w, Type.f32)
    else:
        raise ValueError(f"unsupported --ov-head-weights {weights!r} (expected 'int8' or 'f16')")

    x_in = ops.parameter(PartialShape([1, -1, hidden]), Type.f32, name="x")
    x_in.get_output_tensor(0).set_names({"x"})
    logits = ops.matmul(x_in, w_node, False, True)
    logits.get_output_tensor(0).set_names({"logits"})
    model = Model([logits], [x_in], "qwen4_head")

    dst = export_dir / "head_ov"
    dst.mkdir(parents=True, exist_ok=True)
    xml_path = dst / "openvino_model.xml"
    ov.save_model(model, str(xml_path), compress_to_fp16=False)
    print(
        f"Exported OpenVINO head ({weights}, [{vocab}, {hidden}]) -> {xml_path} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return xml_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Qwen4-MoE (Qwen4-35B-A3B) for Cascadia sparse-moe")
    ap.add_argument("--tiny", action="store_true", help="Generate synthetic tiny model + reference.json")
    ap.add_argument("--model", type=Path, help="Local HF Qwen4-35B-A3B directory")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--ple-format", choices=["bf16", "int8", "int4"], default="int4")
    ap.add_argument("--experts-format", choices=["int4_bin", "bf16_st"], default="int4_bin")
    ap.add_argument("--ngram-bin", type=Path, default=None, help="Reuse existing XE4NGR1 ngram_*.bin")
    ap.add_argument("--copy-ngram", action="store_true", help="Copy --ngram-bin instead of hardlink/symlink")
    ap.add_argument("--layers", type=str, default=None, help="Optional inclusive range lo-hi (e.g. 0-19)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel threads for int4 expert packing")
    ap.add_argument(
        "--ov-head",
        action="store_true",
        help="Also emit <out>/head_ov/openvino_model.{xml,bin} for iGPU/NPU lm_head offload (works standalone on an existing --out dir)",
    )
    ap.add_argument(
        "--ov-head-weights",
        choices=["int8", "f16"],
        default="int8",
        help="Weight precision for --ov-head OpenVINO IR (default: int8; per-row symmetric u8 is exact and saturates iGPU bandwidth)",
    )
    args = ap.parse_args()

    if args.tiny:
        if torch is None:
            ap.error("--tiny requires torch and safetensors")
        export_tiny(args.out, ple_format=args.ple_format, experts_format=args.experts_format)
        if args.ov_head:
            export_ov_head(args.out, weights=args.ov_head_weights)
        return
    if not args.model:
        if args.ov_head:
            export_ov_head(args.out, weights=args.ov_head_weights)
            return
        ap.error("provide --tiny, --model <hf-dir>, or --ov-head on an existing --out dir")
    if torch is None:
        ap.error("--model export requires torch and safetensors")
    lr = None
    if args.layers:
        parts = args.layers.split("-")
        if len(parts) != 2:
            ap.error(f"--layers must be lo-hi (e.g. 0-19), got {args.layers!r}")
        a, b = int(parts[0]), int(parts[1])
        if a < 0 or b < a:
            ap.error(f"--layers range {a}-{b} is invalid (require 0 <= lo <= hi)")
        lr = (a, b + 1)
    export_hf_model(
        args.model,
        args.out,
        args.ple_format,
        args.experts_format,
        args.ngram_bin,
        args.copy_ngram,
        lr,
        args.workers,
    )
    if args.ov_head:
        export_ov_head(args.out, weights=args.ov_head_weights)


if __name__ == "__main__":
    main()
