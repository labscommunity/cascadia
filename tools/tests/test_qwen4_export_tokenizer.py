"""export_qwen4.py --model must fail when the checkpoint has no tokenizer.json.

Run from the repo root with:

    python -m pytest tools/tests/test_qwen4_export_tokenizer.py -v

It used to skip the copy silently, and rank 0 then failed at load. The check
runs before any weights are read, so no torch or real checkpoint is needed.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_TOOLS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import export_qwen4  # noqa: E402


def _export(model_dir, out_dir):
    export_qwen4.export_hf_model(
        model_dir,
        out_dir,
        ple_format="int4",
        experts_format="int4_bin",
        ngram_bin=None,
        copy_ngram=False,
        layer_range=None,
        workers=1,
    )


def test_missing_tokenizer_json_fails_before_writing(tmp_path):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    (model_dir / "tokenizer_config.json").write_text("{}")
    out_dir = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        _export(model_dir, out_dir)
    assert not out_dir.exists()


@pytest.mark.parametrize("where", [".", "tokenizer-compat"])
def test_tokenizer_src_finds_tokenizer_json(tmp_path, where):
    (tmp_path / where).mkdir(exist_ok=True)
    (tmp_path / where / "tokenizer.json").write_text("{}")
    expected = tmp_path / "tokenizer-compat" if where != "." else tmp_path
    assert export_qwen4._tokenizer_src(tmp_path) == expected


def test_generation_config_is_copied_from_the_model_dir(tmp_path, monkeypatch):
    # The server reads its default temperature / top_p from the export's file.
    model_dir = tmp_path / "ckpt"
    compat = model_dir / "tokenizer-compat"
    compat.mkdir(parents=True)
    sizes = dict.fromkeys(
        (
            "hidden_size vocab_size linear_num_key_heads linear_key_head_dim "
            "linear_num_value_heads linear_value_head_dim num_attention_heads "
            "num_key_value_heads head_dim indexer_n_heads indexer_head_dim indexer_budget "
            "num_experts num_experts_per_tok moe_intermediate_size "
            "shared_expert_intermediate_size"
        ).split(),
        1,
    )
    (model_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 1, "layer_types": ["linear_attention"], **sizes})
    )
    (compat / "tokenizer.json").write_text("{}")
    (compat / "generation_config.json").write_text('{"temperature": 0.1}')
    gen_cfg = '{"eos_token_id": [7, 8], "temperature": 0.6, "top_p": 0.95}'
    (model_dir / "generation_config.json").write_text(gen_cfg)

    class ReachedWeights(Exception):
        pass

    def no_weights(*_args, **_kwargs):
        raise ReachedWeights

    # The side files are written before the first weight is read; stop there.
    monkeypatch.setattr(export_qwen4, "_ShardPool", no_weights)
    out_dir = tmp_path / "out"
    with pytest.raises(ReachedWeights):
        _export(model_dir, out_dir)
    assert json.loads((out_dir / "manifest.json").read_text())["eos_token_ids"] == [7, 8]
    assert (out_dir / "generation_config.json").read_text() == gen_cfg
