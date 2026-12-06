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
