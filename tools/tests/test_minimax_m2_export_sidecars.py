"""export_minimax_m2.py --model must copy the checkpoint's side files.

Run from the repo root with:

    python -m pytest tools/tests/test_minimax_m2_export_sidecars.py -v

Every graph and expert is already in the output dir, so the export resumes past
all of them and reads no weights. torch, openvino and transformers are stubbed:
the script imports them, but this path computes nothing with them.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[1] / "export_minimax_m2.py"


def _load_exporter(monkeypatch, hf_config):
    torch, openvino, transformers = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
    torch.nn.Module = type("Module", (), {})
    transformers.AutoConfig.from_pretrained.return_value = hf_config
    for name, stub in {
        "torch": torch,
        "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional,
        "openvino": openvino,
        "nncf": mock.MagicMock(),
        "transformers": transformers,
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    spec = importlib.util.spec_from_file_location("export_minimax_m2_stubbed", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generation_config_is_copied(tmp_path, monkeypatch):
    hf_config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        partial_rotary_factor=0.5,
        rope_theta=1e4,
        num_hidden_layers=1,
        num_local_experts=1,
        num_experts_per_tok=1,
        intermediate_size=8,
        rms_norm_eps=1e-6,
        vocab_size=16,
    )
    exporter = _load_exporter(monkeypatch, hf_config)

    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (model_dir / "tokenizer.json").write_text("{}")
    gen_cfg = '{"eos_token_id": 7, "temperature": 1.0, "top_p": 0.95}'
    (model_dir / "generation_config.json").write_text(gen_cfg)

    out_dir = tmp_path / "out"
    for part in ("layer0", "head", "shells/layer_00", "experts/layer_00/expert_000"):
        (out_dir / part).mkdir(parents=True)
        (out_dir / part / "openvino_model.xml").write_text("done")

    monkeypatch.setattr(
        sys, "argv", [str(_SCRIPT), "--model", str(model_dir), "--out", str(out_dir)]
    )
    exporter.main()

    assert json.loads((out_dir / "manifest.json").read_text())["eos_token_ids"] == [7]
    assert (out_dir / "tokenizer.json").read_text() == "{}"
    # The server reads its default temperature / top_p from this file.
    assert (out_dir / "generation_config.json").read_text() == gen_cfg
