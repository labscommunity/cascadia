"""Unit tests for the Qwen3.5-family surgery exporter's shape helpers.

Run from the repo root with:

    python -m pytest tools/tests/test_qwen35_surgery.py -v

`export_qwen36_moe.py` imports openvino lazily inside the functions that
touch IRs, so the pure helpers under test here (config → ModelSpec, the
layer-type-sequenced state-variable ids, stage ranges) need only numpy.
They pin the invariants the 27B dense export relies on: hidden / layer
count come from config.json, and the `past.{conv,ssm}.N` / `past.{key,
value}.N` numbering walks `layer_types` rather than a 40-layer constant.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_SURGERY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "qwen36_surgery")
)
if _SURGERY_DIR not in sys.path:
    sys.path.insert(0, _SURGERY_DIR)

pytest.importorskip("numpy")
import export_qwen36_moe as sx  # noqa: E402


def _layer_types(n, interval=4):
    return [sx.FULL if (i + 1) % interval == 0 else sx.LINEAR for i in range(n)]


def _qwen38_cfg():
    """Shape of Qwen/Qwen3.8-27B's config.json (outer VLM wrapper)."""
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "layer_types": _layer_types(64),
            "full_attention_interval": 4,
            "vocab_size": 248320,
        },
    }


def _qwen36_cfg():
    return {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "layer_types": _layer_types(40),
            "vocab_size": 248320,
        },
    }


# ---------------------------------------------------------------------------
# spec_from_config / read_model_spec
# ---------------------------------------------------------------------------


def test_spec_reads_dense_qwen38_from_nested_text_config():
    spec = sx.spec_from_config(_qwen38_cfg())
    assert spec.model_type == "qwen3_5"
    assert spec.family == "qwen3_5"
    assert (spec.hidden, spec.num_layers, spec.vocab) == (5120, 64, 248320)
    assert spec.layer_types.count(sx.FULL) == 16
    assert spec.layer_types.count(sx.LINEAR) == 48


def test_spec_reads_qwen36_moe():
    spec = sx.spec_from_config(_qwen36_cfg())
    assert spec.model_type == "qwen3_5_moe"
    assert (spec.hidden, spec.num_layers) == (2048, 40)


def test_spec_synthesises_layer_types_from_interval():
    cfg = _qwen38_cfg()
    del cfg["text_config"]["layer_types"]
    spec = sx.spec_from_config(cfg)
    assert spec.layer_types == _layer_types(64)


@pytest.mark.parametrize("n", [63, 65])
def test_spec_rejects_layer_types_of_the_wrong_length(n):
    """Present-but-mismatched is a corrupt config, not a missing one: the
    state-variable ids walk layer_types, so synthesising over it silently
    would cut the wrong layers."""
    cfg = _qwen38_cfg()
    cfg["text_config"]["layer_types"] = _layer_types(n)
    with pytest.raises(ValueError, match=f"{n} entries.*num_hidden_layers is 64"):
        sx.spec_from_config(cfg)


def test_spec_rejects_non_list_layer_types():
    cfg = _qwen38_cfg()
    cfg["text_config"]["layer_types"] = "full_attention"
    with pytest.raises(ValueError, match="layer_types is str"):
        sx.spec_from_config(cfg)


def test_spec_bare_text_config_strips_text_suffix():
    cfg = _qwen38_cfg()["text_config"]
    spec = sx.spec_from_config(cfg)
    assert spec.model_type == "qwen3_5"
    assert spec.hidden == 5120


def test_spec_takes_arch_from_the_inner_type_when_the_wrapper_is_foreign():
    """A fine-tune can carry its own outer model_type over a qwen3_5 text
    config. The engine requires a `qwen3_5*` arch, so the manifest must
    record the model_type that matched the family, not the wrapper's —
    otherwise the tree exports cleanly and then fails to load."""
    cfg = _qwen38_cfg()
    cfg["model_type"] = "qwopus_vl"
    spec = sx.spec_from_config(cfg)
    assert spec.model_type == "qwen3_5"
    assert spec.family == "qwen3_5"
    assert spec.hidden == 5120


@pytest.mark.parametrize("mt", ["llama", "qwen3", "qwen3_moe", "gemma4"])
def test_spec_rejects_non_family(mt):
    with pytest.raises(ValueError, match="qwen3_5"):
        sx.spec_from_config({"model_type": mt, "hidden_size": 8, "num_hidden_layers": 4})


def test_spec_rejects_unknown_layer_type():
    cfg = _qwen38_cfg()
    cfg["text_config"]["layer_types"][0] = "sliding_attention"
    with pytest.raises(ValueError, match="layer_types"):
        sx.spec_from_config(cfg)


def test_read_model_spec_from_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_qwen38_cfg()))
    spec = sx.read_model_spec(str(tmp_path))
    assert spec.hidden == 5120


def test_read_model_spec_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.json"):
        sx.read_model_spec(str(tmp_path))


# ---------------------------------------------------------------------------
# layer_state_vids — numbered by layer-type sequence
# ---------------------------------------------------------------------------


def test_state_vids_walk_layer_types_on_64_layers():
    lt = _layer_types(64)
    assert sx.layer_state_vids(lt, 0) == ["past.conv.0cache", "past.ssm.0cache"]
    assert sx.layer_state_vids(lt, 3) == ["past.key.0cache", "past.value.0cache"]
    assert sx.layer_state_vids(lt, 4) == ["past.conv.3cache", "past.ssm.3cache"]
    assert sx.layer_state_vids(lt, 62) == ["past.conv.47cache", "past.ssm.47cache"]
    assert sx.layer_state_vids(lt, 63) == ["past.key.15cache", "past.value.15cache"]


def test_state_vids_match_legacy_40_layer_formula():
    """The 35B exporter derived ids arithmetically from the 3:1 interval;
    the layer_types walk must reproduce it exactly (regression)."""
    lt = _layer_types(40)
    for g in range(40):
        if (g + 1) % 4 == 0:
            k = g // 4
            want = [f"past.key.{k}cache", f"past.value.{k}cache"]
        else:
            m = g - (g + 1) // 4
            want = [f"past.conv.{m}cache", f"past.ssm.{m}cache"]
        assert sx.layer_state_vids(lt, g) == want, g


def test_state_vids_cover_every_index_once():
    lt = _layer_types(64)
    seen = [v for g in range(64) for v in sx.layer_state_vids(lt, g)]
    assert len(seen) == len(set(seen)) == 128


# ---------------------------------------------------------------------------
# stage_ranges / check_stage_ranges
# ---------------------------------------------------------------------------


def test_stage_ranges_even_split():
    assert sx.stage_ranges(64, 2) == [(0, 31), (32, 63)]
    assert sx.stage_ranges(40, 2) == [(0, 19), (20, 39)]
    assert sx.stage_ranges(64, 1) == [(0, 63)]


def test_stage_ranges_remainder_goes_to_last_stage():
    assert sx.stage_ranges(64, 3) == [(0, 20), (21, 41), (42, 63)]


def test_stage_ranges_rejects_bad_total():
    with pytest.raises(ValueError):
        sx.stage_ranges(64, 0)
    with pytest.raises(ValueError):
        sx.stage_ranges(64, 65)


def test_stage_ranges_layer_split_is_half_open():
    assert sx.stage_ranges(64, 2, "48") == [(0, 47), (48, 63)]
    assert sx.stage_ranges(64, 3, " 16, 40 ") == [(0, 15), (16, 39), (40, 63)]
    assert sx.stage_ranges(64, 4, "40,48,56") == [
        (0, 39), (40, 47), (48, 55), (56, 63)
    ]


def test_stage_ranges_layer_split_rejects_wrong_count():
    with pytest.raises(ValueError, match="needs 1 boundaries, got 2"):
        sx.stage_ranges(64, 2, "16,48")
    with pytest.raises(ValueError, match="needs 0 boundaries, got 1"):
        sx.stage_ranges(64, 1, "48")


def test_stage_ranges_empty_layer_split_is_not_uniform():
    with pytest.raises(ValueError, match="--layer-split needs 1 boundaries, got 0"):
        sx.stage_ranges(64, 2, "")


@pytest.mark.parametrize(
    "split", ["0", "64", "70", "-8", "48,40", "32,32", "4x"]
)
def test_stage_ranges_layer_split_rejects_invalid_boundaries(split):
    total = len(split.split(",")) + 1
    with pytest.raises(ValueError, match="--layer-split"):
        sx.stage_ranges(64, total, split)


def test_check_stage_ranges_rejects_a_layer_split_without_attention():
    # Full attention sits at layers 3, 7, ..., 63: a stage of layer 0 alone
    # (or of layer 61 alone) owns none.
    spec = sx.spec_from_config(_qwen38_cfg())
    sx.check_stage_ranges(spec, sx.stage_ranges(64, 2, "48"))
    with pytest.raises(ValueError, match="stage0 .* owns no full_attention"):
        sx.check_stage_ranges(spec, sx.stage_ranges(64, 2, "1"))
    with pytest.raises(ValueError, match="stage1 .* owns no full_attention"):
        sx.check_stage_ranges(spec, sx.stage_ranges(64, 3, "61,62"))


def test_check_stage_ranges_requires_an_attention_layer_per_stage():
    spec = sx.spec_from_config(_qwen38_cfg())
    sx.check_stage_ranges(spec, sx.stage_ranges(64, 16))  # one attn layer each
    with pytest.raises(ValueError, match="full_attention"):
        sx.check_stage_ranges(spec, sx.stage_ranges(64, 32))  # 2-layer stages


# ---------------------------------------------------------------------------
# build_manifest — the key names are the contract with the engine
# ---------------------------------------------------------------------------


def test_manifest_pins_the_keys_the_engine_reads():
    """`Manifest::parse` (crates/cascadia-engine-openvino/src/qwen36.rs)
    defaults hidden_size to the Qwen3.6-era 2048 and last_logits_only to
    false when they are absent, so a renamed key here serves a mis-shaped
    tree instead of failing."""
    m = sx.build_manifest(sx.spec_from_config(_qwen38_cfg()), "Qwen3.8-27B-int4-ov")
    assert set(m) == {
        "arch", "family", "hidden_size", "num_layers", "layer_types",
        "source", "last_logits_only", "stages",
    }
    assert m["arch"] == "qwen3_5"
    assert m["family"] == "qwen3_5"
    assert m["hidden_size"] == 5120
    assert m["num_layers"] == 64
    assert m["layer_types"] == _layer_types(64)
    assert m["source"] == "Qwen3.8-27B-int4-ov"
    assert m["last_logits_only"] is True
    assert "final_hidden_output" not in m  # written only when true: chat manifests match main byte for byte
    assert m["stages"] == []


def test_manifest_records_the_moe_arch_for_qwen36():
    m = sx.build_manifest(sx.spec_from_config(_qwen36_cfg()), "Qwen3.6-35B-A3B-int4-ov")
    assert (m["arch"], m["family"], m["hidden_size"]) == ("qwen3_5_moe", "qwen3_5", 2048)


def test_manifest_is_json_serialisable():
    m = sx.build_manifest(sx.spec_from_config(_qwen38_cfg()), "src")
    assert json.loads(json.dumps(m)) == m


def test_aux_files_carry_the_video_processor_settings_with_the_vision_irs():
    """The published Qwen3.6 export keeps its video budget only in
    processor_config.json (`video_processor`); without it rank 0 sizes video
    frames with the image processor's budget."""
    with_vision = sx.aux_files(True)
    for f in sx.VISION_FILES + ["preprocessor_config.json",
                                "video_preprocessor_config.json", "processor_config.json"]:
        assert f in with_vision
    text_only = sx.aux_files(False)
    assert "processor_config.json" not in text_only
    assert not set(sx.VISION_FILES) & set(text_only)
    assert "openvino_text_embeddings_model.xml" in text_only


# ---------------------------------------------------------------------------
# validate_verdict — the gate that decides whether a tree may be served
# ---------------------------------------------------------------------------


def test_validate_verdict_accepts_a_passing_run():
    # top-1 match, full top-5 overlap, drift well inside the band, 8/8 greedy
    assert sx.validate_verdict(True, 5, 1e-1, 20.0, 8)
    # the loosest run still accepted: 4/5 overlap, 6/8 greedy
    assert sx.validate_verdict(True, 4, 9.0, 20.0, 6)


@pytest.mark.parametrize(
    "top1,overlap,d,n,m",
    [
        (False, 5, 1e-1, 20.0, 8),  # top-1 differs: greedy decode diverges
        (True, 3, 1e-1, 20.0, 8),  # top-5 overlap below 4/5
        (True, 5, 11.0, 20.0, 8),  # raw drift past half the logit scale
        (True, 5, 1e-1, 20.0, 5),  # only 5/8 greedy tokens agree
    ],
)
def test_validate_verdict_rejects_a_failing_run(top1, overlap, d, n, m):
    assert not sx.validate_verdict(top1, overlap, d, n, m)
