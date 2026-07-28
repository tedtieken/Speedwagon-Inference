"""Qwen3.5 shared-expert count derivation from the pinned b9867 tensor contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gguf import GGUFReader
from gguf.constants import Keys

from ff.inspect import inspect_source
from ff.split import FFSplitError, split, verify_manifest
from ff.split.classify import classify_source
from ff.split.gguf_io import read_kvs, read_tensor_infos

from _split_helpers import build_gguf


_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "qwen35moe_shared_inventory.json"
_FIXTURE = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
_COMPACT = _FIXTURE["compact_projection"]


def _source(tmp_path, **mutations):
    kwargs = {
        "arch": "qwen35moe",
        "n_layers": _COMPACT["n_layers"],
        "hidden": _COMPACT["hidden"],
        "n_ff": _COMPACT["n_ff"],
        "n_experts": _COMPACT["n_experts"],
        "top_k": _COMPACT["top_k"],
        "seed": _COMPACT["seed"],
        "shared_experts": True,
        "shared_ff": _COMPACT["n_ff"],
    }
    kwargs.update(mutations)
    return build_gguf(tmp_path / "source.gguf", **kwargs)


def _classify(source, declared=None):
    return classify_source(
        GGUFReader(source), "qwen35moe", _COMPACT["n_layers"],
        _COMPACT["n_experts"], declared)


def test_captured_qwen35_inventory_is_compact_exact_and_source_bound():
    capture = _FIXTURE["capture"]
    metadata = _FIXTURE["source_metadata"]
    contract = _FIXTURE["shared_contract"]
    assert capture == {
        "model": "Qwen3.5-35B-A3B-Q4_K_M",
        "source_sha256": "ac15eef4c742ff7700cba697238b25832087b67578f213d5ea24c9e3a6dc4457",
        "splitter_commit": "9a6130427691f8d5e5adbb3cff98aa14dc96d0db",
        "upstream_pin": "152d337fadb93c2a099653c4072d5512c92c5bfd",
    }
    assert metadata["general.architecture"] == "qwen35moe"
    assert len(metadata) == 38
    assert "qwen35moe.expert_shared_count" not in metadata
    first, last = contract["applicable_layer_range"]
    expanded = [
        row["template"].format(layer=layer)
        for layer in range(first, last + 1)
        for row in contract["tensors_per_layer"]
    ]
    assert len(expanded) == len(set(expanded)) == contract["tensor_count"] == 160
    assert sum(contract["ggml_type_counts"].values()) == contract["tensor_count"]
    assert contract["ggml_type_counts"] == {"F32": 40, "Q8_0": 60, "Q6_K": 60}
    assert contract["derived_count"] == 1


def test_missing_count_derives_one_and_canonical_ids_are_deterministic(tmp_path):
    source = _source(tmp_path)
    classification = _classify(source)
    assert classification.n_shared == 1

    first = split(source=source, out_dir=tmp_path / "first")
    second = split(source=source, out_dir=tmp_path / "second")
    facts = first.manifest["source"]["facts"]
    assert facts["architecture"] == "qwen35moe"
    assert facts["n_shared_experts_per_layer"] == 1
    assert facts["moe_layers"] == [0, 1]
    assert first.manifest["source"]["aggregate_sha256"] == _COMPACT["aggregate_sha256"]
    assert first.manifest["source"]["parts"][0]["size_bytes"] == _COMPACT["source_size_bytes"]
    assert first.manifest["dense_head_id"] == _COMPACT["dense_head_id"]
    assert first.manifest["expert_bank_id"] == _COMPACT["expert_bank_id"]
    assert first.manifest["dense_head_id"] == second.manifest["dense_head_id"]
    assert first.manifest["expert_bank_id"] == second.manifest["expert_bank_id"]
    assert verify_manifest(first.manifest_path, source=source).source_complete

    head_infos = read_tensor_infos(first.head_path, copy_data=False)
    expected_shared = {
        row["template"].format(layer=layer)
        for layer in range(_COMPACT["n_layers"])
        for row in _FIXTURE["shared_contract"]["tensors_per_layer"]
    }
    assert expected_shared <= set(head_infos)
    assert all(head_infos[name].data is not None for name in expected_shared)
    assert all("shexp" not in name for path in first.shard_paths
               for name in read_tensor_infos(path, copy_data=False))
    assert inspect_source(source).metadata["n_shared_experts_per_layer"] == 1


def test_explicit_one_is_preserved_and_cross_checked(tmp_path):
    source = _source(tmp_path, shared_count_kv=1)
    result = split(source=source, out_dir=tmp_path / "out")
    key = Keys.LLM.EXPERT_SHARED_COUNT.format(arch="qwen35moe")
    assert read_kvs(result.head_path)[key] == 1
    assert result.manifest["source"]["facts"]["n_shared_experts_per_layer"] == 1


@pytest.mark.parametrize("declared", [0, 2])
def test_conflicting_explicit_count_rejects_without_artifacts(declared, tmp_path):
    source = _source(tmp_path, shared_count_kv=declared)
    out = tmp_path / "out"
    with pytest.raises(FFSplitError, match="conflicts.*proves exactly 1"):
        split(source=source, out_dir=out)
    assert not out.exists()


@pytest.mark.parametrize("mutations, message", [
    ({"shared_layers": (0,)}, "shared-expert layers.*missing=\\[1\\]"),
    ({"shared_components": ("gate_inp", "gate", "up")},
     "incomplete.*missing=\\['down'\\]"),
    ({"omit_kvs": ("expert_shared_feed_forward_length",)},
     "require positive.*expert_shared_feed_forward_length"),
    ({"shared_shape_overrides": {"gate": (_COMPACT["n_ff"] + 1, _COMPACT["hidden"])}},
     "shared-expert gate shape.*!= b9867 shape"),
    ({"shared_indices": (0, 1)}, "indexed.*ambiguous.*unsupported"),
])
def test_partial_or_ambiguous_shared_contract_rejects_without_artifacts(
        mutations, message, tmp_path):
    source = _source(tmp_path, **mutations)
    out = tmp_path / "out"
    with pytest.raises(FFSplitError, match=message):
        split(source=source, out_dir=out)
    assert not out.exists()


def test_explicit_count_without_tensors_rejects(tmp_path):
    source = build_gguf(
        tmp_path / "source.gguf", arch="qwen35moe", n_layers=2, n_experts=4,
        shared_count_kv=1)
    with pytest.raises(FFSplitError, match="conflicts with no shared-expert tensor"):
        split(source=source, out_dir=tmp_path / "out")


def test_other_architecture_shared_tensor_behavior_remains_fail_closed(tmp_path):
    source = build_gguf(
        tmp_path / "source.gguf", arch="qwen3moe", n_layers=2, n_experts=4,
        shared_experts=True)
    with pytest.raises(FFSplitError, match="stale or incomplete gguf-py TensorNameMap"):
        split(source=source, out_dir=tmp_path / "out")


def test_qwen35_without_shared_contract_remains_zero(tmp_path):
    source = build_gguf(
        tmp_path / "source.gguf", arch="qwen35moe", n_layers=1, n_experts=2)
    result = split(source=source, out_dir=tmp_path / "out")
    assert result.manifest["source"]["facts"]["n_shared_experts_per_layer"] == 0
