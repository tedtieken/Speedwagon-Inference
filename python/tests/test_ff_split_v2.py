"""Schema-2 GGUF roles under canonical manifest v3."""

from __future__ import annotations

import numpy as np
import pytest
from gguf import GGUFReader

from ff.split import FFSplitError, split, verify_manifest
from ff.split.classify import classify_source
from ff.split.gguf_io import read_kvs, read_tensor_infos
from ff.split.manifest import serialize_manifest
from _split_helpers import build_gguf

FF = "speedwagon."


@pytest.mark.parametrize("pattern_a", [False, True], ids=["patternB", "patternA"])
def test_weight_and_bias_are_distinct_classifier_roles(pattern_a, tmp_path):
    source = build_gguf(tmp_path / "bias.gguf", arch="qwen3moe", n_layers=3,
                        n_experts=4, pattern_a=pattern_a, with_bias=True)
    reader = GGUFReader(source)
    classified = classify_source(reader, "qwen3moe", 3, 4, 0)
    for layer in range(3):
        for component in ("gate", "up", "down"):
            weights = classified.routed[layer][component]
            biases = classified.routed_bias[layer][component]
            assert weights is not biases
            for expert in range(4):
                assert np.asarray(weights.expert_tensor(expert)).tobytes() != np.asarray(
                    biases.expert_tensor(expert)).tobytes()


@pytest.mark.parametrize("pattern_a", [False, True], ids=["patternB", "patternA"])
def test_weight_and_bias_survive_bank_only_bytewise(pattern_a, tmp_path):
    source = build_gguf(tmp_path / "bias.gguf", arch="qwen3moe", n_layers=3,
                        n_experts=4, pattern_a=pattern_a, with_bias=True)
    result = split(source=source, out_dir=tmp_path / "out")
    reader = GGUFReader(source)
    source_tensors = {tensor.name: tensor for tensor in reader.tensors}
    head = read_tensor_infos(result.head_path, copy_data=False)
    for layer in range(3):
        for expert in range(4):
            shard = read_tensor_infos(
                result.manifest_path.parent /
                f"model-layer-{layer}-expert-{expert}.f16.gguf_ff")
            for component in ("gate", "up", "down"):
                base = f"blk.{layer}.ffn_{component}_exps"
                if pattern_a:
                    expected_weight = np.asarray(source_tensors[f"{base}.{expert}.weight"].data)
                    expected_bias = np.asarray(source_tensors[f"{base}.{expert}.bias"].data)
                    head_bias_name = f"{base}.{expert}.bias"
                else:
                    expected_weight = np.asarray(source_tensors[f"{base}.weight"].data[expert])
                    expected_bias = np.asarray(source_tensors[f"{base}.bias"].data[expert])
                    head_bias_name = f"{base}.bias"
                assert bytes(shard[f"ffn_{component}"].data) == expected_weight.tobytes()
                assert bytes(shard[f"ffn_{component}_bias"].data) == expected_bias.tobytes()
                assert head[head_bias_name].data is None


def test_manifest_v3_decouples_unchanged_gguf_schema_2(split_pattern_b):
    result = split_pattern_b["res"]
    assert result.manifest["manifest_version"] == 3
    assert read_kvs(result.head_path)[FF + "schema_version"] == 2
    assert all(read_kvs(path)[FF + "shard_schema_version"] == 2
               for path in result.shard_paths)
    assert all(entry["ffn_layout"] == "gated_separate" and
               entry["tensors"] == ["ffn_gate", "ffn_up", "ffn_down"]
               for entry in result.manifest["shards"])


def test_manifest_v3_required_shard_field_removal_fails(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=2, n_experts=3)
    result = split(source=source, out_dir=tmp_path / "out")
    manifest = result.manifest
    manifest["shards"][0].pop("ffn_layout")
    result.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    checked = verify_manifest(result.manifest_path)
    assert not checked.ok
    assert any("missing required" in reason for _, reason in checked.mismatches)


def test_bias_non_uniform_across_components_is_fatal(tmp_path):
    source = build_gguf(tmp_path / "nonuniform.gguf", arch="qwen3moe", n_layers=3,
                        n_experts=4, with_bias=True, bias_components=("down",))
    with pytest.raises(FFSplitError) as caught:
        classify_source(GGUFReader(source), "qwen3moe", 3, 4, 0)
    assert caught.value.exit_code == 3 and caught.value.branch == "coverage"
    assert "bias" in caught.value.message and "uniform" in caught.value.message
