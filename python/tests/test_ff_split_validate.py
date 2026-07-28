"""Canonical source and deployment-binding validation negatives."""

from __future__ import annotations

import pytest

import ff.cli as cli
from ff.meta_package import create_meta_package
from ff.split import FFSplitError, split
from _split_helpers import (dense_layer_swarm, minimal_metadata, swarm_dict,
                            write_swarm_dict)


def _package_with_dict(data, source, tmp_path):
    canonical = split(source=source, out_dir=tmp_path / "canonical")
    config = write_swarm_dict(data, tmp_path / "swarm.yaml")
    return create_meta_package(manifest_path=canonical.manifest_path, config_path=config,
                               out_dir=tmp_path / "package")


def test_swarm_validation_failure_exits_2(pattern_b, tmp_path):
    source, spec = pattern_b
    data = swarm_dict(spec, source, "deploy/head.gguf_ff", "deploy/shards")
    del data["boxes"]
    with pytest.raises(FFSplitError) as caught:
        _package_with_dict(data, source, tmp_path)
    assert caught.value.exit_code == 2 and caught.value.branch == "swarm"
    assert "E_REQUIRED" in caught.value.message


def test_dynamic_mode_rejected_at_swarm_level(pattern_b, tmp_path):
    source, spec = pattern_b
    data = swarm_dict(spec, source, "deploy/head.gguf_ff", "deploy/shards")
    data["placement"]["rules"][1]["mode"] = "dynamic"
    with pytest.raises(FFSplitError) as caught:
        _package_with_dict(data, source, tmp_path)
    assert caught.value.exit_code == 2
    assert "E_DYNAMIC_RESERVED" in caught.value.message


@pytest.mark.parametrize("field,value", [
    ("hidden_size", 999),
    ("activation_fn", "gelu"),
])
def test_meta_package_rejects_model_fact_mismatch(pattern_b, tmp_path, field, value):
    source, spec = pattern_b
    data = swarm_dict(spec, source, "deploy/head.gguf_ff", "deploy/shards")
    data["model"]["metadata"][field] = value
    with pytest.raises(FFSplitError) as caught:
        _package_with_dict(data, source, tmp_path)
    assert caught.value.exit_code == 2 and caught.value.branch == "metadata"
    assert field in caught.value.message


def test_meta_package_rejects_moe_layer_mismatch(pattern_b, tmp_path):
    source, spec = pattern_b
    data = swarm_dict(spec, source, "deploy/head.gguf_ff", "deploy/shards")
    data["model"]["metadata"]["moe_layers"] = [1, 2]
    data["placement"]["rules"][0] = {"layer": 0, "mode": "dense"}
    with pytest.raises(FFSplitError, match="moe_layers"):
        _package_with_dict(data, source, tmp_path)


def test_meta_package_rejects_declined_canonical_moe_layer(pattern_b, tmp_path):
    source, spec = pattern_b
    data = swarm_dict(spec, source, "deploy/head.gguf_ff", "deploy/shards")
    # The historical single profile declines one MoE layer; canonical sessions do not.
    with pytest.raises(FFSplitError, match="every main-stack MoE layer"):
        _package_with_dict(data, source, tmp_path)


def test_head_out_and_prefill_flags_rejected(pattern_b, tmp_path):
    source, _ = pattern_b
    with pytest.raises(FFSplitError, match="fixed head"):
        split(source=source, out_dir=tmp_path / "out",
              head_out=tmp_path / "head.gguf_ff")
    rc = cli.main(["model", "split", "--source", str(source), "--out", str(tmp_path / "x"),
                   "--prefill-local", "--no-prefill-local"])
    assert rc == 1


def test_missing_source_exit_1(tmp_path):
    with pytest.raises(FFSplitError) as caught:
        split(source=None, out_dir=tmp_path / "out")
    assert caught.value.exit_code == 1 and caught.value.branch == "args"
