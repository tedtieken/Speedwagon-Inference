"""Canonical head/shard structure and ghost-offset conformance."""

from __future__ import annotations

import pytest
from gguf import GGUFWriter

from ff.split import FFSplitError, split
from ff.split.classify import routed_disposition
from ff.split.gguf_io import read_kvs, read_tensor_infos
from _split_helpers import build_gguf

ALIGN = 32
FF = "speedwagon."


def test_head_ghost_offsets_contiguous_virtual_and_aligned(split_pattern_b):
    infos = read_tensor_infos(split_pattern_b["head"])
    reals = [info for info in infos.values() if info.data is not None]
    ghosts = [info for info in infos.values() if info.data is None]
    assert ghosts
    real_end = max(info.offset + info.n_bytes for info in reals)
    aligned_end = GGUFWriter.ggml_pad(real_end, ALIGN)
    running = 0
    for info in infos.values():
        assert info.offset == running
        assert info.offset % ALIGN == 0
        running += GGUFWriter.ggml_pad(info.n_bytes, ALIGN)
    assert min(info.offset for info in ghosts) == aligned_end
    assert len({info.offset for info in ghosts}) == len(ghosts)


def test_head_canonical_metadata_contract(split_pattern_b):
    kvs = read_kvs(split_pattern_b["head"])
    spec = split_pattern_b["spec"]
    manifest = split_pattern_b["res"].manifest
    assert kvs[FF + "schema_version"] == 2
    assert kvs[FF + "file_kind"] == "head_ghost"
    assert kvs[FF + "artifact_contract"] == "ff-canonical-cut-v1"
    assert kvs[FF + "dense_head_id"] == manifest["dense_head_id"]
    assert kvs[FF + "expert_bank_id"] == manifest["expert_bank_id"]
    names = kvs[FF + "ghost_tensor_names"]
    assert names and len(names) == len(set(names))
    assert all(routed_disposition(spec.arch, name, spec.n_layers)
               in {"routed", "routed-bias"} for name in names)
    assert set(kvs[FF + "ghost_tensor_layers"]) == set(range(spec.n_layers))
    assert kvs[FF + "n_layers"] == spec.n_layers
    forbidden = {"split_id", "swarm_yaml_sha256", "source_model_identity",
                 "ff_split_version", "gguf_py_version", "head_built_with_prefill_local"}
    assert not {FF + key for key in forbidden} & set(kvs)
    assert kvs["general.architecture"] == "qwen3moe"
    assert kvs["tokenizer.ggml.model"] == "llama"


def test_ghost_inventory_covers_every_routed_layer(split_pattern_b):
    kvs = read_kvs(split_pattern_b["head"])
    spec = split_pattern_b["spec"]
    expected = {f"blk.{layer}.ffn_{component}_exps.weight"
                for layer in range(spec.n_layers)
                for component in ("gate", "up", "down")}
    assert set(kvs[FF + "ghost_tensor_names"]) == expected
    head = split_pattern_b["res"].manifest["head"]
    assert head["ghost_tensor_count"] == len(expected)
    infos = read_tensor_infos(split_pattern_b["head"], copy_data=False)
    assert head["real_tensor_count"] == sum(info.data is not None for info in infos.values())


def test_full_and_dual_head_modes_are_rejected(pattern_b, tmp_path):
    source, _ = pattern_b
    with pytest.raises(FFSplitError, match="no prefill"):
        split(source=source, out_dir=tmp_path / "out", prefill_local=True)
    with pytest.raises(FFSplitError, match="fixed head"):
        split(source=source, out_dir=tmp_path / "out",
              head_out=tmp_path / "other.gguf_ff")


def test_shard_canonical_metadata_contract(split_pattern_b):
    shard_path = split_pattern_b["out"] / "model-layer-1-expert-2.q8_0.gguf_ff"
    kvs = read_kvs(shard_path)
    manifest = split_pattern_b["res"].manifest
    assert kvs[FF + "shard_schema_version"] == 2
    assert kvs[FF + "file_kind"] == "expert_shard"
    assert kvs[FF + "artifact_contract"] == "ff-canonical-cut-v1"
    assert kvs[FF + "dense_head_id"] == manifest["dense_head_id"]
    assert kvs[FF + "expert_bank_id"] == manifest["expert_bank_id"]
    assert kvs[FF + "ffn_layout"] == "gated_separate"
    assert kvs[FF + "layer_idx"] == 1 and kvs[FF + "expert_id"] == 2
    for key in ("source_sha256", "weight_dtype_or_quant", "hidden_size",
                "ffn_intermediate_size", "activation_fn"):
        assert FF + key in kvs
    assert set(read_tensor_infos(shard_path)) == {"ffn_gate", "ffn_up", "ffn_down"}


def test_dense_layer_passthrough(tmp_path):
    source = build_gguf(tmp_path / "dense.gguf", arch="qwen3moe", n_layers=3,
                        n_experts=4, hidden=32, n_ff=32, dense_layers=[0])
    result = split(source=source, out_dir=tmp_path / "out")
    infos = read_tensor_infos(result.head_path, copy_data=False)
    for component in ("gate", "up", "down"):
        assert infos[f"blk.0.ffn_{component}.weight"].data is not None
    assert not any(entry["layer"] == 0 for entry in result.manifest["shards"])
    assert result.manifest["source"]["facts"]["moe_layers"] == [1, 2]
