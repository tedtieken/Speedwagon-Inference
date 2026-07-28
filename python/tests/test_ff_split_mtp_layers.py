"""Canonical MTP/NextN storage-boundary regression tests."""

from __future__ import annotations

from ff.split import split
from ff.split.gguf_io import read_kvs, read_tensor_infos
from _split_helpers import build_gguf

TRUNK = 3
N_EXPERTS = 4
MTP_IDX = TRUNK


def _do_mtp_split(tmp_path, *, mtp_block, n_layers=TRUNK):
    source = build_gguf(tmp_path / "src.gguf", arch="qwen35moe", n_layers=n_layers,
                        n_experts=N_EXPERTS, mtp_block=mtp_block)
    result = split(source=source, out_dir=tmp_path / "out")
    return result, source, result.head_path, result.manifest_path.parent


def test_mtp_auxiliary_router_and_norm_are_head_real(tmp_path):
    result, _, head, _ = _do_mtp_split(tmp_path, mtp_block=True)
    infos = read_tensor_infos(head, copy_data=False)
    for suffix in ("attn_norm.weight", "ffn_gate_inp.weight",
                   "nextn.eh_proj.weight", "nextn.enorm.weight",
                   "nextn.hnorm.weight", "nextn.shared_head_norm.weight"):
        name = f"blk.{MTP_IDX}.{suffix}"
        assert name in infos and infos[name].data is not None
    for component in ("gate", "up", "down"):
        name = f"blk.{MTP_IDX}.ffn_{component}_exps.weight"
        assert infos[name].data is None


def test_mtp_routed_experts_are_in_complete_bank(tmp_path):
    result, _, _, out = _do_mtp_split(tmp_path, mtp_block=True)
    coordinates = {(entry["layer"], entry["expert_id"])
                   for entry in result.manifest["shards"]}
    assert coordinates == {(layer, expert)
                           for layer in range(TRUNK + 1)
                           for expert in range(N_EXPERTS)}
    assert len(result.shard_paths) == (TRUNK + 1) * N_EXPERTS


def test_head_and_manifest_record_trunk_plus_mtp_namespace(tmp_path):
    result, _, head, _ = _do_mtp_split(tmp_path, mtp_block=True)
    kvs = read_kvs(head)
    assert kvs["speedwagon.mtp_layers"] == [MTP_IDX]
    assert kvs["speedwagon.n_layers"] == TRUNK
    facts = result.manifest["source"]["facts"]
    assert facts["mtp_layers"] == [MTP_IDX]
    assert facts["moe_layers"] == list(range(TRUNK + 1))


def test_no_mtp_source_key_absent(tmp_path):
    result, _, head, _ = _do_mtp_split(tmp_path, mtp_block=False)
    kvs = read_kvs(head)
    assert "speedwagon.mtp_layers" not in kvs
    assert result.manifest["source"]["facts"]["mtp_layers"] == []
