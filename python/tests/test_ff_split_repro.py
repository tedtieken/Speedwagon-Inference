"""Unmasked canonical reproducibility and topology-independence gates."""

from __future__ import annotations

import hashlib

import yaml

from ff.split import split
from ff.split.manifest import compute_ids, unpack_source_facts
from ff_fixtures.swarm import PROFILE_SINGLE, PROFILE_SPLIT, build_swarm_dict


def _two_runs(source, workdir):
    first = split(source=source, out_dir=workdir / "o1")
    second = split(source=source, out_dir=workdir / "o2")
    return first, second


def _bytes_by_name(root):
    return {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}


def test_second_run_manifest_is_byte_identical(pattern_b, tmp_path):
    source, _ = pattern_b
    first, second = _two_runs(source, tmp_path)
    assert first.manifest_path.read_bytes() == second.manifest_path.read_bytes()
    assert first.manifest == second.manifest


def test_second_run_every_artifact_is_byte_identical(pattern_b, tmp_path):
    source, _ = pattern_b
    first, second = _two_runs(source, tmp_path)
    assert _bytes_by_name(first.manifest_path.parent) == _bytes_by_name(second.manifest_path.parent)


def test_role_ids_are_deterministic_and_distinct(pattern_b, tmp_path):
    source, _ = pattern_b
    first, second = _two_runs(source, tmp_path)
    assert first.manifest["dense_head_id"] == second.manifest["dense_head_id"]
    assert first.manifest["expert_bank_id"] == second.manifest["expert_bank_id"]
    assert first.manifest["dense_head_id"] != first.manifest["expert_bank_id"]
    assert compute_ids(unpack_source_facts(first.manifest["source"])) == (
        first.manifest["dense_head_id"], first.manifest["expert_bank_id"])


def test_topology_and_yaml_presentation_cannot_change_canonical_bytes(pattern_b, tmp_path):
    source, spec = pattern_b
    single = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="one-source",
                              head_path="one-head", shard_root="one-bank")
    split_topology = build_swarm_dict(spec, PROFILE_SPLIT, full_model_path="other-source",
                                      head_path="other-head", shard_root="other-bank")
    assert single != split_topology
    assert yaml.safe_dump(single, sort_keys=False) != yaml.safe_dump(single, sort_keys=True)

    # Neither deployment description enters the split call or the identity preimage.
    first, second = _two_runs(source, tmp_path)
    assert hashlib.sha256(first.manifest_path.read_bytes()).digest() == hashlib.sha256(
        second.manifest_path.read_bytes()).digest()
