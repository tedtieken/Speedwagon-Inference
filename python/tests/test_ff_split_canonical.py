"""Release gates for ff-split v0v10 canonical artifacts (todo-2-41)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from ff.meta_package import create_meta_package, validate_meta_package
from ff.split import FFSplitError, split, verify_manifest
from ff.split.gguf_io import (B9867_ARCH_METADATA_SUFFIXES,
                              B9867_GENERAL_METADATA_TEMPLATES,
                              B9867_QUANTIZATION_METADATA_KEYS,
                              canonical_source_digest, read_kvs,
                              read_tensor_infos, source_kv_is_admitted)
from ff.split.manifest import (ARTIFACT_CONTRACT, BOUNDARY, compute_ids,
                               serialize_manifest, unpack_source_facts)
from ff.split.source_check import ACTIVATION_TABLE
from ff_backends.shard_io import read_shard_metadata, validate_cross_shard
from ff_worker.startup import WorkerStartupError, _canonical_bank_binding
from ff42_negatives import ARRAY, F32, Head, STRING, U32

from _split_helpers import (build_gguf, intercept_swarm, minimal_metadata,
                            write_swarm_dict)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.iterdir()) if path.is_file()}


def _canonical(tmp_path, **kwargs):
    source = build_gguf(tmp_path / "source.gguf", n_layers=2, n_experts=3, **kwargs)
    result = split(source=source, out_dir=tmp_path / "canonical")
    return source, result


def _resign_entry(manifest: dict, path: Path) -> None:
    entry = manifest["head"] if path.name == "head.gguf_ff" else next(
        item for item in manifest["shards"] if item["file"] == path.name)
    entry["size_bytes"] = path.stat().st_size
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def _rewrite_ff_binding(path: Path, manifest: dict) -> None:
    artifact = Head.load(path)
    artifact.set_kv("speedwagon.dense_head_id", STRING,
                    manifest["dense_head_id"].encode())
    artifact.set_kv("speedwagon.expert_bank_id", STRING,
                    manifest["expert_bank_id"].encode())
    artifact.set_kv("speedwagon.source_sha256", STRING,
                    manifest["source"]["aggregate_sha256"].encode())
    artifact.save(path)
    _resign_entry(manifest, path)


def test_documented_identity_preimages_are_exact_and_independent(tmp_path):
    _, result = _canonical(tmp_path)
    source_facts = unpack_source_facts(result.manifest["source"])
    assert "artifact_contract" not in source_facts and "boundary" not in source_facts
    expected = []
    for role in ("dense_head", "expert_bank"):
        preimage = {
            "contract": ARTIFACT_CONTRACT,
            "role": role,
            "boundary": BOUNDARY,
            "source": source_facts,
        }
        encoded = json.dumps(preimage, sort_keys=True, separators=(",", ":")).encode()
        expected.append("sha256:" + hashlib.sha256(encoded).hexdigest())
    assert tuple(expected) == (
        result.manifest["dense_head_id"], result.manifest["expert_bank_id"])


def test_unmasked_reproducibility_and_role_ids(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=2, n_experts=3,
                        with_bias=True, with_router_bias=True, mtp_block=True)
    first = split(source=source, out_dir=tmp_path / "a")
    second = split(source=source, out_dir=tmp_path / "b")
    assert _tree_hashes(tmp_path / "a") == _tree_hashes(tmp_path / "b")
    assert first.manifest == second.manifest
    assert compute_ids(unpack_source_facts(first.manifest["source"])) == (
        first.manifest["dense_head_id"], first.manifest["expert_bank_id"])
    assert first.manifest["dense_head_id"] != first.manifest["expert_bank_id"]


def test_complete_bank_and_exact_boundary_including_mtp_bias(tmp_path):
    _, result = _canonical(tmp_path, with_bias=True, with_router_bias=True,
                           mtp_block=True)
    manifest = result.manifest
    assert {(item["layer"], item["expert_id"]) for item in manifest["shards"]} == {
        (layer, expert) for layer in (0, 1, 2) for expert in range(3)
    }
    infos = read_tensor_infos(result.head_path, copy_data=False)
    for layer in (0, 1, 2):
        for component in ("gate", "up", "down"):
            assert infos[f"blk.{layer}.ffn_{component}_exps.weight"].data is None
            if layer < 2:
                assert infos[f"blk.{layer}.ffn_{component}_exps.bias"].data is None
        assert infos[f"blk.{layer}.ffn_gate_inp.weight"].data is not None
    assert infos["blk.0.ffn_gate_inp.bias"].data is not None
    for name, info in infos.items():
        if ".nextn." in name or "_shexp" in name:
            assert info.data is not None


def test_metadata_allowlists_have_no_topology_or_nondeterminism(tmp_path):
    _, result = _canonical(tmp_path, mtp_block=True)
    forbidden_fragments = ("swarm", "placement", "prefill", "declined", "split_id",
                           "generated", "producer", "path", "uuid", "box", "tier")
    for artifact in [result.head_path, *result.shard_paths]:
        kvs = read_kvs(artifact)
        ff_keys = [key for key in kvs if key.startswith("speedwagon.")]
        assert not [key for key in ff_keys
                    if any(fragment in key.lower() for fragment in forbidden_fragments)]
        assert kvs["speedwagon.artifact_contract"] == "ff-canonical-cut-v1"
        assert kvs["speedwagon.dense_head_id"] == result.manifest["dense_head_id"]
        assert kvs["speedwagon.expert_bank_id"] == result.manifest["expert_bank_id"]


def test_offline_verifier_and_object_mutation(tmp_path):
    source, result = _canonical(tmp_path, with_bias=True)
    good = verify_manifest(result.manifest_path)
    assert (good.ok and good.artifact_class == "CANONICAL/INTEGRITY-ONLY" and
            not good.source_complete and not good.skipped)
    complete = verify_manifest(result.manifest_path, source=source)
    assert (complete.ok and complete.artifact_class == "CANONICAL/SOURCE-COMPLETE" and
            complete.source_complete)
    shard = result.shard_paths[0]
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 1
    shard.write_bytes(raw)
    bad = verify_manifest(result.manifest_path)
    assert not bad.ok and any("sha256" in reason for _, reason in bad.mismatches)


@pytest.mark.parametrize("mutation", [
    "unknown-key", "duplicate-coordinate", "incomplete", "id", "topology-key",
    "path-traversal", "tensor-duplicate",
])
def test_verifier_manifest_mutation_matrix(tmp_path, mutation):
    _, result = _canonical(tmp_path)
    manifest = yaml.safe_load(result.manifest_path.read_text())
    if mutation == "unknown-key":
        manifest["mystery"] = 1
    elif mutation == "duplicate-coordinate":
        manifest["shards"].append(dict(manifest["shards"][0]))
    elif mutation == "incomplete":
        manifest["shards"].pop()
    elif mutation == "id":
        manifest["expert_bank_id"] = "sha256:" + "0" * 64
    elif mutation == "topology-key":
        manifest["swarm_sha256"] = "0" * 64
    elif mutation == "path-traversal":
        manifest["head"]["file"] = "../head.gguf_ff"
    elif mutation == "tensor-duplicate":
        manifest["shards"][0]["tensors"].append(
            manifest["shards"][0]["tensors"][0])
    result.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    assert not verify_manifest(result.manifest_path).ok


def test_verifier_rejects_symlink_and_unreferenced_object(tmp_path):
    _, result = _canonical(tmp_path)
    shard = result.shard_paths[0]
    target = tmp_path / "outside.gguf_ff"
    shard.replace(target)
    shard.symlink_to(target)
    assert not verify_manifest(result.manifest_path).ok

    shard.unlink()
    target.replace(shard)
    extra = result.manifest_path.parent / "unreferenced.gguf_ff"
    extra.write_bytes(shard.read_bytes())
    assert not verify_manifest(result.manifest_path).ok


@pytest.mark.parametrize("key", [
    "deployment.endpoint", "topology.boxes", "model.address", "runtime.tier",
    "placement.strategy", "worker.lane",
])
def test_split_rejects_topology_contamination_before_identity(key, tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    mutated = Head.load(source)
    mutated.set_kv(key, STRING, b"deployment-only")
    mutated.save(source)
    with pytest.raises(FFSplitError, match="unadmitted custom key"):
        split(source=source, out_dir=tmp_path / "out")


def test_verifier_reopens_hard_facts_and_rejects_relabeling(tmp_path):
    _, result = _canonical(tmp_path)
    manifest = yaml.safe_load(result.manifest_path.read_text())
    manifest["source"]["facts"]["architecture"] = "qwen2moe"
    source_facts = unpack_source_facts(manifest["source"])
    manifest["dense_head_id"], manifest["expert_bank_id"] = compute_ids(source_facts)
    _rewrite_ff_binding(result.head_path, manifest)
    for shard in result.shard_paths:
        _rewrite_ff_binding(shard, manifest)
    result.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    checked = verify_manifest(result.manifest_path)
    assert not checked.ok
    assert any("general.architecture" in reason or "hard model fact" in reason
               for _, reason in checked.mismatches)


def test_source_complete_rejects_resigned_missing_dense_tensor(tmp_path):
    source, result = _canonical(tmp_path)
    manifest = yaml.safe_load(result.manifest_path.read_text())
    head = Head.load(result.head_path)
    victim = b"blk.0.attn_norm.weight"
    assert any(ti.name == victim for ti in head.tis)
    head.tis = [ti for ti in head.tis if ti.name != victim]
    head.save(result.head_path)
    manifest["head"]["real_tensor_count"] -= 1
    _resign_entry(manifest, result.head_path)
    result.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")

    integrity = verify_manifest(result.manifest_path)
    assert integrity.ok and not integrity.source_complete
    complete = verify_manifest(result.manifest_path, source=source)
    assert not complete.ok and not complete.source_complete
    assert any("trusted source" in reason for _, reason in complete.mismatches)


def test_reversed_shard_tensor_order_is_not_canonical(tmp_path):
    _, result = _canonical(tmp_path, with_bias=True)
    manifest = yaml.safe_load(result.manifest_path.read_text())
    shard = result.shard_paths[0]
    artifact = Head.load(shard)
    artifact.tis.reverse()
    artifact.save(shard)
    entry = next(item for item in manifest["shards"] if item["file"] == shard.name)
    entry["tensors"].reverse()
    _resign_entry(manifest, shard)
    result.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    checked = verify_manifest(result.manifest_path)
    assert not checked.ok
    assert any("order" in reason for _, reason in checked.mismatches)


def test_mixed_bank_fails_binding_and_relabelled_payload_fails_source_complete(tmp_path):
    source_a = build_gguf(tmp_path / "a.gguf", n_layers=2, n_experts=3, seed=1)
    source_b = build_gguf(tmp_path / "b.gguf", n_layers=2, n_experts=3, seed=2)
    a = split(source=source_a, out_dir=tmp_path / "set-a")
    b = split(source=source_b, out_dir=tmp_path / "set-b")
    target = a.shard_paths[0]
    target.write_bytes(b.shard_paths[0].read_bytes())
    manifest = yaml.safe_load(a.manifest_path.read_text())
    _resign_entry(manifest, target)
    a.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    assert not verify_manifest(a.manifest_path).ok
    with pytest.raises(WorkerStartupError, match="metadata/role IDs"):
        _canonical_bank_binding(str(a.manifest_path.parent), [(0, 0)], "f16",
                                config_path=str(tmp_path / "unused.yaml"))

    # Even if an attacker relabels and re-signs the foreign same-shape shard, a
    # reopened source proof catches the payload substitution.
    _rewrite_ff_binding(target, manifest)
    a.manifest_path.write_text(serialize_manifest(manifest), encoding="utf-8")
    assert verify_manifest(a.manifest_path).ok
    complete = verify_manifest(a.manifest_path, source=source_a)
    assert not complete.ok
    assert any("payload differs" in reason for _, reason in complete.mismatches)


def test_worker_canonical_binding_never_falls_back_or_unbinds(tmp_path, monkeypatch):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(source, str(tmp_path / "deploy/head.gguf_ff"),
                            str(tmp_path / "deploy/shards"), meta=metadata,
                            intercept_layers=[0, 1])
    config = write_swarm_dict(swarm, tmp_path / "swarm.yaml")
    package = create_meta_package(manifest_path=result.manifest_path, config_path=config,
                                  out_dir=tmp_path / "package")
    monkeypatch.setenv("FF_META_PACKAGE", str(package))
    root = result.manifest_path.parent
    assert _canonical_bank_binding(str(root), [(0, 0)], "f16", config_path=str(config)) == \
        result.manifest["expert_bank_id"]

    manifest = yaml.safe_load(result.manifest_path.read_text())
    manifest.pop("expert_bank_id")
    result.manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(WorkerStartupError, match="expert_bank_id"):
        _canonical_bank_binding(str(root), [(0, 0)], "f16",
                                config_path=str(tmp_path / "unused.yaml"))

    legacy = {"manifest_version": 1, "head_file": {"path": "unused", "sha256": "0" * 64},
              "shards": []}
    result.manifest_path.write_text(yaml.safe_dump(legacy, sort_keys=False), encoding="utf-8")
    with pytest.raises(WorkerStartupError, match="legacy manifest"):
        _canonical_bank_binding(str(root), [(0, 0)], "f16",
                                config_path=str(tmp_path / "unused.yaml"))


def test_staged_promotion_requires_full_reopen(monkeypatch, tmp_path):
    import ff.split.canonical as canonical

    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    original = canonical.write_head

    def malformed_head(path, *args, **kwargs):
        counts = original(path, *args, **kwargs)
        artifact = Head.load(path)
        artifact.del_kv("speedwagon.artifact_contract")
        artifact.save(path)
        return counts

    monkeypatch.setattr(canonical, "write_head", malformed_head)
    out = tmp_path / "out"
    with pytest.raises(FFSplitError, match="verification failed before promotion"):
        split(source=source, out_dir=out)
    assert not (out / "manifest.yaml").exists()


def test_legacy_v1_is_readable_and_labelled(tmp_path):
    _, result = _canonical(tmp_path)
    legacy = {
        "manifest_version": 1,
        "head_file": {"path": str(result.head_path),
                      "sha256": hashlib.sha256(result.head_path.read_bytes()).hexdigest()},
        "shards": [{"path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in result.shard_paths],
    }
    path = tmp_path / "legacy-v1.yaml"
    path.write_text(yaml.safe_dump(legacy, sort_keys=False), encoding="utf-8")
    checked = verify_manifest(path)
    assert checked.artifact_class == "LEGACY/NON-CANONICAL"
    assert not checked.ok and checked.checked == 1 + len(result.shard_paths)
    assert checked.skipped  # unavailable legacy swarm/content-id dependency is non-PASS


def test_legacy_ghost_head_cannot_be_canonicalized(tmp_path):
    _, result = _canonical(tmp_path)
    with pytest.raises(FFSplitError, match="cannot canonicalize a ghost head"):
        split(source=result.head_path, out_dir=tmp_path / "again")


def test_canonical_shard_reader_has_explicit_branch(tmp_path):
    _, result = _canonical(tmp_path)
    metas = [read_shard_metadata(path) for path in result.shard_paths]
    validate_cross_shard(metas)
    assert all(meta.artifact_contract == "ff-canonical-cut-v1" for meta in metas)
    assert all(meta.split_id is None and meta.swarm_yaml_sha256 is None for meta in metas)


def test_meta_package_is_reversible_and_never_mutates_canonical(tmp_path):
    source, result = _canonical(tmp_path)
    before = _tree_hashes(result.manifest_path.parent)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    first_swarm = intercept_swarm(
        source, tmp_path / "deploy-a/head.gguf_ff", tmp_path / "deploy-a/shards",
        meta=metadata, intercept_layers=[0, 1])
    first_config = write_swarm_dict(first_swarm, tmp_path / "a.yaml")
    package_a = create_meta_package(
        manifest_path=result.manifest_path, config_path=first_config,
        out_dir=tmp_path / "package-a")

    second_swarm = yaml.safe_load(first_config.read_text())
    second_swarm["model"]["head_path"] = str(tmp_path / "deploy-b/head.gguf_ff")
    second_swarm["model"]["shard_root"] = str(tmp_path / "deploy-b/nvme-bank")
    worker = next(node for box in second_swarm["boxes"] for node in box["nodes"]
                  if node["role"] == "worker")
    worker["transport"] = {
        "management": "ipc:///tmp/ff/meta-b/management.sock",
        "reop": "ipc:///tmp/ff/meta-b/reop.sock",
        "preload": "ipc:///tmp/ff/meta-b/preload.sock",
    }
    worker["lanes"][0]["backend"] = "pytorch_cuda"
    worker["lanes"][0]["device_id"] = 0
    second_config = write_swarm_dict(second_swarm, tmp_path / "b.yaml")
    package_b = create_meta_package(
        manifest_path=result.manifest_path, config_path=second_config,
        out_dir=tmp_path / "package-b")

    assert _tree_hashes(result.manifest_path.parent) == before
    a = yaml.safe_load(package_a.read_text())
    b = yaml.safe_load(package_b.read_text())
    assert a["dense_head_id"] == b["dense_head_id"]
    assert a["expert_bank_id"] == b["expert_bank_id"]
    assert a["canonical_manifest_sha256"] == b["canonical_manifest_sha256"]
    assert a["swarm_sha256"] != b["swarm_sha256"]
    assert a["head"]["destination"] != b["head"]["destination"]
    validated = validate_meta_package(
        package_path=package_a, manifest_path=result.manifest_path,
        config_path=first_config, head_path=result.head_path)
    assert validated["dense_head_id"] == result.manifest["dense_head_id"]

    foreign_source = build_gguf(tmp_path / "foreign.gguf", n_layers=2, n_experts=3, seed=99)
    foreign = split(source=foreign_source, out_dir=tmp_path / "foreign-set")
    with pytest.raises(FFSplitError, match="deployed head bytes"):
        validate_meta_package(
            package_path=package_a, manifest_path=result.manifest_path,
            config_path=first_config, head_path=foreign.head_path)


def test_meta_package_rejects_incomplete_assignment_and_inside_output(tmp_path):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(source, "deploy/head.gguf_ff", "deploy/shards",
                            meta=metadata, intercept_layers=[0])
    config = write_swarm_dict(swarm, tmp_path / "bad.yaml")
    with pytest.raises(FFSplitError):
        create_meta_package(manifest_path=result.manifest_path, config_path=config,
                            out_dir=tmp_path / "package")

    good = intercept_swarm(source, "deploy/head.gguf_ff", "deploy/shards",
                           meta=metadata, intercept_layers=[0, 1])
    good_config = write_swarm_dict(good, tmp_path / "good.yaml")
    with pytest.raises(FFSplitError, match="outside"):
        create_meta_package(manifest_path=result.manifest_path, config_path=good_config,
                            out_dir=result.manifest_path.parent / "package")


def test_active_integration_callers_do_not_use_retired_split_contract():
    repo = Path(__file__).resolve().parents[2]
    retired = ("split(swarm_path=", "--head-out", "ff model split --config",
               "ff model split --swarm", "ff split-verify", "ff inspect")
    offenders = []
    for path in sorted((repo / "tests/integration").glob("*.sh")):
        text = path.read_text(encoding="utf-8")
        if "FROZEN LEGACY/NON-CANONICAL" in "\n".join(text.splitlines()[:8]):
            continue
        hits = [token for token in retired if token in text]
        if hits:
            offenders.append((path.name, hits))
    assert not offenders, f"active integration callers retain retired canonical inputs: {offenders}"


def test_topology_arguments_are_rejected_at_library_boundary(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    with pytest.raises(FFSplitError, match="does not accept"):
        split(swarm_path=tmp_path / "swarm.yaml", source=source, out_dir=tmp_path / "out")
    with pytest.raises(FFSplitError, match="fixed head"):
        split(source=source, head_out=tmp_path / "head.gguf_ff", out_dir=tmp_path / "out")
    with pytest.raises(FFSplitError, match="no prefill"):
        split(source=source, out_dir=tmp_path / "out", prefill_local=True)



def test_inherited_ff_artifact_kvs_do_not_change_canonical_ids(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    clean = split(source=source, out_dir=tmp_path / "clean")
    contaminated_source = tmp_path / "contaminated-source.gguf"
    contaminated_source.write_bytes(source.read_bytes())
    inherited = Head.load(contaminated_source)
    inherited.set_kv("speedwagon.swarm_yaml_sha256", STRING, b"0" * 64)
    inherited.set_kv("speedwagon.split_id", STRING, b"legacy-split")
    inherited.save(contaminated_source)
    contaminated = split(source=contaminated_source, out_dir=tmp_path / "contaminated")
    assert clean.manifest["dense_head_id"] == contaminated.manifest["dense_head_id"]
    assert clean.manifest["expert_bank_id"] == contaminated.manifest["expert_bank_id"]
    assert _tree_hashes(tmp_path / "clean") == _tree_hashes(tmp_path / "contaminated")


_KIMI_K26_PROVENANCE_KEYS = frozenset({
    "general.architecture",
    "general.base_model.0.name",
    "general.base_model.0.organization",
    "general.base_model.0.repo_url",
    "general.base_model.count",
    "general.basename",
    "general.file_type",
    "general.license",
    "general.license.name",
    "general.name",
    "general.quantization_version",
    "general.quantized_by",
    "general.repo_url",
    "general.size_label",
    "general.tags",
    "general.type",
    "quantize.imatrix.chunks_count",
    "quantize.imatrix.dataset",
    "quantize.imatrix.entries_count",
    "quantize.imatrix.file",
})
_QWEN_35_36_PROVENANCE_KEYS = frozenset({
    "general.architecture",
    "general.base_model.0.name",
    "general.base_model.0.organization",
    "general.base_model.0.repo_url",
    "general.base_model.count",
    "general.basename",
    "general.file_type",
    "general.license",
    "general.license.link",
    "general.name",
    "general.quantization_version",
    "general.quantized_by",
    "general.repo_url",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
    "general.size_label",
    "general.tags",
    "general.type",
    "quantize.imatrix.chunks_count",
    "quantize.imatrix.dataset",
    "quantize.imatrix.entries_count",
    "quantize.imatrix.file",
})
_REAL_MODEL_PROVENANCE_FIXTURES = (
    ("kimi-k2.6-ud-q2_k_xl", "deepseek2", False, _KIMI_K26_PROVENANCE_KEYS),
    ("qwen3.5-35b-a3b-q4_k_m", "qwen35moe", False, _QWEN_35_36_PROVENANCE_KEYS),
    ("qwen3.6-35b-a3b-ud-q4_k_m", "qwen35moe", True,
     _QWEN_35_36_PROVENANCE_KEYS),
)


def _compact_provenance_value(key: str, arch: str, model: str):
    if key == "general.architecture":
        return STRING, arch.encode(), None
    if key == "general.tags":
        return ARRAY, [model.encode(), b"captured-compact-fixture"], STRING
    if (key.endswith(".count") or key.endswith("_count") or
            key in {"general.file_type", "general.quantization_version",
                    "general.sampling.top_k"}):
        return U32, 1, None
    if key.startswith("general.sampling."):
        return F32, 0.5, None
    return STRING, f"{model}:{key}".encode(), None


@pytest.mark.parametrize("model,arch,mtp_block,inventory", _REAL_MODEL_PROVENANCE_FIXTURES)
def test_captured_real_model_provenance_inventories_round_trip_deterministically(
        model, arch, mtp_block, inventory, tmp_path):
    source = build_gguf(
        tmp_path / f"{model}.gguf", arch=arch, n_layers=1, n_experts=2,
        mtp_block=mtp_block)
    artifact = Head.load(source)
    expected = {}
    for key in sorted(inventory):
        value_type, value, item_type = _compact_provenance_value(key, arch, model)
        artifact.set_kv(key, value_type, value, itype=item_type)
        if value_type == STRING:
            expected[key] = value.decode()
        elif value_type == ARRAY:
            expected[key] = [item.decode() for item in value]
        else:
            expected[key] = value
    artifact.save(source)

    first = split(source=source, out_dir=tmp_path / f"{model}-first")
    second = split(source=source, out_dir=tmp_path / f"{model}-second")
    head_kvs = read_kvs(first.head_path)
    assert {key: head_kvs[key] for key in sorted(inventory)} == expected
    assert first.manifest["dense_head_id"] == second.manifest["dense_head_id"]
    assert first.manifest["expert_bank_id"] == second.manifest["expert_bank_id"]
    assert _tree_hashes(first.manifest_path.parent) == _tree_hashes(
        second.manifest_path.parent)
    assert verify_manifest(first.manifest_path).ok


def test_admitted_source_kvs_are_preserved_and_custom_kvs_are_rejected(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    admitted = Head.load(source)
    admitted.set_kv("general.name", STRING, b"test-model")
    admitted.set_kv("general.type", STRING, b"model")
    admitted.set_kv("general.quantization_version", U32, 2)
    admitted.set_kv("general.file_type", U32, 1)
    admitted.set_kv("tokenizer.ggml.model", STRING, b"llama-bpe")
    admitted.save(source)
    result = split(source=source, out_dir=tmp_path / "admitted")
    kvs = read_kvs(result.head_path)
    assert kvs["general.name"] == "test-model"
    assert kvs["general.type"] == "model"
    assert kvs["general.quantization_version"] == 2
    assert kvs["general.file_type"] == 1
    assert kvs["tokenizer.ggml.model"] == "llama-bpe"


@pytest.mark.parametrize("key", ["model.node", "build.uuid", "build.generated-at", "session.intercepts"])
def test_split_rejects_unadmitted_custom_source_kvs(key, tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    artifact = Head.load(source)
    artifact.set_kv(key, STRING, b"custom-value")
    artifact.save(source)
    with pytest.raises(FFSplitError, match="unadmitted custom key"):
        split(source=source, out_dir=tmp_path / "out")


def test_general_address_would_enter_identity_but_is_rejected_before_output(tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    clean_digest, _ = canonical_source_digest(source)
    artifact = Head.load(source)
    artifact.set_kv("general.address", STRING, b"tcp://expert-box:5555")
    artifact.save(source)
    contaminated_digest, _ = canonical_source_digest(source)
    assert contaminated_digest != clean_digest

    out = tmp_path / "out"
    with pytest.raises(FFSplitError, match="general.address.*unadmitted|unadmitted.*general.address"):
        split(source=source, out_dir=out)
    assert not (out / "manifest.yaml").exists()
    assert not (out / "head.gguf_ff").exists()


@pytest.mark.parametrize("key", [
    "general.address", "general.endpoint", "general.node", "general.placement",
    "general.session", "general.topology", "general.unknown_suffix",
    "general.base_model.node.name", "general.base_model.0.endpoint",
    "general.base_model.0.unknown_suffix", "general.dataset.0.endpoint",
    "general.dataset.0.name.extra", "qwen3moe.address", "qwen3moe.endpoint",
    "tokenizer.node", "tokenizer.session", "split.endpoint", "split.topology",
    "quantize.endpoint", "quantize.imatrix.address",
    "quantize.imatrix.unknown_suffix",
])
def test_topology_and_unknown_metadata_key_mutations_reject(key, tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    artifact = Head.load(source)
    artifact.set_kv(key, STRING, b"deployment-only")
    artifact.save(source)
    with pytest.raises(FFSplitError, match="unadmitted custom key"):
        split(source=source, out_dir=tmp_path / "out")


def test_arch_endpoint_previous_admission_reproduced_then_rejected(
        tmp_path, monkeypatch):
    import ff.split.canonical_verify as canonical_verify_module
    import ff.split.gguf_io as gguf_io_module

    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    clean = split(source=source, out_dir=tmp_path / "clean")
    artifact = Head.load(source)
    artifact.set_kv("qwen3moe.endpoint", STRING, b"tcp://expert-box:5555")
    artifact.save(source)

    def old_prefix_admission(name, arch):
        return name.startswith((f"{arch}.", "general.", "split.", "tokenizer."))

    with monkeypatch.context() as old_behavior:
        old_behavior.setattr(gguf_io_module, "source_kv_is_admitted", old_prefix_admission)
        old_behavior.setattr(
            canonical_verify_module, "source_kv_is_admitted", old_prefix_admission)
        vulnerable = split(source=source, out_dir=tmp_path / "vulnerable")
        assert read_kvs(vulnerable.head_path)["qwen3moe.endpoint"] == \
            "tcp://expert-box:5555"
        assert vulnerable.manifest["dense_head_id"] != clean.manifest["dense_head_id"]
        assert vulnerable.manifest["expert_bank_id"] != clean.manifest["expert_bank_id"]
        assert verify_manifest(vulnerable.manifest_path).ok

    out = tmp_path / "fixed"
    with pytest.raises(FFSplitError, match="qwen3moe.endpoint.*unadmitted|unadmitted.*qwen3moe.endpoint"):
        split(source=source, out_dir=out)
    assert not (out / "manifest.yaml").exists()
    assert not (out / "head.gguf_ff").exists()


@pytest.mark.parametrize("suffix", [
    "endpoint", "address", "node", "session", "placement", "unknown_suffix",
])
def test_unknown_architecture_metadata_suffixes_reject(suffix, tmp_path):
    source = build_gguf(tmp_path / "source.gguf", n_layers=1, n_experts=2)
    artifact = Head.load(source)
    artifact.set_kv(f"qwen3moe.{suffix}", STRING, b"deployment-only")
    artifact.save(source)
    with pytest.raises(FFSplitError, match="unadmitted custom key"):
        split(source=source, out_dir=tmp_path / "out")


@pytest.mark.parametrize("arch", sorted(ACTIVATION_TABLE))
def test_supported_architecture_metadata_fixture_round_trips(arch, tmp_path):
    kwargs = {}
    if arch == "nemotron_h_moe":
        kwargs["ungated_all"] = True
    if arch == "gpt-oss":
        kwargs["with_bias"] = True
    source = build_gguf(
        tmp_path / f"{arch}.gguf", arch=arch, n_layers=1, n_experts=2, **kwargs)
    artifact = Head.load(source)
    artifact.set_kv(f"{arch}.context_length", U32, 4096)
    artifact.save(source)
    result = split(source=source, out_dir=tmp_path / f"out-{arch}")
    assert read_kvs(result.head_path)[f"{arch}.context_length"] == 4096
    assert verify_manifest(result.manifest_path).ok


def test_b9867_general_and_quantization_metadata_registries_are_complete():
    from gguf.constants import Keys

    gguf_py_general = {
        value for value in vars(Keys.General).values()
        if isinstance(value, str) and value.startswith("general.")
    }
    legacy_cpp_only = {"general.source.huggingface.repository"}
    assert B9867_GENERAL_METADATA_TEMPLATES == gguf_py_general | legacy_cpp_only
    assert len(gguf_py_general) == 59
    assert len(B9867_GENERAL_METADATA_TEMPLATES) == 60

    repo = Path(__file__).resolve().parents[2]
    arch_text = (repo / "cpp/ff_llama.cpp/src/llama-arch.cpp").read_text(
        encoding="utf-8")
    arch_block = arch_text[
        arch_text.index("LLM_KV_NAMES = {"):arch_text.index(
            "static const std::map<llm_tensor")]
    cpp_general = set(re.findall(r'"(general\.[^"]+)"', arch_block))
    assert cpp_general <= B9867_GENERAL_METADATA_TEMPLATES
    assert cpp_general - gguf_py_general == legacy_cpp_only

    quantize_text = (repo / "cpp/ff_llama.cpp/tools/quantize/quantize.cpp").read_text(
        encoding="utf-8")
    cpp_quantize = set(re.findall(
        r'LLM_KV_QUANTIZE_[A-Z_]+\s*=\s*"(quantize\.[^"]+)"', quantize_text))
    assert B9867_QUANTIZATION_METADATA_KEYS == cpp_quantize
    assert len(cpp_quantize) == 4

    for template in B9867_GENERAL_METADATA_TEMPLATES:
        key = template.replace("{id}", "17")
        assert source_kv_is_admitted(key, "qwen35moe")
    assert all(source_kv_is_admitted(key, "qwen35moe")
               for key in B9867_QUANTIZATION_METADATA_KEYS)


def test_b9867_architecture_metadata_registry_is_complete_and_keeps_schema_hooks(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    text = (repo / "cpp/ff_llama.cpp/src/llama-arch.cpp").read_text(encoding="utf-8")
    block = text[text.index("LLM_KV_NAMES = {"):text.index("static const std::map<llm_tensor")]
    pinned = set(re.findall(r'"%s\.([^"]+)"', block))
    assert B9867_ARCH_METADATA_SUFFIXES == pinned
    assert len(pinned) == 128
    for arch in ACTIVATION_TABLE:
        assert all(source_kv_is_admitted(f"{arch}.{suffix}", arch) for suffix in pinned)

    source = build_gguf(tmp_path / "hooks.gguf", n_layers=1, n_experts=2)
    artifact = Head.load(source)
    artifact.set_kv("qwen3moe.expert_shared_count", U32, 0)
    artifact.set_kv("qwen3moe.router_logit_softcapping", F32, 1.5)
    artifact.set_kv("qwen3moe.nextn_predict_layers", U32, 0)
    artifact.save(source)
    result = split(source=source, out_dir=tmp_path / "hooks-out")
    kvs = read_kvs(result.head_path)
    assert kvs["qwen3moe.expert_shared_count"] == 0
    assert kvs["qwen3moe.router_logit_softcapping"] == pytest.approx(1.5)
    assert kvs["qwen3moe.nextn_predict_layers"] == 0


def test_worker_and_runner_require_meta_package_for_canonical(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ff.runner import RunError, _validate_canonical_session_binding

    _, result = _canonical(tmp_path)
    monkeypatch.delenv("FF_META_PACKAGE", raising=False)
    with pytest.raises(WorkerStartupError, match="FF_META_PACKAGE"):
        _canonical_bank_binding(str(result.manifest_path.parent), [(0, 0)], "f16",
                                config_path=str(tmp_path / "unused.yaml"))
    loaded = SimpleNamespace(swarm=SimpleNamespace(model=SimpleNamespace(
        shard_root=str(result.manifest_path.parent), head_path=str(result.head_path))))
    head_meta = SimpleNamespace(artifact_contract="ff-canonical-cut-v1",
                                dense_head_id=result.manifest["dense_head_id"],
                                expert_bank_id=result.manifest["expert_bank_id"])
    with pytest.raises(RunError, match="FF_META_PACKAGE"):
        _validate_canonical_session_binding(loaded, head_meta, str(tmp_path / "unused.yaml"))


def test_runner_hashes_deployed_head_while_worker_binding_stays_remote_safe(tmp_path, monkeypatch):
    import ff_swarm
    from ff.runner import RunError, _read_head_meta, _validate_canonical_session_binding

    source, result = _canonical(tmp_path)
    deployed_head = tmp_path / "head-box" / "head.gguf_ff"
    deployed_head.parent.mkdir()
    deployed_head.write_bytes(result.head_path.read_bytes())
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(
        source, str(deployed_head), str(result.manifest_path.parent),
        meta=metadata, intercept_layers=[0, 1])
    config = write_swarm_dict(swarm, tmp_path / "swarm.yaml")
    package = create_meta_package(
        manifest_path=result.manifest_path, config_path=config,
        out_dir=tmp_path / "package")
    monkeypatch.setenv("FF_META_PACKAGE", str(package))
    loaded = ff_swarm.load_swarm(config)
    head_meta = _read_head_meta(str(deployed_head))

    damaged = bytearray(deployed_head.read_bytes())
    damaged[-1] ^= 1
    deployed_head.write_bytes(damaged)
    with pytest.raises(RunError, match="deployed head bytes"):
        _validate_canonical_session_binding(loaded, head_meta, str(config))


@pytest.mark.parametrize("mutation", ["nonexistent-lane", "nonexistent-worker", "traversal-destination"])
def test_meta_package_rejects_mutated_deployment_binding(mutation, tmp_path):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(source, str(tmp_path / "deploy/head.gguf_ff"),
                            str(tmp_path / "deploy/shards"), meta=metadata,
                            intercept_layers=[0, 1])
    config = write_swarm_dict(swarm, tmp_path / "swarm.yaml")
    package_path = create_meta_package(manifest_path=result.manifest_path, config_path=config,
                                       out_dir=tmp_path / "package")
    package = yaml.safe_load(package_path.read_text())
    placement = package["placements"][0]
    if mutation == "nonexistent-lane":
        placement["lane"] = "no-such-lane"
    elif mutation == "nonexistent-worker":
        placement["worker_node"] = "no-such-worker"
    else:
        placement["destination"] = "../evil.gguf_ff"
    package_path.write_text(yaml.safe_dump(package, sort_keys=False), encoding="utf-8")
    with pytest.raises(FFSplitError, match="meta-package|worker node"):
        validate_meta_package(package_path=package_path, manifest_path=result.manifest_path,
                              config_path=config, head_path=result.head_path)


@pytest.mark.parametrize(("source_ref", "symlink"), [
    ("../escape/head.gguf_ff", False),
    ("/escape/head.gguf_ff", False),
    ("sub/../head.gguf_ff", False),
    ("sub/head.gguf_ff", False),
    ("other.gguf_ff", False),
    ("head-link.gguf_ff", True),
])
def test_meta_package_rejects_unsafe_or_noncanonical_head_source(
        source_ref, symlink, tmp_path):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(
        source, "/srv/remote-head/head.gguf_ff", "/srv/remote-bank",
        meta=metadata, intercept_layers=[0, 1])
    config = write_swarm_dict(swarm, tmp_path / "swarm.yaml")
    package_path = create_meta_package(
        manifest_path=result.manifest_path, config_path=config,
        out_dir=tmp_path / "package")
    if symlink:
        (result.manifest_path.parent / source_ref).symlink_to(result.head_path.name)
    package = yaml.safe_load(package_path.read_text(encoding="utf-8"))
    package["head"]["source"] = source_ref
    package_path.write_text(yaml.safe_dump(package, sort_keys=False), encoding="utf-8")
    with pytest.raises(FFSplitError, match="head.source"):
        validate_meta_package(
            package_path=package_path, manifest_path=result.manifest_path,
            config_path=config, head_path=result.head_path)


def test_meta_package_rejects_lexical_traversal_from_bound_config(tmp_path):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    base = intercept_swarm(
        source, "deploy/head.gguf_ff", "deploy/shards",
        meta=metadata, intercept_layers=[0, 1])

    for field in ("model-root", "node-override", "head-path"):
        safe_config = write_swarm_dict(base, tmp_path / f"safe-{field}.yaml")
        package_path = create_meta_package(
            manifest_path=result.manifest_path, config_path=safe_config,
            out_dir=tmp_path / f"safe-package-{field}")
        package = yaml.safe_load(package_path.read_text(encoding="utf-8"))
        mutated = yaml.safe_load(safe_config.read_text(encoding="utf-8"))
        if field == "model-root":
            mutated["model"]["shard_root"] = "../escape"
            for placement in package["placements"]:
                placement["destination"] = f"../escape/{placement['source']}"
        elif field == "node-override":
            worker = mutated["boxes"][0]["nodes"][1]
            worker["shard_root"] = "../escape"
            for placement in package["placements"]:
                placement["destination"] = f"../escape/{placement['source']}"
        else:
            mutated["model"]["head_path"] = "../escape"
            package["head"]["destination"] = "../escape"
        unsafe_config = write_swarm_dict(mutated, tmp_path / f"unsafe-{field}.yaml")

        with pytest.raises(FFSplitError, match="lexical traversal"):
            create_meta_package(
                manifest_path=result.manifest_path, config_path=unsafe_config,
                out_dir=tmp_path / f"unsafe-package-{field}")

        # Rebind the package checksum to the changed config so validation must
        # recompute and reject the bound deployment paths, not fail on stale bytes.
        package["swarm_sha256"] = hashlib.sha256(unsafe_config.read_bytes()).hexdigest()
        package_path.write_text(yaml.safe_dump(package, sort_keys=False), encoding="utf-8")
        with pytest.raises(FFSplitError, match="lexical traversal"):
            validate_meta_package(
                package_path=package_path, manifest_path=result.manifest_path,
                config_path=unsafe_config, head_path=result.head_path)


def test_meta_package_allows_absolute_remote_deployment_paths(tmp_path, monkeypatch):
    source, result = _canonical(tmp_path)
    metadata = minimal_metadata(n_layers=2, n_experts=3, moe_layers=[0, 1])
    swarm = intercept_swarm(
        source, "/srv/remote-head/head.gguf_ff", "/srv/default-bank",
        meta=metadata, intercept_layers=[0, 1])
    swarm["boxes"][0]["nodes"][1]["shard_root"] = "/mnt/storage/bank"
    config = write_swarm_dict(swarm, tmp_path / "absolute-remote.yaml")
    package_path = create_meta_package(
        manifest_path=result.manifest_path, config_path=config,
        out_dir=tmp_path / "absolute-package")
    package = validate_meta_package(
        package_path=package_path, manifest_path=result.manifest_path,
        config_path=config, head_path=result.head_path)
    assert package["head"]["destination"] == "/srv/remote-head/head.gguf_ff"
    assert all(item["destination"].startswith("/mnt/storage/bank/")
               for item in package["placements"])
    monkeypatch.setenv("FF_META_PACKAGE", str(package_path))
    assert _canonical_bank_binding(
        str(result.manifest_path.parent), [(0, 0)], "f16",
        config_path=str(config)) == result.manifest["expert_bank_id"]


def test_same_box_template_uses_canonical_split_wording():
    repo = Path(__file__).resolve().parents[2]
    text = (repo / "docs/swarm-templates/same-box-ipc.yaml").read_text(encoding="utf-8")
    assert "ff model split" in text
    assert "does NOT read this swarm.yaml" in text
    assert "`ff split`" not in text
