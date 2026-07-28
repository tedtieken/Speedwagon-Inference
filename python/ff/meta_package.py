"""Reversible deployment meta-package generation for canonical model sets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

import ff_swarm
from ff.split import verify_manifest
from ff.split.errors import EXIT_ARGS, EXIT_SWARM, FFSplitError
from ff.split.manifest import ARTIFACT_CONTRACT, unpack_source_facts


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _reject_lexical_traversal(value: str, field: str) -> None:
    """Reject ``..`` in deployment paths without forbidding absolute remote paths."""
    if not isinstance(value, str):
        raise FFSplitError(EXIT_SWARM, f"{field} must be a string",
                           branch="path-safety")
    if ".." in Path(value).parts:
        raise FFSplitError(EXIT_SWARM, f"{field} contains lexical traversal",
                           branch="path-safety")


def _validate_bound_paths(loaded) -> None:
    model = loaded.swarm.model
    _reject_lexical_traversal(model.shard_root, "model.shard_root")
    _reject_lexical_traversal(model.head_path, "model.head_path")
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            if node.shard_root is not None:
                _reject_lexical_traversal(
                    node.shard_root, f"node {node.name!r} shard_root")


def _anchored(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _validate_canonical_source_ref(value, canonical_root: Path, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise FFSplitError(EXIT_ARGS, f"{field} must be a non-empty relative path",
                           branch="meta-package-binding")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise FFSplitError(EXIT_ARGS, f"{field} is not a safe relative canonical object path",
                           branch="meta-package-binding")
    candidate = canonical_root / path
    if candidate.is_symlink() or not _inside(candidate, canonical_root):
        raise FFSplitError(EXIT_ARGS, f"{field} escapes canonical object binding",
                           branch="meta-package-binding")


def validate_meta_package(*, package_path, manifest_path, config_path=None,
                          head_path=None) -> dict:
    """Cross-bind one deployment package to exact manifest/config/head bytes."""
    package_path = Path(package_path)
    manifest_path = Path(manifest_path)
    try:
        package = yaml.safe_load(package_path.read_bytes())
        manifest_bytes = manifest_path.read_bytes()
        manifest = yaml.safe_load(manifest_bytes)
    except Exception as exc:
        raise FFSplitError(EXIT_ARGS, f"cannot read deployment binding: {exc}",
                           branch="meta-package-binding") from exc
    if not isinstance(package, dict) or not isinstance(manifest, dict):
        raise FFSplitError(EXIT_ARGS, "meta-package/manifest must be mappings",
                           branch="meta-package-binding")
    expected = {
        "meta_package_version": 1,
        "artifact_contract": ARTIFACT_CONTRACT,
        "dense_head_id": manifest.get("dense_head_id"),
        "expert_bank_id": manifest.get("expert_bank_id"),
        "canonical_manifest_sha256": _sha256(manifest_bytes),
    }
    for key, value in expected.items():
        if package.get(key) != value:
            raise FFSplitError(EXIT_ARGS, f"meta-package mismatch on {key}",
                               branch="meta-package-binding")
    if config_path is None:
        raise FFSplitError(EXIT_ARGS, "meta-package validation requires config_path",
                           branch="meta-package-binding")
    config_path = Path(config_path)
    if package.get("swarm_sha256") != _sha256(config_path.read_bytes()):
        raise FFSplitError(EXIT_ARGS, "meta-package swarm_sha256 does not bind this swarm.yaml",
                           branch="meta-package-binding")
    head = package.get("head")
    manifest_head = manifest.get("head", {})
    if not isinstance(head, dict) or head.get("object_sha256") != manifest_head.get("sha256"):
        raise FFSplitError(EXIT_ARGS, "meta-package head hash does not match canonical manifest",
                           branch="meta-package-binding")
    _validate_canonical_source_ref(
        head.get("source"), manifest_path.parent, "meta-package head.source")
    if head.get("source") != manifest_head.get("file"):
        raise FFSplitError(EXIT_ARGS,
                           "meta-package head.source does not match canonical manifest head.file",
                           branch="meta-package-binding")
    if head_path is not None:
        try:
            actual_head_sha = _sha256(Path(head_path).read_bytes())
        except OSError as exc:
            raise FFSplitError(EXIT_ARGS, f"cannot hash deployed canonical head: {exc}",
                               branch="meta-package-binding") from exc
        if actual_head_sha != head.get("object_sha256"):
            raise FFSplitError(EXIT_ARGS, "deployed head bytes do not match meta-package/manifest",
                               branch="meta-package-binding")

    try:
        loaded = ff_swarm.load_swarm(config_path)
    except ff_swarm.SwarmValidationError as exc:
        raise FFSplitError(EXIT_SWARM, f"swarm.yaml validation failed: {exc}",
                           branch="swarm") from exc
    _validate_bound_paths(loaded)

    lane_to_node = {}
    nodes = {}
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            nodes[node.name] = node
            for lane in node.lanes:
                if node.role != "worker":
                    raise FFSplitError(EXIT_SWARM,
                                       f"lane {lane.name!r} does not belong to a worker node",
                                       branch="canonical-placement")
                lane_to_node[lane.name] = node
    if head.get("destination") != loaded.swarm.model.head_path:
        raise FFSplitError(EXIT_ARGS,
                           "meta-package head destination does not match swarm.yaml",
                           branch="meta-package-binding")

    source = unpack_source_facts(manifest["source"])
    expected_coords = {
        (int(entry["layer"]), int(entry["expert_id"])): entry
        for entry in manifest.get("shards", [])
        if int(entry["layer"]) < int(source["n_layers"])
    }
    placements = package.get("placements")
    if not isinstance(placements, list):
        raise FFSplitError(EXIT_ARGS, "meta-package placements must be a list",
                           branch="meta-package-binding")
    actual = {}
    for placement in placements:
        if not isinstance(placement, dict):
            raise FFSplitError(EXIT_ARGS, "meta-package placement must be a mapping",
                               branch="meta-package-binding")
        coordinate = (placement.get("layer"), placement.get("expert_id"))
        if coordinate in actual:
            raise FFSplitError(EXIT_ARGS, f"duplicate meta-package coordinate {coordinate}",
                               branch="meta-package-binding")
        actual[coordinate] = placement
    if set(actual) != set(expected_coords):
        raise FFSplitError(EXIT_ARGS, "meta-package roster does not match canonical manifest",
                           branch="meta-package-binding")
    for coordinate, placement in actual.items():
        entry = expected_coords[coordinate]
        if (placement.get("object_sha256") != entry.get("sha256") or
                placement.get("source") != entry.get("file")):
            raise FFSplitError(EXIT_ARGS,
                               f"meta-package object binding mismatch at {coordinate}",
                               branch="meta-package-binding")
        expected_lane = loaded.placement.assignments.get(coordinate)
        if expected_lane is None:
            raise FFSplitError(EXIT_SWARM,
                               f"coordinate {coordinate} has no lane assignment in swarm.yaml",
                               branch="canonical-placement")
        if expected_lane not in lane_to_node:
            raise FFSplitError(EXIT_SWARM,
                               f"lane {expected_lane!r} does not exist in swarm.yaml",
                               branch="canonical-placement")
        node = lane_to_node[expected_lane]
        if placement.get("lane") != expected_lane:
            raise FFSplitError(EXIT_ARGS,
                               f"meta-package lane mismatch at {coordinate}",
                               branch="meta-package-binding")
        if placement.get("worker_node") not in nodes:
            raise FFSplitError(EXIT_SWARM,
                               f"worker node {placement.get('worker_node')!r} does not exist in swarm.yaml",
                               branch="canonical-placement")
        if placement.get("worker_node") != node.name:
            raise FFSplitError(EXIT_ARGS,
                               f"meta-package worker_node mismatch at {coordinate}",
                               branch="meta-package-binding")
        shard_root = Path(node.effective_shard_root(loaded.swarm.model.shard_root))
        expected_destination = str(shard_root / entry["file"])
        if placement.get("destination") != expected_destination:
            raise FFSplitError(EXIT_ARGS,
                               f"meta-package destination mismatch at {coordinate}",
                               branch="meta-package-binding")
        destination = Path(placement["destination"])
        if not _inside(_anchored(destination), _anchored(shard_root)):
            raise FFSplitError(EXIT_ARGS,
                               f"meta-package destination escapes worker shard root at {coordinate}",
                               branch="meta-package-binding")
    return package


def create_meta_package(*, manifest_path, config_path, out_dir) -> Path:
    manifest_path = Path(manifest_path)
    config_path = Path(config_path)
    out_dir = Path(out_dir)
    if not manifest_path.is_file():
        raise FFSplitError(EXIT_ARGS, f"canonical manifest not found: {manifest_path}",
                           branch="args")
    if not config_path.is_file():
        raise FFSplitError(EXIT_ARGS, f"swarm.yaml not found: {config_path}", branch="args")

    canonical_root = manifest_path.parent.resolve()
    if out_dir.is_symlink():
        raise FFSplitError(EXIT_ARGS, "meta-package output directory may not be a symlink",
                           branch="path-safety")
    if _inside(out_dir, canonical_root):
        raise FFSplitError(EXIT_ARGS,
                           "meta-package output must be outside the canonical artifact root",
                           branch="path-safety")
    verification = verify_manifest(manifest_path)
    if not verification.ok or verification.artifact_class != "CANONICAL/INTEGRITY-ONLY":
        raise FFSplitError(EXIT_ARGS,
                           "manifest is not an integrity-verified canonical artifact set",
                           branch="canonical-verify")

    manifest_bytes = manifest_path.read_bytes()
    manifest = yaml.safe_load(manifest_bytes)
    swarm_bytes = config_path.read_bytes()
    try:
        loaded = ff_swarm.load_swarm(config_path)
    except ff_swarm.SwarmValidationError as exc:
        codes = ", ".join(sorted({issue.code for issue in exc.issues}))
        raise FFSplitError(EXIT_SWARM, f"swarm.yaml validation failed [{codes}]",
                           branch="swarm") from exc
    _validate_bound_paths(loaded)

    source = unpack_source_facts(manifest["source"])
    meta = loaded.swarm.model.metadata
    fact_pairs = {
        "hidden_size": (source["hidden_size"], meta.hidden_size),
        "ffn_intermediate_size": (source["ffn_intermediate_size"], meta.ffn_intermediate_size),
        "activation_fn": (source["activation_fn"], meta.activation_fn),
        "weight_dtype_or_quant": (source["weight_dtype_or_quant"], meta.weight_dtype_or_quant.lower()),
        "n_layers": (source["n_layers"], meta.n_layers),
        "n_routed_experts_per_layer": (source["n_routed_experts_per_layer"], meta.n_routed_experts_per_layer),
        "n_shared_experts_per_layer": (source["n_shared_experts_per_layer"], meta.n_shared_experts_per_layer),
        "router_top_k": (source["router_top_k"], meta.router_top_k),
    }
    for name, (canonical, deployment) in fact_pairs.items():
        if canonical != deployment:
            raise FFSplitError(EXIT_SWARM,
                               f"canonical/swarm model fact mismatch on {name}: "
                               f"{canonical!r} != {deployment!r}", branch="metadata")

    main_moe = {int(layer) for layer in source["moe_layers"]
                if int(layer) < int(source["n_layers"])}
    if main_moe != set(meta.moe_layers):
        raise FFSplitError(EXIT_SWARM,
                           "canonical/swarm main-stack moe_layers mismatch",
                           branch="metadata")
    if loaded.swarm.operational.prefill_local:
        raise FFSplitError(EXIT_SWARM,
                           "canonical sessions forbid operational.prefill_local",
                           branch="canonical-placement")
    not_intercept = sorted(layer for layer in main_moe
                           if loaded.placement.layer_modes.get(layer) != "intercept")
    if not_intercept:
        raise FFSplitError(EXIT_SWARM,
                           f"canonical sessions require every main-stack MoE layer to "
                           f"intercept; non-intercept layers={not_intercept}",
                           branch="canonical-placement")

    expected = {(layer, expert)
                for layer in main_moe
                for expert in range(int(source["n_routed_experts_per_layer"]))}
    assignments = loaded.placement.assignments
    if set(assignments) != expected:
        missing = sorted(expected - set(assignments))
        extra = sorted(set(assignments) - expected)
        raise FFSplitError(EXIT_SWARM,
                           f"canonical assignment roster must be exact; missing={missing} extra={extra}",
                           branch="canonical-placement")
    if any(layer in set(source["mtp_layers"]) for layer, _ in assignments):
        raise FFSplitError(EXIT_SWARM, "MTP execution is post-v0", branch="mtp-placement")

    lane_to_node = {}
    nodes = {}
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            nodes[node.name] = node
            for lane in node.lanes:
                if node.role != "worker":
                    raise FFSplitError(EXIT_SWARM,
                                       f"lane {lane.name!r} does not belong to a worker node",
                                       branch="canonical-placement")
                lane_to_node[lane.name] = node

    shards_by_coordinate = {
        (entry["layer"], entry["expert_id"]): entry for entry in manifest["shards"]
    }
    placements = []
    for coordinate in sorted(expected):
        lane = assignments[coordinate]
        node = lane_to_node.get(lane)
        if node is None:
            raise FFSplitError(EXIT_SWARM, f"assignment lane {lane!r} has no worker node",
                               branch="canonical-placement")
        shard = shards_by_coordinate.get(coordinate)
        if shard is None:
            raise FFSplitError(EXIT_ARGS, f"manifest lacks shard coordinate {coordinate}",
                               branch="canonical-verify")
        destination = str(Path(node.effective_shard_root(loaded.swarm.model.shard_root)) /
                          shard["file"])
        placements.append({
            "layer": coordinate[0],
            "expert_id": coordinate[1],
            "object_sha256": shard["sha256"],
            "lane": lane,
            "worker_node": node.name,
            "source": shard["file"],
            "destination": destination,
        })

    package = {
        "meta_package_version": 1,
        "artifact_contract": ARTIFACT_CONTRACT,
        "dense_head_id": manifest["dense_head_id"],
        "expert_bank_id": manifest["expert_bank_id"],
        "canonical_manifest_sha256": _sha256(manifest_bytes),
        "swarm_sha256": _sha256(swarm_bytes),
        "head": {
            "object_sha256": manifest["head"]["sha256"],
            "source": manifest["head"]["file"],
            "destination": loaded.swarm.model.head_path,
        },
        "placements": placements,
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        final = out_dir / "meta-package.yaml"
        if final.exists():
            raise FFSplitError(EXIT_ARGS, f"refusing to overwrite {final}", branch="overwrite")
        temporary = out_dir / ".meta-package.yaml.tmp"
        if temporary.exists() or temporary.is_symlink():
            raise FFSplitError(EXIT_ARGS, f"refusing unsafe stale temporary {temporary}",
                               branch="path-safety")
        temporary.write_text(yaml.safe_dump(package, sort_keys=False, allow_unicode=True),
                             encoding="utf-8")
        temporary.replace(final)
    except FFSplitError:
        raise
    except OSError as exc:
        raise FFSplitError(5, f"cannot write meta-package: {exc}", branch="write") from exc
    return final
