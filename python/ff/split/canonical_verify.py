"""Offline manifest-v3 verification for canonical artifact trees."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from gguf.constants import Keys, LlamaFileType

from .classify import FFN_LAYOUTS, layout_of, routed_disposition, weight_order
from .gguf_io import (read_kvs, read_tensor_infos, read_tensor_payload_hashes,
                      source_kv_is_admitted)
from .namespace import NamespaceError, detect_namespace
from .manifest import (ARTIFACT_CONTRACT, BOUNDARY, canonical_json, compute_ids,
                       serialize_manifest, unpack_source_facts)
from .source_check import ACTIVATION_TABLE
from ff_swarm.activation import normalize_activation

_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_KEYS = {"manifest_version", "artifact_contract", "boundary", "dense_head_id",
             "expert_bank_id", "source", "head", "shards"}
_SOURCE_KEYS = {"aggregate_sha256", "parts", "facts"}
_SOURCE_FACT_KEYS = {"architecture", "n_layers", "mtp_layers", "moe_layers",
                     "n_routed_experts_per_layer", "n_shared_experts_per_layer",
                     "router_top_k", "hidden_size", "ffn_intermediate_size",
                     "activation_fn", "ffn_layout_by_layer", "tensor_pattern",
                     "weight_dtype_or_quant", "effective_alignment"}
_HEAD_KEYS = {"file", "size_bytes", "sha256", "real_tensor_count",
              "ghost_tensor_count"}
_SHARD_KEYS = {"layer", "expert_id", "file", "size_bytes", "sha256", "ffn_layout",
               "tensors"}
# Closed metadata allowlists as bare SUFFIXES (namespace-agnostic). Dual-read
# (SI-056): the artifact's namespace is detected from the head, and the concrete
# allowlist is built with that prefix (``speedwagon.`` or legacy ``frankenfence.``).
# One namespace per artifact — a file mixing the two FAILS loudly, never passes.
_HEAD_FF_SUFFIXES = {
    "schema_version", "file_kind", "artifact_contract", "dense_head_id",
    "expert_bank_id", "source_sha256", "weight_dtype_or_quant", "n_layers",
    "mtp_layers", "ghost_tensor_names", "ghost_tensor_layers",
}
_SHARD_FF_SUFFIXES = {
    "shard_schema_version", "file_kind", "artifact_contract", "dense_head_id",
    "expert_bank_id", "source_sha256", "weight_dtype_or_quant", "layer_idx",
    "expert_id", "hidden_size", "ffn_intermediate_size", "activation_fn",
    "ffn_layout",
}


def _prefixed(suffixes, pfx: str) -> set:
    return {pfx + s for s in suffixes}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_canonical(manifest_path: Path, manifest: dict, raw_text: str, *, result_type,
                     source_proof: dict | None = None):
    complete = source_proof is not None
    res = result_type(
        ok=True,
        artifact_class=("CANONICAL/SOURCE-COMPLETE" if complete
                        else "CANONICAL/INTEGRITY-ONLY"),
        verification_level=("source-complete" if complete else "integrity-only"),
        source_complete=False,
    )

    def mismatch(path, reason):
        res.ok = False
        res.mismatches.append((str(path), reason))

    def exact_keys(value, allowed, label):
        if not isinstance(value, dict):
            mismatch(manifest_path, f"{label} must be a mapping")
            return False
        unknown = sorted(set(value) - allowed)
        missing = sorted(allowed - set(value))
        if unknown:
            mismatch(manifest_path, f"{label} has forbidden/unknown keys {unknown}")
        if missing:
            mismatch(manifest_path, f"{label} is missing required keys {missing}")
        return not unknown and not missing

    if not exact_keys(manifest, _TOP_KEYS, "manifest v3"):
        return res
    if manifest.get("manifest_version") != 3:
        mismatch(manifest_path, "canonical manifest_version must be 3")
    if manifest.get("artifact_contract") != ARTIFACT_CONTRACT:
        mismatch(manifest_path, "artifact_contract is not ff-canonical-cut-v1")
    if manifest.get("boundary") != BOUNDARY:
        mismatch(manifest_path, "boundary is not routed-experts-only-v1")
    if raw_text != serialize_manifest(manifest):
        mismatch(manifest_path, "manifest bytes are not the canonical serialization")

    source_block = manifest.get("source")
    head = manifest.get("head")
    shards = manifest.get("shards")
    if not exact_keys(source_block, _SOURCE_KEYS, "source"):
        return res
    if not exact_keys(source_block.get("facts"), _SOURCE_FACT_KEYS, "source.facts"):
        return res
    source = unpack_source_facts(source_block)
    if not exact_keys(head, _HEAD_KEYS, "head"):
        return res
    if not isinstance(shards, list):
        mismatch(manifest_path, "shards must be a list")
        return res
    for index, shard in enumerate(shards):
        if not exact_keys(shard, _SHARD_KEYS, f"shards[{index}]"):
            return res

    mtp_layers = source.get("mtp_layers")
    moe_layers = source.get("moe_layers")
    n_layers = source.get("n_layers")
    n_experts = source.get("n_routed_experts_per_layer")
    if (not isinstance(n_layers, int) or n_layers < 0 or
            not isinstance(n_experts, int) or n_experts <= 0):
        mismatch(manifest_path, "source layer/expert cardinalities must be non-negative/positive integers")
        return res
    for label, values in (("mtp_layers", mtp_layers), ("moe_layers", moe_layers)):
        if (not isinstance(values, list) or any(not isinstance(value, int) for value in values)
                or values != sorted(set(values))):
            mismatch(manifest_path, f"source.{label} must be a sorted unique integer list")
            return res
    if any(layer < n_layers for layer in mtp_layers) or any(
            layer < 0 or (layer >= n_layers and layer not in mtp_layers)
            for layer in moe_layers):
        mismatch(manifest_path, "source MoE/MTP layers violate the normalized block namespace")
        return res
    layout_rows = source.get("ffn_layout_by_layer")
    if (not isinstance(layout_rows, list) or any(
            not isinstance(row, dict) or set(row) != {"layer", "ffn_layout"}
            or not isinstance(row["layer"], int) for row in layout_rows)):
        mismatch(manifest_path, "source.ffn_layout_by_layer has invalid rows")
        return res
    layout_layers = [row["layer"] for row in layout_rows]
    if layout_layers != moe_layers or layout_layers != sorted(set(layout_layers)):
        mismatch(manifest_path, "source.ffn_layout_by_layer must cover moe_layers once in order")
        return res
    unknown_layouts = sorted({row["ffn_layout"] for row in layout_rows} - set(FFN_LAYOUTS))
    if unknown_layouts:
        mismatch(manifest_path, f"source has unknown FFN layouts {unknown_layouts}")
        return res

    parts = source.get("parts")
    if not isinstance(parts, list) or not parts:
        mismatch(manifest_path, "source.parts must be a non-empty list")
        return res
    expected_indices = list(range(len(parts)))
    indices = [part.get("part_index") for part in parts if isinstance(part, dict)]
    if indices != expected_indices or any(
        not isinstance(part, dict) or set(part) != {"part_index", "size_bytes", "sha256"}
        or not isinstance(part.get("size_bytes"), int) or part["size_bytes"] < 0
        or not isinstance(part.get("sha256"), str) or not _HEX_RE.fullmatch(part["sha256"])
        for part in parts
    ):
        mismatch(manifest_path, "source.parts is not the canonical indexed digest list")
    aggregate = hashlib.sha256(canonical_json(parts)).hexdigest()
    if source.get("aggregate_sha256") != aggregate:
        mismatch(manifest_path, "source aggregate_sha256 does not bind source.parts")
    if source_proof is not None and source_proof.get("source_facts") != source:
        mismatch(manifest_path, "manifest source facts do not match the reopened trusted source")

    try:
        head_id, bank_id = compute_ids(source)
    except Exception as exc:
        mismatch(manifest_path, f"cannot recompute canonical identities: {exc}")
        return res
    if not _ID_RE.fullmatch(str(manifest.get("dense_head_id", ""))) or manifest["dense_head_id"] != head_id:
        mismatch(manifest_path, "dense_head_id does not match the canonical source preimage")
    if not _ID_RE.fullmatch(str(manifest.get("expert_bank_id", ""))) or manifest["expert_bank_id"] != bank_id:
        mismatch(manifest_path, "expert_bank_id does not match the canonical source preimage")

    root = manifest_path.parent.resolve()

    def artifact_path(filename, label):
        if not isinstance(filename, str) or not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
            mismatch(manifest_path, f"{label} file must be one safe basename")
            return None
        candidate = manifest_path.parent / filename
        if candidate.is_symlink():
            mismatch(candidate, f"{label} is a symlink")
            return None
        try:
            candidate.resolve(strict=False).relative_to(root)
        except ValueError:
            mismatch(candidate, f"{label} escapes canonical root")
            return None
        return candidate

    def bind_file(entry, label):
        path = artifact_path(entry.get("file"), label)
        if path is None:
            return None
        if not path.exists():
            res.ok = False
            res.missing.append(str(path))
            return None
        if not path.is_file():
            mismatch(path, f"{label} is not a regular file")
            return None
        if path.stat().st_size != entry.get("size_bytes"):
            mismatch(path, f"{label} size mismatch")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not _HEX_RE.fullmatch(expected_sha) or _sha256(path) != expected_sha:
            mismatch(path, f"{label} sha256 mismatch")
        res.checked += 1
        return path

    referenced_files = {head["file"], *(entry["file"] for entry in shards)}
    extra_artifacts = sorted(
        path.name for path in manifest_path.parent.glob("*.gguf_ff")
        if path.name not in referenced_files
    )
    if extra_artifacts:
        mismatch(manifest_path, f"canonical root contains unreferenced GGUF_FF objects {extra_artifacts}")

    if head.get("file") != "head.gguf_ff":
        mismatch(manifest_path, "canonical head filename must be head.gguf_ff")

    head_path = bind_file(head, "head")
    shard_paths = [(entry, bind_file(entry, f"shard[{index}]"))
                   for index, entry in enumerate(shards)]
    if head_path is None:
        return res

    try:
        head_kvs = read_kvs(head_path)
        head_infos = read_tensor_infos(head_path, copy_data=False)
    except Exception as exc:
        mismatch(head_path, f"cannot parse canonical head: {exc}")
        return res
    arch = source["architecture"]
    # Dual-read (SI-056): the whole artifact uses ONE metadata namespace, detected
    # from the head (prefer speedwagon.*, fall back to legacy frankenfence.*). A head
    # mixing the two namespaces fails LOUDLY here and never passes; every shard must
    # then carry the SAME namespace as the head (enforced in the shard loop below).
    try:
        head_ns = detect_namespace(head_kvs)
    except NamespaceError as exc:
        mismatch(head_path, str(exc))
        return res
    head_ff_keys_allow = _prefixed(_HEAD_FF_SUFFIXES, head_ns)
    expected_common = {
        head_ns + "artifact_contract": ARTIFACT_CONTRACT,
        head_ns + "dense_head_id": head_id,
        head_ns + "expert_bank_id": bank_id,
        head_ns + "source_sha256": source["aggregate_sha256"],
        head_ns + "weight_dtype_or_quant": source["weight_dtype_or_quant"],
    }
    ff_keys = {key for key in head_kvs if key.startswith(head_ns)}
    unadmitted_head = sorted(
        key for key in head_kvs
        if not key.startswith(head_ns) and not source_kv_is_admitted(key, arch)
    )
    if unadmitted_head:
        mismatch(head_path, f"head carries unadmitted custom keys {unadmitted_head}")
    if not ff_keys <= head_ff_keys_allow:
        mismatch(head_path, f"head contains forbidden {head_ns}metadata {sorted(ff_keys - head_ff_keys_allow)}")
    for key, value in {**expected_common,
                       head_ns + "schema_version": 2,
                       head_ns + "file_kind": "head_ghost",
                       head_ns + "n_layers": source["n_layers"]}.items():
        if head_kvs.get(key) != value:
            mismatch(head_path, f"head metadata mismatch on {key}")
    if source["mtp_layers"]:
        if head_kvs.get(head_ns + "mtp_layers") != source["mtp_layers"]:
            mismatch(head_path, "head mtp_layers mismatch")
    elif head_ns + "mtp_layers" in head_kvs:
        mismatch(head_path, "empty mtp_layers must be omitted")

    ghost_inventory = head_kvs.get(head_ns + "ghost_tensor_names")
    if not isinstance(ghost_inventory, list) or len(ghost_inventory) != len(set(ghost_inventory)):
        mismatch(head_path, "head ghost_tensor_names is absent or contains duplicates")
        ghost_inventory = []
    actual_ghosts = {name for name, info in head_infos.items() if info.data is None}
    if set(ghost_inventory) != actual_ghosts:
        mismatch(head_path, "head ghost inventory does not match tensor backing")
    ghost_layer_values = []
    for name in actual_ghosts:
        match = re.match(r"^blk\.(\d+)\.", name)
        if match is None:
            mismatch(head_path, f"ghost tensor has no block namespace: {name!r}")
        else:
            ghost_layer_values.append(int(match.group(1)))
    actual_ghost_layers = sorted(set(ghost_layer_values))
    ghost_layers = head_kvs.get(head_ns + "ghost_tensor_layers")
    if ghost_layers != actual_ghost_layers or ghost_layers != source["moe_layers"]:
        mismatch(head_path, "head ghost_tensor_layers does not match routed source layers")
    if head.get("ghost_tensor_count") != len(actual_ghosts):
        mismatch(head_path, "head ghost tensor count mismatch")
    if head.get("real_tensor_count") != len(head_infos) - len(actual_ghosts):
        mismatch(head_path, "head real tensor count mismatch")

    # Re-derive every hard fact available from the reopened GGUF instead of
    # accepting a self-consistent relabeling of manifest + Speedwagon keys.
    if head_kvs.get(Keys.General.ARCHITECTURE) != arch:
        mismatch(head_path, "head general.architecture disagrees with source facts")

    def llm_key(attr):
        return getattr(Keys.LLM, attr).format(arch=arch)

    hard_kv_expectations = {
        llm_key("BLOCK_COUNT"): int(source["n_layers"]) + len(source["mtp_layers"]),
        llm_key("EXPERT_COUNT"): int(source["n_routed_experts_per_layer"]),
        llm_key("EXPERT_USED_COUNT"): int(source["router_top_k"]),
        llm_key("EMBEDDING_LENGTH"): int(source["hidden_size"]),
        llm_key("EXPERT_FEED_FORWARD_LENGTH"): int(source["ffn_intermediate_size"]),
    }
    for key, expected_value in hard_kv_expectations.items():
        if head_kvs.get(key) != expected_value:
            mismatch(head_path, f"head hard model fact mismatch on {key}")
    shared_key = llm_key("EXPERT_SHARED_COUNT")
    if shared_key in head_kvs and head_kvs[shared_key] != source["n_shared_experts_per_layer"]:
        mismatch(head_path, f"head hard model fact mismatch on {shared_key}")
    if (shared_key not in head_kvs and source["n_shared_experts_per_layer"] and
            not any("_shexp" in name or ".shared_expert" in name for name in head_infos)):
        mismatch(head_path, "head cannot substantiate claimed shared-expert count")

    effective_alignment = int(head_kvs.get(Keys.General.ALIGNMENT, 32))
    if effective_alignment != source["effective_alignment"]:
        mismatch(head_path, "head effective alignment disagrees with source facts")
    try:
        reopened_activation = normalize_activation(ACTIVATION_TABLE[arch])
    except (KeyError, ValueError):
        reopened_activation = None
    if reopened_activation != source["activation_fn"]:
        mismatch(head_path, "head architecture-implied activation disagrees with source facts")
    file_type = head_kvs.get(Keys.General.FILE_TYPE)
    if file_type is not None:
        try:
            reopened_quant = LlamaFileType(file_type).name.lower().removeprefix("mostly_")
        except (TypeError, ValueError):
            reopened_quant = None
        if reopened_quant is not None and reopened_quant != source["weight_dtype_or_quant"]:
            mismatch(head_path, "head general.file_type disagrees with source quant fact")

    routed_name_re = re.compile(
        r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps(?:\.(\d+))?\.(weight|bias)$")
    reopened_layers = set()
    components_by_layer = {}
    patterns = set()
    for name in actual_ghosts:
        match = routed_name_re.match(name)
        if match is None:
            continue
        layer = int(match.group(1))
        reopened_layers.add(layer)
        if match.group(4) == "weight":
            components_by_layer.setdefault(layer, set()).add(match.group(2))
            patterns.add("A" if match.group(3) is not None else "B")
    if sorted(reopened_layers) != source["moe_layers"]:
        mismatch(head_path, "reopened head routed layers disagree with source facts")
    reopened_layouts = []
    try:
        reopened_layouts = [
            {"layer": layer, "ffn_layout": layout_of(components_by_layer[layer])}
            for layer in sorted(components_by_layer)
        ]
    except Exception as exc:
        mismatch(head_path, f"cannot derive FFN layouts from reopened head: {exc}")
    if reopened_layouts != source["ffn_layout_by_layer"]:
        mismatch(head_path, "reopened head FFN layouts disagree with source facts")
    if len(patterns) != 1 or next(iter(patterns), None) != source["tensor_pattern"]:
        mismatch(head_path, "reopened head tensor pattern disagrees with source facts")

    if source_proof is not None:
        expected_order = source_proof.get("head_order", [])
        if list(head_infos) != expected_order:
            mismatch(head_path, "head tensor inventory/order is incomplete relative to trusted source")
        if set(actual_ghosts) != set(source_proof.get("ghost_names", [])):
            mismatch(head_path, "head ghost inventory disagrees with trusted source roles")
        try:
            head_payload_hashes = read_tensor_payload_hashes(head_path)
        except Exception as exc:
            mismatch(head_path, f"cannot hash head tensor payloads: {exc}")
            head_payload_hashes = {}
        for name, expected_spec in source_proof.get("head_specs", {}).items():
            info = head_infos.get(name)
            if info is None:
                continue
            if (info.n_bytes != expected_spec["n_bytes"] or
                    int(info.ggml_type) != expected_spec["ggml_type"]):
                mismatch(head_path, f"head tensor geometry/type differs from source for {name!r}")
            if "sha256" in expected_spec and head_payload_hashes.get(name) != expected_spec["sha256"]:
                mismatch(head_path, f"head tensor payload differs from source for {name!r}")

    namespace_layers = max([int(source["n_layers"]), *(int(x) + 1 for x in source["mtp_layers"])])
    for name, info in head_infos.items():
        role = routed_disposition(arch, name, namespace_layers)
        is_routed = role in {"routed", "routed-bias"}
        if is_routed != (info.data is None):
            mismatch(head_path, f"head role boundary mismatch for tensor {name!r} ({role})")

    expected_coords = {(int(layer), expert)
                       for layer in source["moe_layers"]
                       for expert in range(int(source["n_routed_experts_per_layer"]))}
    actual_coords = []
    layout_map = {int(item["layer"]): item["ffn_layout"]
                  for item in source["ffn_layout_by_layer"]}
    for entry, path in shard_paths:
        coordinate = (entry.get("layer"), entry.get("expert_id"))
        actual_coords.append(coordinate)
        expected_filename = (f"model-layer-{entry.get('layer')}-expert-"
                             f"{entry.get('expert_id')}.{source['weight_dtype_or_quant']}.gguf_ff")
        if entry.get("file") != expected_filename:
            mismatch(manifest_path,
                     f"shard {coordinate} filename is not canonical: {entry.get('file')!r}")
        if path is None:
            continue
        try:
            kvs = read_kvs(path)
            infos = read_tensor_infos(path, copy_data=False)
        except Exception as exc:
            mismatch(path, f"cannot parse expert shard: {exc}")
            continue
        # Dual-read (SI-056): each shard must carry exactly ONE namespace, and it
        # must be the SAME namespace the head declared — a set that mixes head and
        # shard namespaces (or mixes within a shard) fails LOUDLY.
        try:
            shard_ns = detect_namespace(kvs)
        except NamespaceError as exc:
            mismatch(path, str(exc))
            continue
        if shard_ns != head_ns:
            mismatch(path, f"shard namespace {shard_ns!r} disagrees with head namespace "
                           f"{head_ns!r} (one-namespace-per-artifact)")
            continue
        shard_ff_keys_allow = _prefixed(_SHARD_FF_SUFFIXES, shard_ns)
        ff_keys = {key for key in kvs if key.startswith(shard_ns)}
        unadmitted_shard = sorted(
            key for key in kvs
            if not key.startswith(shard_ns) and not source_kv_is_admitted(key, arch)
        )
        if unadmitted_shard:
            mismatch(path, f"shard carries unadmitted custom keys {unadmitted_shard}")
        if ff_keys != shard_ff_keys_allow:
            mismatch(path, f"shard metadata allowlist mismatch: {sorted(ff_keys ^ shard_ff_keys_allow)}")
        expected = {
            **expected_common,
            shard_ns + "shard_schema_version": 2,
            shard_ns + "file_kind": "expert_shard",
            shard_ns + "layer_idx": entry["layer"],
            shard_ns + "expert_id": entry["expert_id"],
            shard_ns + "hidden_size": source["hidden_size"],
            shard_ns + "ffn_intermediate_size": source["ffn_intermediate_size"],
            shard_ns + "activation_fn": source["activation_fn"],
            shard_ns + "ffn_layout": entry["ffn_layout"],
        }
        for key, value in expected.items():
            if kvs.get(key) != value:
                mismatch(path, f"shard metadata mismatch on {key}")
        if layout_map.get(entry["layer"]) != entry["ffn_layout"]:
            mismatch(path, "shard ffn_layout disagrees with source facts")
        names = entry.get("tensors")
        actual_order = list(infos)
        if not isinstance(names, list) or len(names) != len(set(names)) or names != actual_order:
            mismatch(path, "shard tensors list/order does not match GGUF tensor-info order")
        if any(info.data is None for info in infos.values()):
            mismatch(path, "expert shard contains a ghost tensor")
        weight_sequence = [f"ffn_{component}" for component in weight_order(entry["ffn_layout"])]
        required_weights = set(weight_sequence)
        required_biases = {name + "_bias" for name in required_weights}
        actual_names = set(infos)
        if not required_weights <= actual_names:
            mismatch(path, f"expert shard is missing required weights {sorted(required_weights - actual_names)}")
        bias_names = actual_names & required_biases
        if bias_names and bias_names != required_biases:
            mismatch(path, f"expert shard has non-uniform bias inventory {sorted(bias_names)}")
        canonical_order = weight_sequence + ([name + "_bias" for name in weight_sequence]
                                             if bias_names else [])
        if actual_order != canonical_order:
            mismatch(path, f"expert shard tensor order is non-canonical: {actual_order}")
        legal = required_weights | required_biases
        if not actual_names <= legal:
            mismatch(path, f"expert shard contains non-routed role names {sorted(actual_names - legal)}")
        if source_proof is not None:
            expected_rows = source_proof.get("shards", {}).get(
                (int(entry["layer"]), int(entry["expert_id"])))
            if expected_rows is None:
                mismatch(path, "shard coordinate is absent from trusted source inventory")
            else:
                if [row["name"] for row in expected_rows] != actual_order:
                    mismatch(path, "shard tensor inventory/order disagrees with trusted source")
                try:
                    shard_payload_hashes = read_tensor_payload_hashes(path)
                except Exception as exc:
                    mismatch(path, f"cannot hash shard tensor payloads: {exc}")
                    shard_payload_hashes = {}
                for row in expected_rows:
                    info = infos.get(row["name"])
                    if info is not None and (info.n_bytes != row["n_bytes"] or
                                             int(info.ggml_type) != row["ggml_type"]):
                        mismatch(path, f"shard tensor geometry/type differs from source for {row['name']!r}")
                    if shard_payload_hashes.get(row["name"]) != row["sha256"]:
                        mismatch(path, f"shard tensor payload differs from source for {row['name']!r}")

    if len(actual_coords) != len(set(actual_coords)):
        mismatch(manifest_path, "duplicate (layer, expert_id) shard coordinates")
    if set(actual_coords) != expected_coords:
        mismatch(manifest_path, "expert bank is not the complete canonical Cartesian roster")
    if shards != sorted(shards, key=lambda item: (item["layer"], item["expert_id"])):
        mismatch(manifest_path, "shard entries are not in canonical coordinate order")
    if source_proof is not None and set(source_proof.get("shards", {})) != expected_coords:
        mismatch(manifest_path, "trusted source shard inventory is not the complete Cartesian roster")
    if res.skipped:
        mismatch(manifest_path, "canonical verification skipped required checks")
    res.source_complete = complete and res.ok
    return res
