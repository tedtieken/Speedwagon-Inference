"""Canonical, topology-independent artifact construction."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

from gguf import GGUFReader
from gguf.constants import Keys

from . import staging
from .gguf_io import canonical_source_digest
from .classify import classify_source, weight_order
from .errors import EXIT_ARGS, EXIT_SOURCE, FFSplitError
from .manifest import (ARTIFACT_CONTRACT, build_manifest, canonical_json, compute_ids,
                       serialize_manifest)
from .multipart import MultiPartReader, find_parts
from .plan import build_plan
from .source_check import check_activation_layout, check_seam_width_contract, read_source_facts
from .writers import WriteContext, write_head, write_shard

_CHUNK = 1 << 20
_NEXTN_RE = re.compile(r"^blk\.(\d+)\.nextn\.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _kv(reader, key):
    field = reader.get_field(key)
    return field.contents() if field is not None else None


def _llm(arch: str, attr: str) -> str:
    return getattr(Keys.LLM, attr).format(arch=arch)


def _detect_mtp_layers(reader) -> list[int]:
    return sorted({int(match.group(1)) for tensor in reader.tensors
                   for match in (_NEXTN_RE.match(tensor.name),) if match})


def _reject_mixed_namespace(kv_source_path: Path, src_kvs: dict) -> None:
    """Fail LOUD if ``src_kvs`` carries BOTH metadata namespaces.

    SI-056 / D-337 (metadata namespace dual-read window).
    A source mixing ``speedwagon.*`` and
    legacy ``frankenfence.*`` is invalid input — copy_source_kvs strips both, which
    would otherwise launder a mixed source into a clean cut. A legitimate stock
    source has NEITHER namespace (detect_namespace returns NS_NEW, no rejection); a
    single-namespace re-split source is likewise unaffected. ``kv_source_path`` is
    the file the KVs were read from (for the diagnostic), which for a multi-part set
    is part 1 — the part that owns the full model KV section (gap-fix-2)."""
    from .namespace import NamespaceError, detect_namespace
    try:
        detect_namespace(src_kvs)
    except NamespaceError as exc:
        raise FFSplitError(EXIT_SOURCE, f"{kv_source_path}: {exc}",
                           branch="mixed-namespace") from exc


def _open_source(source_path: Path, *, evict_consumed_parts: bool):
    from .gguf_io import read_kvs
    parts = find_parts(source_path)
    if parts is not None:
        # The one-namespace-per-artifact check must guard the multi-part branch too:
        # part 1 carries the full model KV section, so read it exactly as the
        # single-file path reads the source file, BEFORE returning the reader — else a
        # mixed multi-part source would launder into a clean cut (gap-fix-2).
        reader = MultiPartReader(parts)
        _reject_mixed_namespace(parts[0], read_kvs(parts[0]))
        return reader, list(parts)
    if evict_consumed_parts:
        raise FFSplitError(EXIT_ARGS, "--evict-consumed-parts requires a multi-part source",
                           branch="args")
    try:
        from .gguf_io import read_tensor_infos
        from .namespace import NS_NEW, NS_OLD
        # Dual-read a re-split source: prefer speedwagon.*, fall back to legacy
        # frankenfence.* (SI-056). Presence of either marks it a (ghost) head.
        # TODO(v0.2): retire the legacy frankenfence.* fallback read (SI-056; D-337 (metadata namespace dual-read window)).
        _src_kvs = read_kvs(source_path)
        _reject_mixed_namespace(source_path, _src_kvs)
        inherited_kind = _src_kvs.get(NS_NEW + "file_kind",
                                      _src_kvs.get(NS_OLD + "file_kind"))
        if inherited_kind is not None:
            infos = read_tensor_infos(source_path, copy_data=False)
            ghosts = sorted(name for name, info in infos.items() if info.data is None)
            if ghosts:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"cannot canonicalize a ghost head: {len(ghosts)} routed tensors have no "
                    "backing bytes; re-split the original complete model",
                    branch="legacy-source")
        return GGUFReader(source_path), [source_path]
    except FFSplitError:
        raise
    except Exception as exc:
        raise FFSplitError(EXIT_SOURCE, f"cannot parse source GGUF {source_path}: {exc}",
                           branch="source-parse") from exc


def _source_and_plan(source_path: Path, *, evict_consumed_parts: bool):
    reader, part_paths = _open_source(source_path,
                                     evict_consumed_parts=evict_consumed_parts)
    arch = _kv(reader, Keys.General.ARCHITECTURE)
    if not isinstance(arch, str) or not arch:
        raise FFSplitError(EXIT_SOURCE, f"{source_path}: no general.architecture KV",
                           branch="source-parse")

    mtp_layers = _detect_mtp_layers(reader)
    block_count = _kv(reader, _llm(arch, "BLOCK_COUNT"))
    n_experts = _kv(reader, _llm(arch, "EXPERT_COUNT"))
    shared_kv = _kv(reader, _llm(arch, "EXPERT_SHARED_COUNT"))
    if block_count is None or n_experts is None:
        raise FFSplitError(EXIT_SOURCE,
                           "source does not declare block_count and expert_count",
                           branch="metadata")
    n_layers = int(block_count) - len(mtp_layers)
    classification = classify_source(reader, arch, n_layers, int(n_experts), shared_kv,
                                     mtp_layers=mtp_layers)
    check_seam_width_contract(reader, arch)
    facts = read_source_facts(reader, arch, classification,
                              mtp_count=len(mtp_layers))
    required_facts = {
        "hidden_size": facts.hidden_size,
        "ffn_intermediate_size": facts.ffn_intermediate_size,
        "n_layers": facts.n_layers,
        "n_routed_experts_per_layer": facts.n_routed_experts_per_layer,
        "router_top_k": facts.router_top_k,
    }
    missing_facts = sorted(name for name, value in required_facts.items() if value is None)
    if missing_facts:
        raise FFSplitError(EXIT_SOURCE,
                           f"source is missing required canonical facts {missing_facts}",
                           branch="metadata")
    check_activation_layout(facts, classification)
    plan = build_plan(reader, classification)

    part_records = []
    for index, path in enumerate(part_paths):
        digest, canonical_size = canonical_source_digest(path)
        part_records.append(
            {"part_index": index, "size_bytes": canonical_size, "sha256": digest})
    aggregate_sha = hashlib.sha256(canonical_json(part_records)).hexdigest()
    effective_alignment = int(reader.alignment)
    source_facts = {
        "parts": part_records,
        "aggregate_sha256": aggregate_sha,
        "architecture": arch,
        "n_layers": int(facts.n_layers),
        "mtp_layers": mtp_layers,
        "moe_layers": sorted(int(layer) for layer in classification.moe_layers),
        "n_routed_experts_per_layer": int(facts.n_routed_experts_per_layer),
        "n_shared_experts_per_layer": int(
            facts.n_shared_experts_per_layer_kv
            if facts.n_shared_experts_per_layer_kv is not None else classification.n_shared
        ),
        "router_top_k": int(facts.router_top_k),
        "hidden_size": int(facts.hidden_size),
        "ffn_intermediate_size": int(facts.ffn_intermediate_size),
        "activation_fn": facts.activation_fn,
        "ffn_layout_by_layer": [
            {"layer": int(layer), "ffn_layout": classification.layer_layout(layer)}
            for layer in sorted(classification.moe_layers)
        ],
        "tensor_pattern": classification.pattern,
        "weight_dtype_or_quant": facts.weight_dtype_or_quant.lower(),
        "effective_alignment": effective_alignment,
    }
    return reader, part_paths, classification, facts, plan, source_facts


def _array_sha256(value) -> str:
    try:
        view = memoryview(value).cast("B")
    except (TypeError, BufferError):
        view = memoryview(value.tobytes(order="C"))
    digest = hashlib.sha256()
    step = 1 << 20
    for offset in range(0, len(view), step):
        digest.update(view[offset:offset + step])
    return digest.hexdigest()


def build_source_proof(reader, classification, plan, source_facts: dict) -> dict:
    """Capture the trusted source-relative inventory used for complete verification.

    The canonical tree alone can prove integrity and internal cross-binding, but it
    cannot prove that a dense source tensor was omitted and then re-signed.  This
    inventory is built from the reopened source (or the splitter's still-live source
    reader) and is deliberately not treated as self-authenticating manifest data.
    """
    ghost_set = set(plan.ghost_names)
    source_specs = {}
    for tensor in reader.tensors:
        record = {
            "n_bytes": int(tensor.n_bytes),
            "ggml_type": int(tensor.tensor_type),
        }
        if tensor.name not in ghost_set:
            record["sha256"] = _array_sha256(tensor.data)
        source_specs[tensor.name] = record
    expected_head_order = [*classification.head_tensors, *plan.ghost_names]
    if set(expected_head_order) != set(source_specs):
        raise FFSplitError(
            EXIT_SOURCE,
            "trusted source inventory does not partition exactly into head-real and head-ghost roles",
            branch="source-inventory")

    shard_specs = {}
    for spec in plan.shards:
        layout = classification.layer_layout(spec.layer)
        rows = []
        for component in weight_order(layout):
            group = classification.routed[spec.layer][component]
            tensor = group.expert_tensor(spec.expert_id)
            rows.append({
                "name": f"ffn_{component}",
                "n_bytes": int(tensor.nbytes),
                "ggml_type": int(group.ggml_type()),
                "sha256": _array_sha256(tensor),
            })
        for component in weight_order(layout):
            group = classification.routed_bias.get(spec.layer, {}).get(component)
            if group is None:
                continue
            tensor = group.expert_tensor(spec.expert_id)
            rows.append({
                "name": f"ffn_{component}_bias",
                "n_bytes": int(tensor.nbytes),
                "ggml_type": int(group.ggml_type()),
                "sha256": _array_sha256(tensor),
            })
        shard_specs[(int(spec.layer), int(spec.expert_id))] = rows

    return {
        "source_facts": source_facts,
        "head_order": expected_head_order,
        "head_specs": source_specs,
        "ghost_names": list(plan.ghost_names),
        "shards": shard_specs,
    }


def source_proof_from_path(source_path, *, evict_consumed_parts: bool = False) -> dict:
    reader, _parts, classification, _facts, plan, source_facts = _source_and_plan(
        Path(source_path), evict_consumed_parts=evict_consumed_parts)
    return build_source_proof(reader, classification, plan, source_facts)


def split_canonical(*, source, out_dir, force=False, dry_run=False,
                    checksum_manifest=False, verbose=False,
                    evict_consumed_parts=False, result_type):
    if source is None:
        raise FFSplitError(EXIT_ARGS, "--source is required", branch="args")
    if out_dir is None:
        raise FFSplitError(EXIT_ARGS, "--out is required", branch="args")
    source_path = Path(source)
    out_path = Path(out_dir)
    if out_path.is_symlink():
        raise FFSplitError(EXIT_ARGS, "canonical --out may not be a symlink",
                           branch="path-safety")
    if not source_path.exists():
        raise FFSplitError(EXIT_ARGS, f"source GGUF not found: {source_path}", branch="args")

    reader, part_paths, classification, facts, plan, source_facts = _source_and_plan(
        source_path, evict_consumed_parts=evict_consumed_parts)
    dense_head_id, expert_bank_id = compute_ids(source_facts)
    if dry_run:
        if verbose:
            import sys
            print(f"[ff split --dry-run] contract={ARTIFACT_CONTRACT} "
                  f"layers={plan.routed_layers} shards={len(plan.shards)} "
                  f"ghosts={len(plan.ghost_names)}", file=sys.stderr)
        return result_type(dry_run=True, plan=plan)

    source_proof = build_source_proof(reader, classification, plan, source_facts)
    head_path = out_path / "head.gguf_ff"
    manifest_final = out_path / "manifest.yaml"
    sidecar_final = out_path / "manifest.yaml.sha256"
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise staging.as_write_error(exc) from exc
    staging.preflight_overwrite(out_path, head_path, manifest_final, sidecar_final,
                                force=force)

    align_present = reader.get_field(Keys.General.ALIGNMENT) is not None
    ctx = WriteContext(
        arch=source_facts["architecture"], dense_head_id=dense_head_id,
        expert_bank_id=expert_bank_id,
        source_sha256=source_facts["aggregate_sha256"],
        weight_dtype_or_quant=source_facts["weight_dtype_or_quant"],
        hidden_size=source_facts["hidden_size"],
        ffn_intermediate_size=source_facts["ffn_intermediate_size"],
        activation_fn=source_facts["activation_fn"],
        source_alignment=int(reader.alignment) if align_present else None,
        n_layers=source_facts["n_layers"], mtp_layers=source_facts["mtp_layers"],
    )
    private_token = str(uuid.uuid4())
    paths = staging.stage_paths(out_path, head_path, private_token)
    quant = source_facts["weight_dtype_or_quant"]
    shard_entries = []
    shard_moves = []
    try:
        paths.staging_dir.mkdir(parents=True, exist_ok=False)
        head_counts = write_head(paths.head_staging, reader, plan, ctx)
        head_entry = {
            "file": head_path.name,
            "size_bytes": paths.head_staging.stat().st_size,
            "sha256": _sha256_file(paths.head_staging),
            **head_counts,
        }
        evict = bool(evict_consumed_parts) and len(part_paths) > 1
        part_last_use = {}
        layers_of_part = {}
        if evict:
            for index, spec in enumerate(plan.shards):
                names = (list(classification.routed_names.get(spec.layer, ())) +
                         list(classification.bias_names.get(spec.layer, ())))
                for name in names:
                    part = reader.part_index(name)
                    part_last_use[part] = index
                    layers_of_part.setdefault(part, set()).add(spec.layer)
        for spec_index, spec in enumerate(plan.shards):
            filename = f"model-layer-{spec.layer}-expert-{spec.expert_id}.{quant}.gguf_ff"
            staged = paths.staging_dir / filename
            write_shard(staged, classification, plan, spec.layer, spec.expert_id, ctx)
            layout = classification.layer_layout(spec.layer)
            tensor_names = [f"ffn_{component}" for component in weight_order(layout)]
            tensor_names.extend(
                f"ffn_{component}_bias" for component in weight_order(layout)
                if component in classification.routed_bias.get(spec.layer, {})
            )
            entry = {
                "layer": spec.layer,
                "expert_id": spec.expert_id,
                "file": filename,
                "size_bytes": staged.stat().st_size,
                "sha256": _sha256_file(staged),
                "ffn_layout": layout,
                "tensors": tensor_names,
            }
            shard_entries.append(entry)
            shard_moves.append((staged, out_path / filename))
            if evict:
                _evict_consumed(reader, classification, part_last_use, layers_of_part,
                                spec_index, verbose=verbose)

        manifest = build_manifest(
            dense_head_id=dense_head_id, expert_bank_id=expert_bank_id,
            source=source_facts, head=head_entry, shards=shard_entries)
        manifest_text = serialize_manifest(manifest)
        paths.manifest_staging.write_text(manifest_text, encoding="utf-8")
        sidecar_move = None
        if checksum_manifest:
            paths.sidecar_staging.write_text(
                hashlib.sha256(manifest_text.encode("utf-8")).hexdigest() + "\n",
                encoding="utf-8")
            sidecar_move = (paths.sidecar_staging, sidecar_final)

        _verify_staged(paths, manifest, manifest_text, source_proof)
        # A forced replacement cannot leave the old manifest completion signal in
        # place while canonical objects are being renamed. Before this unlink the
        # old set is intact; after it, any crash is visibly incomplete.
        if force:
            manifest_final.unlink(missing_ok=True)
        final_names = {entry["file"] for entry in shard_entries}
        stale_remove = (
            [path for path in out_path.glob("model-layer-*-expert-*.gguf_ff")
             if path.name not in final_names and path.is_file() and not path.is_symlink()]
            if force else []
        )
        staging.commit_split(paths, head_path, shard_moves, manifest_final,
                             sidecar_move=sidecar_move, stale_remove=stale_remove)
    except FFSplitError:
        raise
    except OSError as exc:
        raise staging.as_write_error(exc) from exc

    return result_type(
        dry_run=False, manifest=manifest, head_path=head_path,
        manifest_path=manifest_final,
        shard_paths=[out_path / entry["file"] for entry in shard_entries], plan=plan)


def _evict_consumed(reader, classification, part_last_use, layers_of_part,
                    shard_index: int, *, verbose: bool) -> None:
    import gc
    import sys

    for part in range(1, reader.n_parts):
        if reader.released(part) or part_last_use.get(part, -1) > shard_index:
            continue
        for layer in layers_of_part.get(part, ()):
            classification.routed.pop(layer, None)
            classification.routed_bias.pop(layer, None)
        dead = [name for name, index in reader._part_of.items() if index == part]
        for name in dead:
            classification.head_tensors.pop(name, None)
        reader.tensors = [tensor for tensor in reader.tensors
                          if reader._part_of[tensor.name] != part]
        gc.collect()
        reader.release_part(part, unlink=True)
        if verbose:
            print(f"[ff split] evicted consumed source part {reader.paths[part].name}",
                  file=sys.stderr)


def _verify_staged(paths, manifest: dict, manifest_text: str, source_proof: dict) -> None:
    """Reopen the complete staged tree and require source-complete verification.

    A temporary hard link gives the staged head its final canonical basename without
    copying model bytes.  Nothing is promoted unless the same verifier used by the
    CLI has parsed every GGUF, checked every binding/order, and matched the trusted
    source inventory.
    """
    from .canonical_verify import verify_canonical
    from .run import VerifyResult

    staged_head = paths.staging_dir / "head.gguf_ff"
    try:
        os.link(paths.head_staging, staged_head)
        result = verify_canonical(
            paths.manifest_staging, manifest, manifest_text,
            result_type=VerifyResult, source_proof=source_proof)
    except OSError as exc:
        raise FFSplitError(staging.EXIT_WRITE,
                           f"cannot prepare staged head for full verification: {exc}",
                           branch="write") from exc
    finally:
        staged_head.unlink(missing_ok=True)
    if not result.ok or not result.source_complete:
        details = [*result.missing, *(reason for _path, reason in result.mismatches)]
        raise FFSplitError(
            staging.EXIT_WRITE,
            f"staged canonical artifact verification failed before promotion: {details[:5]}",
            branch="write-verify")
