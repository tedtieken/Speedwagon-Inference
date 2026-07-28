"""Canonical split orchestration plus explicit manifest-v3/legacy verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .classify import FFN_LAYOUTS, logical_projection_count, weight_order
from .errors import EXIT_ARGS, FFSplitError
from .namespace import NamespaceError, detect_namespace

_CHUNK = 1 << 20


@dataclass
class SplitResult:
    dry_run: bool
    manifest: dict | None = None
    head_path: Path | None = None
    manifest_path: Path | None = None
    shard_paths: list = field(default_factory=list)
    plan: object | None = None


@dataclass
class VerifyResult:
    ok: bool
    artifact_class: str = "UNKNOWN"
    mismatches: list = field(default_factory=list)   # (path, reason)
    missing: list = field(default_factory=list)       # path
    checked: int = 0
    skipped: list = field(default_factory=list)       # (what, reason) — visible, never a legacy pass
    verification_level: str = "none"
    source_complete: bool = False


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _legacy_content_id(swarm_data: dict, source_sha256: str) -> str:
    payload = {"source_sha256": source_sha256, "swarm": swarm_data}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def split(*, swarm_path=None, source=None, head_out=None, out_dir=None,
          prefill_local=None, force=False, dry_run=False,
          checksum_manifest=False, verbose=False,
          evict_consumed_parts=False) -> SplitResult:
    """Create the topology-free canonical head and complete expert bank.

    The retired topology-coupled arguments remain named solely so old callers fail
    with an actionable migration error rather than a Python ``TypeError``.
    """
    if swarm_path is not None:
        raise FFSplitError(
            EXIT_ARGS,
            "canonical ff split does not accept --config/--swarm; pass --source and --out",
            branch="args")
    if head_out is not None:
        raise FFSplitError(
            EXIT_ARGS,
            "canonical ff split has one fixed head, <out>/head.gguf_ff; --head-out is forbidden",
            branch="args")
    if prefill_local not in (None, False):
        raise FFSplitError(
            EXIT_ARGS,
            "canonical ff split has no prefill/full/dual-head mode",
            branch="args")
    from .canonical import split_canonical
    return split_canonical(
        source=source, out_dir=out_dir, force=force, dry_run=dry_run,
        checksum_manifest=checksum_manifest, verbose=verbose,
        evict_consumed_parts=evict_consumed_parts, result_type=SplitResult)


# -- split-verify (§11) --------------------------------------------------------


def verify_manifest(manifest_path, *, source=None) -> VerifyResult:
    manifest_path = Path(manifest_path)
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        manifest = yaml.safe_load(raw_text)
    except OSError as exc:
        return VerifyResult(ok=False, missing=[str(manifest_path)],
                            mismatches=[(str(manifest_path), f"cannot read manifest: {exc}")])
    except yaml.YAMLError as exc:
        # todo-2-35: a malformed manifest is a named error, never a traceback.
        raise FFSplitError(EXIT_ARGS, f"manifest {manifest_path} is not parseable YAML: {exc}",
                           branch="manifest-parse") from exc
    if not isinstance(manifest, dict):
        raise FFSplitError(
            EXIT_ARGS,
            f"manifest {manifest_path} top-level document is not a mapping "
            f"(got {type(manifest).__name__})", branch="manifest-schema")
    if manifest.get("manifest_version") == 3 or "artifact_contract" in manifest:
        from .canonical_verify import verify_canonical
        source_proof = None
        if source is not None:
            from .canonical import source_proof_from_path
            try:
                source_proof = source_proof_from_path(source)
            except Exception as exc:
                message = exc.message if isinstance(exc, FFSplitError) else str(exc)
                return VerifyResult(
                    ok=False, artifact_class="CANONICAL/SOURCE-COMPLETE",
                    mismatches=[(str(source), f"cannot build trusted source proof: {message}")],
                    verification_level="source-complete")
        return verify_canonical(
            manifest_path, manifest, raw_text, result_type=VerifyResult,
            source_proof=source_proof)

    base = manifest_path.parent
    res = VerifyResult(ok=True, artifact_class="LEGACY/NON-CANONICAL",
                       verification_level="legacy-strict")

    head = manifest.get("head_file", {})
    if not isinstance(head, dict) or "path" not in head or "sha256" not in head:
        raise FFSplitError(
            EXIT_ARGS,
            f"manifest {manifest_path} head_file must be a mapping with path + sha256",
            branch="manifest-schema")
    _check_file(Path(head["path"]), head["sha256"], res)

    shards = manifest.get("shards", [])
    if not isinstance(shards, list):
        raise FFSplitError(EXIT_ARGS, f"manifest {manifest_path} shards must be a list",
                           branch="manifest-schema")
    for s in shards:
        if not isinstance(s, dict) or "path" not in s or "sha256" not in s:
            raise FFSplitError(
                EXIT_ARGS, f"manifest {manifest_path} shard entry must have path + sha256",
                branch="manifest-schema")
        _check_file(base / s["path"], s["sha256"], res)

    # v2 scope (ff-split v0v9 §11.x): version fields, per-shard ffn_layout ↔ inventory,
    # count fields, sidecar hash-bind, content_id recomputation.
    _verify_v2(manifest, manifest_path, base, res)

    res.ok = not res.mismatches and not res.missing and not res.skipped
    return res


_ACCEPTED_MANIFEST_VERSIONS = (1, 2)


def _head_sidecar_bytes(head_infos, pattern, layer, comp, expert, n_experts):
    """The head copy of one (layer, expert, comp) bias sidecar's bytes — the SECOND
    load-bearing copy (Condition #2 two-copy bind). Biases stay REAL in the head under
    the SOURCE tensor names: Pattern A ``blk.L.ffn_{comp}_exps.{E}.bias``; Pattern B the
    packed ``blk.L.ffn_{comp}_exps.bias`` sliced per-expert. Returns raw bytes or None
    when the head copy is absent/ghosted (itself a bind failure)."""
    if pattern == "A":
        info = head_infos.get(f"blk.{layer}.ffn_{comp}_exps.{expert}.bias")
        if info is None or info.data is None:
            return None
        return bytes(info.data)
    # Pattern B (packed) — the default when unspecified.
    info = head_infos.get(f"blk.{layer}.ffn_{comp}_exps.bias")
    if info is None or info.data is None or not n_experts:
        return None
    per = info.n_bytes // n_experts
    return bytes(info.data[expert * per:(expert + 1) * per])


def _verify_v2(manifest, manifest_path, base, res) -> None:
    import hashlib as _hashlib

    from .gguf_io import read_kvs, read_tensor_infos

    def bad(path, reason):
        res.mismatches.append((str(path), reason))

    mv = manifest.get("manifest_version")
    if mv not in _ACCEPTED_MANIFEST_VERSIONS:
        bad(manifest_path, f"manifest_version={mv!r} not in {_ACCEPTED_MANIFEST_VERSIONS}")
    is_v2_manifest = (mv == 2)

    # -- head copy: schema parse + tensor infos for the two-copy sidecar bind (F3). --
    head = manifest.get("head_file", {})
    head_path = Path(head["path"]) if head.get("path") else None
    head_infos = None
    if head_path is not None and head_path.exists():
        try:
            hkv = read_kvs(head_path)
            # Dual-read: prefer speedwagon.*, fall back to legacy frankenfence.*;
            # a mixed-namespace head is fatal (one-namespace-per-artifact, SI-056).
            # TODO(v0.2): retire the legacy frankenfence.* fallback read (SI-056; D-337 (metadata namespace dual-read window)).
            try:
                hpfx = detect_namespace(hkv)
            except NamespaceError as exc:
                bad(head_path, str(exc))
                hpfx = None
            if hpfx is not None:
                hsv = hkv.get(hpfx + "schema_version")
                if hsv not in _ACCEPTED_MANIFEST_VERSIONS:
                    bad(head_path, f"head {hpfx}schema_version={hsv!r} not in "
                                   f"{_ACCEPTED_MANIFEST_VERSIONS}")
            head_infos = read_tensor_infos(head_path)
        except Exception as exc:   # noqa: BLE001
            bad(head_path, f"unreadable head for v2 checks: {exc}")

    src_summary = manifest.get("source", {}).get("gguf_metadata_summary", {})
    n_experts = src_summary.get("n_routed_experts_per_layer")
    pattern = src_summary.get("pattern")

    layer_layouts: dict = {}          # layer -> {declared layouts}  (cross-shard agreement)
    layer_sidecar_keysets: dict = {}  # layer -> {frozenset(sidecar keys) per expert}

    for s in manifest.get("shards", []):
        sp = base / s["path"]
        if not sp.exists():
            continue   # already recorded missing by the hash pass
        try:
            kv = read_kvs(sp)
            infos = read_tensor_infos(sp)
        except Exception as exc:   # noqa: BLE001
            bad(sp, f"unreadable shard for v2 checks: {exc}")
            continue
        # Dual-read: prefer speedwagon.*, fall back to legacy frankenfence.* (SI-056).
        # TODO(v0.2): retire the legacy frankenfence.* fallback read (SI-056; D-337 (metadata namespace dual-read window)).
        try:
            spfx = detect_namespace(kv)
        except NamespaceError as exc:
            bad(sp, str(exc))
            continue
        # One-namespace-per-artifact-SET (SI-056/D-337 (metadata namespace dual-read window)): the head and every shard of a
        # manifest must share ONE namespace. A legacy-head + new-shard (or the reverse)
        # is a smuggled mixed set — fail loud rather than let the dual reader paper over it.
        if hpfx is not None and spfx != hpfx:
            bad(sp, f"shard metadata namespace {spfx!r} disagrees with head namespace "
                    f"{hpfx!r} (a manifest must be single-namespace, SI-056/D-337 (metadata namespace dual-read window))")
        ssv = kv.get(spfx + "shard_schema_version")
        if ssv not in _ACCEPTED_MANIFEST_VERSIONS:
            bad(sp, f"shard_schema_version={ssv!r} not in {_ACCEPTED_MANIFEST_VERSIONS}")
        v2_shard = (ssv == 2)
        L = s.get("layer")
        # ffn_layout ↔ tensor inventory (structural derivation is the source of truth).
        layout_kv = kv.get(spfx + "ffn_layout")
        if v2_shard and layout_kv is None:
            bad(sp, f"v2 shard missing required {spfx}ffn_layout")
        if layout_kv is not None:
            layer_layouts.setdefault(L, set()).add(layout_kv)
            expected_w = {f"ffn_{c}" for c in weight_order(layout_kv)} \
                if layout_kv in FFN_LAYOUTS else None
            if expected_w is None:
                bad(sp, f"ffn_layout={layout_kv!r} is not a known layout")
            else:
                actual_w = {n for n in infos
                            if not (n.endswith("_bias") or n.endswith("_scale"))}
                if actual_w != expected_w:
                    bad(sp, f"ffn_layout={layout_kv!r} contradicts weight inventory "
                            f"{sorted(actual_w)} (expected {sorted(expected_w)})")
        # F3: at v2 the manifest layout/count fields are REQUIRED — absence is a
        # verify FAILURE, not a None-pass (the old `not in (None, x)` let a stripped
        # manifest through). v1 shard entries keep the fields optional.
        require_fields = is_v2_manifest or v2_shard
        m_layout = s.get("ffn_layout")
        if require_fields and m_layout is None:
            bad(sp, "manifest shard entry missing required v2 field 'ffn_layout'")
        elif m_layout is not None and layout_kv is not None and m_layout != layout_kv:
            bad(sp, f"manifest ffn_layout={m_layout!r} != shard {layout_kv!r}")
        if layout_kv in FFN_LAYOUTS:
            pw = len(weight_order(layout_kv))
            lp = logical_projection_count(layout_kv)
            m_pw = s.get("physical_weight_tensor_count")
            m_lp = s.get("logical_projection_count")
            if require_fields and m_pw is None:
                bad(sp, "manifest shard entry missing required v2 field "
                        "'physical_weight_tensor_count'")
            elif m_pw is not None and m_pw != pw:
                bad(sp, f"manifest physical_weight_tensor_count={m_pw} != {pw}")
            if require_fields and m_lp is None:
                bad(sp, "manifest shard entry missing required v2 field "
                        "'logical_projection_count'")
            elif m_lp is not None and m_lp != lp:
                bad(sp, f"manifest logical_projection_count={m_lp} != {lp}")
        # sidecar hash-bind (§3.3 / Condition #2): the ONE recorded content hash binds
        # BOTH copies — the shard tensor AND the head slice. Recompute both.
        sidecars = s.get("sidecars") or {}
        layer_sidecar_keysets.setdefault(L, set()).add(frozenset(sidecars))
        E = s.get("expert_id")
        for tname, want_sha in sidecars.items():
            comp = tname[len("ffn_"):-len("_bias")] if tname.startswith("ffn_") \
                and tname.endswith("_bias") else None
            # shard copy
            info = infos.get(tname)
            if info is None or info.data is None:
                bad(sp, f"sidecar {tname!r} recorded in manifest but absent/ghost in shard")
            else:
                got = _hashlib.sha256(bytes(info.data)).hexdigest()
                if got != want_sha:
                    bad(sp, f"sidecar hash-bind broken (shard copy) for {tname!r} (manifest "
                            f"{want_sha[:12]}… != shard {got[:12]}…)")
            # head copy (the two-copy bind — the leg the old verify never checked).
            if comp is None:
                bad(sp, f"sidecar name {tname!r} is not ffn_<comp>_bias — cannot bind head copy")
            elif head_infos is None:
                bad(sp, f"cannot verify head copy of {tname!r}: head unreadable/absent")
            else:
                hbytes = _head_sidecar_bytes(head_infos, pattern, L, comp, E, n_experts)
                if hbytes is None:
                    bad(head_path or sp,
                        f"head copy of sidecar {tname!r} (layer {L} expert {E}) absent/ghosted "
                        f"— two-copy bind cannot be verified")
                else:
                    hgot = _hashlib.sha256(hbytes).hexdigest()
                    if hgot != want_sha:
                        bad(head_path or sp, f"sidecar hash-bind broken (head copy) for {tname!r} "
                            f"layer {L} expert {E} (manifest {want_sha[:12]}… != head "
                            f"{hgot[:12]}…)")

    # cross-shard layout agreement per layer (§3.2.2: every shard of a layer agrees).
    for L, layouts in layer_layouts.items():
        if len(layouts) > 1:
            bad(manifest_path, f"layer {L}: shards disagree on ffn_layout {sorted(layouts)} "
                               f"(same-layer cross-shard layout must agree)")
    # sidecar presence uniformity per layer (§3.2: uniform across a layer's experts).
    for L, keysets in layer_sidecar_keysets.items():
        if len(keysets) > 1:
            bad(manifest_path, f"layer {L}: sidecar presence not uniform across experts "
                               f"{[sorted(k) for k in keysets]}")

    # content_id recomputation (SI-003): re-read the swarm.yaml the manifest names and
    # recompute; a drift means the manifest's content address does not match its inputs.
    recorded = manifest.get("content_id")
    swarm_block = manifest.get("swarm_yaml", {})
    source_block = manifest.get("source", {})
    swarm_path = swarm_block.get("path")
    source_sha = source_block.get("sha256")
    if recorded and swarm_path and source_sha and Path(swarm_path).exists():
        try:
            swarm_data = yaml.safe_load(Path(swarm_path).read_bytes())
            recomputed = _legacy_content_id(swarm_data, source_sha)
            if recomputed != recorded:
                bad(manifest_path, f"content_id recomputation drift: manifest {recorded[:20]}… "
                                   f"!= recomputed {recomputed[:20]}…")
        except Exception as exc:   # noqa: BLE001
            bad(manifest_path, f"content_id recomputation failed: {exc}")
    else:
        # Opus fold: a skipped content_id recomputation is VISIBLE + counted, never a
        # silent pass (the swarm.yaml the manifest names is not resolvable on this box).
        res.skipped.append((str(manifest_path),
                            "content_id recomputation SKIPPED (swarm.yaml path not resolvable "
                            "on this box or content_id/source_sha absent)"))


def _check_file(path: Path, expected_sha: str, res: VerifyResult) -> None:
    res.checked += 1
    if not path.exists():
        res.missing.append(str(path))
        return
    if _sha256_file(path) != expected_sha:
        res.mismatches.append((str(path), "sha256 mismatch"))
