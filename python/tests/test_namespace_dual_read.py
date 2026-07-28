"""SI-056 GGUF metadata namespace rename — dual-read window gates.

The namespace renamed ``frankenfence.*`` -> ``speedwagon.*`` under a write-new /
read-both-INTERNAL contract:

  * WRITERS emit ONLY ``speedwagon.*`` (a legacy key must never appear on a fresh cut).
  * READERS accept BOTH namespaces, preferring ``speedwagon.`` and falling back to
    legacy ``frankenfence.`` — every RESTAMP-NOTHING legacy set must keep loading.
  * A single artifact must use exactly ONE namespace — mixing is fatal (fail-loud
    one-namespace-per-artifact), never a silent pass.
  * ``source_sha256`` strips BOTH namespaces so source identity is invariant across
    the rename.

TODO(v0.2): once every in-use artifact set is re-cut on ``speedwagon.*`` keys the
legacy-namespace reader retires (SI-056; D-337 (metadata namespace dual-read window)) and these legacy-accept cases flip
to legacy-reject.
"""

from __future__ import annotations

import pytest

from ff.runner import RunError, _read_head_meta
from ff.split import split, verify_manifest
from ff.split.gguf_io import canonical_source_digest, read_kvs
from ff.split.namespace import NS_NEW, NS_OLD, NamespaceError, detect_namespace
from ff_backends.base import BackendLoadError
from ff_backends.shard_io import read_shard_metadata

from _split_helpers import build_gguf
from ff42_negatives import STRING, Head
from synthetic_shards import write_expert_shard

pytestmark = pytest.mark.filterwarnings("ignore")

NEW = "speedwagon."
OLD = "frankenfence."


def _canonical(tmp_path, **kwargs):
    source = build_gguf(tmp_path / "source.gguf", n_layers=2, n_experts=3, **kwargs)
    result = split(source=source, out_dir=tmp_path / "canonical")
    return source, result


def _ns_keys(kvs, prefix):
    return {k for k in kvs if k.startswith(prefix)}


# --------------------------------------------------------------------------- #
# detect_namespace unit contract
# --------------------------------------------------------------------------- #
def test_detect_namespace_contract():
    assert detect_namespace(["speedwagon.file_kind", "general.arch"]) == NS_NEW
    assert detect_namespace(["frankenfence.file_kind", "general.arch"]) == NS_OLD
    assert detect_namespace(["general.arch"]) == NS_NEW          # none -> new default
    with pytest.raises(NamespaceError):
        detect_namespace(["speedwagon.file_kind", "frankenfence.file_kind"])
    assert (NS_NEW, NS_OLD) == ("speedwagon.", "frankenfence.")


# --------------------------------------------------------------------------- #
# WRITER never emits a legacy key
# --------------------------------------------------------------------------- #
def test_writer_emits_only_new_namespace(tmp_path):
    _, result = _canonical(tmp_path)
    canonical = tmp_path / "canonical"
    files = [canonical / "head.gguf_ff"] + sorted(canonical.glob("model-layer-*.gguf_ff"))
    assert len(files) >= 2
    for path in files:
        kvs = read_kvs(path)
        assert _ns_keys(kvs, NEW), f"{path.name} carries no speedwagon.* keys"
        assert not _ns_keys(kvs, OLD), f"{path.name} leaked legacy keys: {_ns_keys(kvs, OLD)}"
    # sanity: the fresh cut verifies through the dual reader
    assert verify_manifest(result.manifest_path).ok


# --------------------------------------------------------------------------- #
# READER accepts a legacy-namespace artifact (RESTAMP NOTHING)
# --------------------------------------------------------------------------- #
def _cut_legacy(tmp_path, monkeypatch):
    """Cut a whole canonical set on LEGACY keys by flipping the writer constant."""
    import ff.split.writers as writers
    monkeypatch.setattr(writers, "FF", OLD)
    return _canonical(tmp_path)


def test_canonical_verify_accepts_legacy_namespace(tmp_path, monkeypatch):
    _, result = _cut_legacy(tmp_path, monkeypatch)
    head_kvs = read_kvs(tmp_path / "canonical" / "head.gguf_ff")
    assert _ns_keys(head_kvs, OLD) and not _ns_keys(head_kvs, NEW)
    good = verify_manifest(result.manifest_path)
    assert good.ok, good.mismatches


def test_runner_head_meta_reads_legacy_and_rejects_mixed(tmp_path, monkeypatch):
    _cut_legacy(tmp_path, monkeypatch)
    head = tmp_path / "canonical" / "head.gguf_ff"
    meta = _read_head_meta(str(head))         # dual-read: legacy accepted
    assert meta.file_kind == "head_ghost"
    # Inject a NEW-namespace key beside the legacy set -> mixed -> fatal.
    edited = Head.load(head)
    edited.set_kv(NEW + "file_kind", STRING, b"head_ghost")
    edited.save(head)
    with pytest.raises(RunError, match="namespace"):
        _read_head_meta(str(head))


def test_canonical_verify_rejects_mixed_namespace(tmp_path):
    _, result = _canonical(tmp_path)
    head = tmp_path / "canonical" / "head.gguf_ff"
    edited = Head.load(head)
    edited.set_kv(OLD + "file_kind", STRING, b"head_ghost")   # legacy key beside speedwagon.*
    edited.save(head)
    # re-sign the head entry so verify fails on the NAMESPACE rule, not the sha.
    import hashlib
    import yaml
    manifest = yaml.safe_load(result.manifest_path.read_text())
    manifest["head"]["size_bytes"] = head.stat().st_size
    manifest["head"]["sha256"] = hashlib.sha256(head.read_bytes()).hexdigest()
    result.manifest_path.write_text(yaml.safe_dump(manifest))
    bad = verify_manifest(result.manifest_path)
    assert not bad.ok
    assert any("namespace" in reason for _, reason in bad.mismatches), bad.mismatches


# --------------------------------------------------------------------------- #
# shard reader (worker side) — legacy accepted, mixed rejected
# --------------------------------------------------------------------------- #
def test_shard_io_reads_legacy_and_rejects_mixed(tmp_path):
    legacy = write_expert_shard(tmp_path / "legacy", layer=0, expert=0, hidden=8,
                                inter=16, schema_version=2, ffn_layout="gated_separate",
                                key_namespace=OLD)
    meta = read_shard_metadata(legacy.path)            # dual-read: legacy accepted
    assert meta.hidden_size == 8 and meta.file_kind == "expert_shard"

    mixed = write_expert_shard(tmp_path / "mixed", layer=0, expert=0, hidden=8,
                               inter=16, schema_version=2, ffn_layout="gated_separate",
                               extra_kvs={OLD + "file_kind": "expert_shard"})
    with pytest.raises(BackendLoadError, match="namespace"):
        read_shard_metadata(mixed.path)


# --------------------------------------------------------------------------- #
# source identity strips BOTH namespaces (the researcher's regression)
# --------------------------------------------------------------------------- #
def test_source_digest_strips_both_namespaces(tmp_path):
    base = build_gguf(tmp_path / "src.gguf", n_layers=2, n_experts=3)
    baseline = canonical_source_digest(base)[0]

    def _with_inherited(prefix, name):
        edited = Head.load(base)
        edited.set_kv(prefix + "file_kind", STRING, b"head_ghost")
        edited.set_kv(prefix + "source_sha256", STRING, b"0" * 64)
        out = tmp_path / name
        edited.save(out)
        return canonical_source_digest(out)[0]

    assert _with_inherited(NEW, "with_new.gguf") == baseline
    assert _with_inherited(OLD, "with_old.gguf") == baseline


# --------------------------------------------------------------------------- #
# rename-ff gap-fix (GPT M1): one-namespace-per-artifact-SET across shards.
# Each shard is single-namespace already; a legacy-expert-0 + new-expert-1 BANK must
# fail loud rather than load silently. (Red-before: validate_cross_shard ignored ns.)
# --------------------------------------------------------------------------- #
def _shard(d, expert, ns):
    return write_expert_shard(d, layer=0, expert=expert, hidden=8, inter=16,
                              schema_version=2, ffn_layout="gated_separate",
                              key_namespace=ns)


def test_shard_io_cross_shard_rejects_mixed_namespace(tmp_path):
    from ff_backends.shard_io import read_shard_metadata, validate_cross_shard
    d = tmp_path / "bank"
    m0 = read_shard_metadata(_shard(d, 0, NEW).path)   # GPT's new-expert-0
    m1 = read_shard_metadata(_shard(d, 1, OLD).path)   # + legacy-expert-1
    assert m0.namespace == NEW and m1.namespace == OLD
    with pytest.raises(BackendLoadError, match="namespace"):
        validate_cross_shard([m0, m1])
    # positive control: a UNIFORM new-namespace bank still validates.
    m2 = read_shard_metadata(_shard(d, 2, NEW).path)
    validate_cross_shard([m0, m2])


def test_legacy_manifest_verify_rejects_head_shard_namespace_mismatch(tmp_path):
    """run.py's legacy manifest-v2 verifier now cross-checks head-ns == shard-ns."""
    from pathlib import Path

    from ff.split.run import VerifyResult, _verify_v2
    _canonical(tmp_path)                                   # canonical head = speedwagon.* (NEW)
    head = tmp_path / "canonical" / "head.gguf_ff"
    bank = tmp_path / "bank2"
    shard = _shard(bank, 0, OLD)                           # legacy-namespace shard (OLD)
    manifest = {
        "manifest_version": 2,
        "head_file": {"path": str(head)},
        "source": {"gguf_metadata_summary": {}},
        "shards": [{"path": Path(shard.path).name, "layer": 0}],
    }
    res = VerifyResult(ok=True)
    _verify_v2(manifest, tmp_path / "manifest.yaml", bank, res)
    assert any("namespace" in reason for _, reason in res.mismatches), res.mismatches


# --------------------------------------------------------------------------- #
# rename-ff gap-fix (GPT M2): the canonical splitter rejects a mixed-namespace source.
# A source carrying BOTH namespaces is invalid input; copy_source_kvs strips both, which
# would otherwise launder it into a clean cut. A stock (zero-ns) source is unaffected.
# --------------------------------------------------------------------------- #
def test_canonical_rejects_mixed_namespace_source(tmp_path):
    from ff.split import FFSplitError
    base = build_gguf(tmp_path / "src.gguf", n_layers=2, n_experts=3)
    edited = Head.load(base)
    edited.set_kv(NEW + "file_kind", STRING, b"head_ghost")
    edited.set_kv(OLD + "file_kind", STRING, b"head_ghost")   # both namespaces -> mixed source
    mixed = tmp_path / "mixed_src.gguf"
    edited.save(mixed)
    with pytest.raises(FFSplitError, match="namespace"):
        split(source=mixed, out_dir=tmp_path / "out_mixed")
    # positive control: the stock (zero-namespace) source still splits.
    ok = split(source=base, out_dir=tmp_path / "out_ok")
    assert ok.manifest_path.exists()


# --------------------------------------------------------------------------- #
# rename-ff gap-fix-2 (GPT pass-2 MATERIAL): the mixed-namespace rejection must guard
# the MULTI-PART source branch too. `_open_source` returned the MultiPartReader before
# the single-file-only `detect_namespace` check, so a multi-part source whose part-1 KV
# section carried BOTH namespaces split SILENTLY (laundered: copy_source_kvs strips both,
# the emitted head carried clean speedwagon.* keys). Part 1 owns the full model KV
# section, so the check must read part 1 exactly as the single-file path reads the source.
# --------------------------------------------------------------------------- #
def test_canonical_rejects_mixed_namespace_multipart_source(tmp_path):
    from ff.split import FFSplitError
    from test_split_multipart import carve_two_parts

    src = build_gguf(tmp_path / "src.gguf", n_layers=3, n_experts=3)
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    p1, _p2 = carve_two_parts(src, parts_dir)                # part 1 = full model KV section
    edited = Head.load(p1)
    edited.set_kv(NEW + "file_kind", STRING, b"head_ghost")
    edited.set_kv(OLD + "file_kind", STRING, b"head_ghost")  # both namespaces -> mixed source
    edited.save(p1)
    with pytest.raises(FFSplitError, match="namespace"):
        split(source=p1, out_dir=tmp_path / "out_mixed")

    # positive control: the stock (zero-namespace) multi-part source still splits.
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    c1, _c2 = carve_two_parts(src, clean_dir)
    ok = split(source=c1, out_dir=tmp_path / "out_ok")
    assert ok.manifest_path.exists()
