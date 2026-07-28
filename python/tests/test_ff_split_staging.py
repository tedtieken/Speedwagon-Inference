"""Group J — atomic staging / manifest-last (ff_split §10; PIN tests).

These monkeypatch the commit path so both success and violation are reachable
(never asserting on a path the implementation can't take). test_manifest_renamed_last
is a declared PIN with a recorded can-fail proof in lab-notes (mutate the commit
order -> this named test fails; restore -> passes; __pycache__ cleared between).
"""

from __future__ import annotations

import os

import pytest

import ff.split.canonical as canonicalmod
import ff.split.staging as staging
from ff.split import FFSplitError, split
from _split_helpers import render_swarm


def _prep(spec, src, tmp_path):
    out = tmp_path / "out"; out.mkdir()
    head = out / "head.gguf_ff"
    sw = render_swarm(spec, tmp_path, src, head, out)
    return sw, head, out


def test_staging_paths_are_split_id_scoped(pattern_b, tmp_path, monkeypatch):
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    captured = {}

    def capture(paths, head_final, shard_moves, manifest_final, *, sidecar_move=None,
                stale_remove=None):
        # snapshot the pre-commit world: staged present, final paths still empty.
        captured["staging_dir"] = paths.staging_dir
        captured["head_staging"] = paths.head_staging
        captured["final_head_exists"] = head_final.exists()
        captured["final_manifest_exists"] = manifest_final.exists()
        captured["staged_files"] = sorted(p.name for p in paths.staging_dir.iterdir())
        # do NOT commit (leave everything staged for inspection).

    monkeypatch.setattr(staging, "commit_split", capture)
    split(source=src, out_dir=out)

    assert captured["staging_dir"] == out / f".ff-split-staging.{captured['staging_dir'].name.split('.')[-1]}"
    assert captured["staging_dir"].name.startswith(".ff-split-staging.")
    assert captured["head_staging"].name.startswith("head.gguf_ff.ff-split-staging.")
    assert captured["final_head_exists"] is False        # nothing at final paths yet
    assert captured["final_manifest_exists"] is False
    assert "manifest.yaml" in captured["staged_files"]
    assert any(n.endswith(".gguf_ff") for n in captured["staged_files"])


def test_manifest_renamed_last(pattern_b, tmp_path, monkeypatch):
    """PIN: the manifest's rename is the FINAL one, after head and all shards."""
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    order = []
    real_rename = os.rename

    def recording_rename(a, b):
        order.append(os.path.basename(str(b)))
        return real_rename(a, b)

    monkeypatch.setattr(staging.os, "rename", recording_rename)
    split(source=src, out_dir=out)

    assert order[-1] == "manifest.yaml"                  # manifest LAST
    assert order[0] == "head.gguf_ff"                    # head FIRST
    shard_positions = [i for i, n in enumerate(order) if n.endswith(".gguf_ff") and n != "head.gguf_ff"]
    assert shard_positions and max(shard_positions) < len(order) - 1  # all shards before manifest


def test_crash_during_staging_leaves_final_paths_untouched(pattern_b, tmp_path, monkeypatch):
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    calls = {"n": 0}
    real = canonicalmod.write_shard

    def flaky_shard(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected mid-shard-write failure")
        return real(*a, **kw)

    monkeypatch.setattr(canonicalmod, "write_shard", flaky_shard)
    with pytest.raises(FFSplitError) as ei:
        split(source=src, out_dir=out)
    assert ei.value.exit_code == 5                       # write-failure path exercised
    assert not head.exists()                             # head final path absent
    # <out> holds only the staging dir (no committed shards/manifest).
    assert [p.name for p in out.iterdir() if ".ff-split-staging." not in p.name] == []


def test_crash_mid_commit_leaves_manifest_absent(pattern_b, tmp_path, monkeypatch):
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    calls = {"n": 0}
    real_rename = os.rename

    def flaky_rename(a, b):
        calls["n"] += 1
        if calls["n"] == 3:                              # after head + first shard
            raise OSError("injected mid-commit rename failure")
        return real_rename(a, b)

    monkeypatch.setattr(staging.os, "rename", flaky_rename)
    with pytest.raises(FFSplitError) as ei:
        split(source=src, out_dir=out)
    assert ei.value.exit_code == 5
    assert head.exists()                                 # head committed
    assert list(out.glob("*.gguf_ff"))                  # at least one shard committed
    assert not (out / "manifest.yaml").exists()          # manifest ABSENT (the §10 signal)
    assert list(out.glob(".ff-split-staging.*"))         # staging remainder present


def test_stale_staging_requires_force(pattern_b, tmp_path):
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    stale = out / ".ff-split-staging.deadbeef"
    stale.mkdir()
    with pytest.raises(FFSplitError) as ei:
        split(source=src, out_dir=out)
    assert ei.value.exit_code == 6 and "deadbeef" in ei.value.message
    # with --force the stale dir is cleaned and the split succeeds.
    res = split(source=src, out_dir=out, force=True)
    assert not stale.exists()
    assert res.manifest_path.exists()


def test_checksum_sidecar_absent_from_out_on_crash_before_commit(pattern_b, tmp_path,
                                                                 monkeypatch):
    """§10: a crash at/before commit with --checksum-manifest leaves NOTHING at the
    final paths — the sidecar is staged like every other artifact, never written
    straight to <out>. (Reviewer's Gap-1 repro, now a regression pin.)"""
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)

    def boom(*a, **kw):
        raise OSError("injected crash at commit")

    monkeypatch.setattr(staging, "commit_split", boom)
    with pytest.raises(FFSplitError) as ei:
        split(source=src, out_dir=out,
              checksum_manifest=True)
    assert ei.value.exit_code == 5
    # <out> holds ONLY the staging dir: no manifest, no sidecar, no shard escaped.
    escaped = [p.name for p in out.iterdir() if ".ff-split-staging." not in p.name]
    assert escaped == []
    assert not (out / "manifest.yaml.sha256").exists()
    assert not head.exists()
    # the sidecar DID get written — but into staging, not the final dir.
    (staging_dir,) = list(out.glob(".ff-split-staging.*"))
    assert (staging_dir / "manifest.yaml.sha256").exists()


def test_checksum_sidecar_renamed_before_manifest(pattern_b, tmp_path, monkeypatch):
    """The sidecar's rename precedes the manifest's; the manifest stays LAST so it
    remains the sole §10 completion signal."""
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    order = []
    real_rename = os.rename

    def recording_rename(a, b):
        order.append(os.path.basename(str(b)))
        return real_rename(a, b)

    monkeypatch.setattr(staging.os, "rename", recording_rename)
    split(source=src, out_dir=out,
          checksum_manifest=True)
    assert order[-1] == "manifest.yaml"                  # manifest LAST
    assert "manifest.yaml.sha256" in order
    assert order.index("manifest.yaml.sha256") < order.index("manifest.yaml")
    assert (out / "manifest.yaml.sha256").exists()


def test_force_cleans_stale_sidecar(pattern_b, tmp_path):
    """A stale sidecar (from a pre-fix/crashed run) is refused without --force and
    unlinked by --force even when the fresh run omits --checksum-manifest, so it
    can never sit next to a fresh manifest with a mismatching hash."""
    src, spec = pattern_b
    sw, head, out = _prep(spec, src, tmp_path)
    stale = out / "manifest.yaml.sha256"
    stale.write_text("deadbeefdeadbeef\n")
    # without --force: refuse to clobber (exit 6), naming the sidecar.
    with pytest.raises(FFSplitError) as ei:
        split(source=src, out_dir=out)
    assert ei.value.exit_code == 6 and "manifest.yaml.sha256" in ei.value.message
    # with --force but NO --checksum-manifest: stale sidecar is cleaned (no rename
    # would overwrite it) and the split succeeds with no sidecar left behind.
    res = split(source=src, out_dir=out, force=True)
    assert res.manifest_path.exists()
    assert not stale.exists()


def test_force_crash_removes_old_manifest_completion_signal(pattern_b, tmp_path, monkeypatch):
    src, spec = pattern_b
    _sw, _head, out = _prep(spec, src, tmp_path)
    split(source=src, out_dir=out)
    real_rename = os.rename
    calls = {"n": 0}

    def fail_after_head(source, destination):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected forced-replacement crash")
        return real_rename(source, destination)

    monkeypatch.setattr(staging.os, "rename", fail_after_head)
    with pytest.raises(FFSplitError):
        split(source=src, out_dir=out, force=True)
    assert not (out / "manifest.yaml").exists()
