"""Group K — `ff split-verify` (ff_split §11). Read-only: reads the manifest,
walks the head + every shard, recomputes SHA-256, reports mismatches/missing;
exit 0 iff all match. The missing-file branch is distinct from the
checksum-mismatch branch (each names the offending file).
"""

from __future__ import annotations

import resource
import shutil

import pytest

import ff.cli as cli
from ff.split import split, verify_manifest
from ff.split.gguf_io import read_kvs, read_tensor_infos
from _split_helpers import do_split


def _fresh_split(pattern_b, tmp_path):
    src, spec = pattern_b
    res, _sw, _head, _out = do_split(spec, src, tmp_path)
    return res


def test_split_verify_ok_on_fresh_split(pattern_b, tmp_path):
    res = _fresh_split(pattern_b, tmp_path)
    assert cli.main(["model", "verify-split", "--manifest", str(res.manifest_path)]) == 0
    vr = verify_manifest(res.manifest_path)
    assert vr.ok and vr.checked == len(res.shard_paths) + 1


def test_split_verify_detects_corrupted_shard(pattern_b, tmp_path):
    res = _fresh_split(pattern_b, tmp_path)
    shard = res.shard_paths[0]
    b = bytearray(shard.read_bytes())
    b[-1] ^= 0xFF                                        # flip one byte
    shard.write_bytes(b)
    vr = verify_manifest(res.manifest_path)
    assert not vr.ok
    assert any(str(shard) == p for p, _ in vr.mismatches)   # checksum-mismatch branch
    assert not vr.missing
    assert cli.main(["model", "verify-split", "--manifest", str(res.manifest_path)]) == 1


def test_split_verify_detects_missing_shard(pattern_b, tmp_path):
    res = _fresh_split(pattern_b, tmp_path)
    shard = res.shard_paths[1]
    shard.unlink()
    vr = verify_manifest(res.manifest_path)
    assert not vr.ok
    assert str(shard) in vr.missing                     # missing-file branch (distinct)
    assert not any(str(shard) == p for p, _ in vr.mismatches)
    assert cli.main(["model", "verify-split", "--manifest", str(res.manifest_path)]) == 1


def test_split_verify_detects_head_corruption(pattern_b, tmp_path):
    res = _fresh_split(pattern_b, tmp_path)
    b = bytearray(res.head_path.read_bytes())
    b[-1] ^= 0xFF
    res.head_path.write_bytes(b)
    vr = verify_manifest(res.manifest_path)
    assert not vr.ok
    assert any(str(res.head_path) == p for p, _ in vr.mismatches)


def test_v2_readers_do_not_leak_fds_at_scale(pattern_b, tmp_path):
    """Regression for the 30,720-shard split-verify fd leak: the v2-check readers
    (``read_kvs`` + ``read_tensor_infos``) each ``np.memmap`` a shard. Before the fix
    ``read_tensor_infos`` returned memmap *slices* (``TensorInfoView.data``), which
    keep the parent mmap — and thus its fd — alive for as long as the caller holds
    the infos. Walking many shards therefore ran the process out of descriptors
    (``[Errno 24] Too many open files``) from ~shard 509 on, exactly the the-reference-workstation
    30k-shard failure. This copies one real shard to N ≫ the fd budget, drives both
    readers, and RETAINS the returned infos across the whole loop (as the real verify
    accumulates cross-shard state) so a per-view fd pin trips EMFILE deterministically
    regardless of gc timing. RED before the copy-out+deterministic-close fix, GREEN
    after (returned bytes are real copies, the mmap fd is closed before return).
    """
    res = _fresh_split(pattern_b, tmp_path)
    src_shard = res.shard_paths[0]
    farm = tmp_path / "shard-farm"
    farm.mkdir()

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = 128 if hard == resource.RLIM_INFINITY else min(128, hard)
    n = limit * 4                                        # far past a one-fd-per-file leak
    copies = []
    for i in range(n):
        dst = farm / f"shard-{i:05d}.gguf_ff"
        shutil.copyfile(src_shard, dst)
        copies.append(dst)

    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    retained = []                                        # pin any leaked memmap slices
    try:
        for p in copies:
            kv = read_kvs(p)
            infos = read_tensor_infos(p)
            assert kv                                    # shards carry speedwagon.* KVs
            for info in infos.values():
                if info.data is not None:
                    assert bytes(info.data[:1])          # bytes survive the mmap close
            retained.append((kv, infos))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_split_verify_is_readonly(pattern_b, tmp_path):
    res = _fresh_split(pattern_b, tmp_path)
    artifacts = [res.head_path, res.manifest_path, *res.shard_paths]
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in artifacts}
    verify_manifest(res.manifest_path)
    cli.main(["model", "verify-split", "--manifest", str(res.manifest_path)])
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in artifacts}
    assert before == after                               # bytes + mtimes unchanged
