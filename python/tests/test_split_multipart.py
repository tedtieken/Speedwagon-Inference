"""D-254 (multi-part source ingestion + staged eviction) — the hermetic reds.

The claim under test: `ff split` / `ff inspect` on a llama-gguf-split multi-part
source produce artifacts whose TENSOR BYTES are identical to the single-file split
of the same model (the decisive equivalence — provenance KVs legitimately differ:
source_sha256 basis, split_id, swarm path), the split.* KVs never leak into derived
artifacts, staged eviction (`--evict-consumed-parts`) deletes consumed parts while
part 1 survives, and the failure modes (incomplete set, evict-on-single-file) are
loud. SI-038 is the finding this closes.
"""

from __future__ import annotations

import shutil

import pytest

from gguf import GGUFReader, GGUFWriter
from gguf.constants import Keys

from ff.inspect import inspect_source
from ff.split import FFSplitError, split
from ff.split.gguf_io import copy_source_kvs, read_kvs
from ff.split.multipart import MultiPartReader, find_parts
from ff.split.namespace import NS_NEW, NS_OLD

from _split_helpers import build_gguf, intercept_swarm, minimal_metadata, write_swarm_dict

SPLIT_NO = Keys.Split.LLM_KV_SPLIT_NO
SPLIT_COUNT = Keys.Split.LLM_KV_SPLIT_COUNT
SPLIT_TENSORS = Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT


# -- carving helper -----------------------------------------------------------


def carve_two_parts(src, out_dir, *, boundary_prefix="blk.2.", arch="qwen3moe"):
    """Carve a single-file GGUF into a 2-part llama-gguf-split-convention set:
    part 1 = full KV section + every tensor before the first ``boundary_prefix``
    tensor; part 2 = split KVs only + the rest. Returns (part1, part2)."""
    r = GGUFReader(src)
    names = [t.name for t in r.tensors]
    cut = next(i for i, n in enumerate(names) if n.startswith(boundary_prefix))
    stem = "carved"
    p1 = out_dir / f"{stem}-00001-of-00002.gguf"
    p2 = out_dir / f"{stem}-00002-of-00002.gguf"

    def _write(path, tensors, *, first, split_no):
        w = GGUFWriter(path, arch)
        if first:
            copy_source_kvs(r, w, arch)
        else:
            # Faithful to real gguf-split: tail parts carry ONLY split.* KVs (the full
            # model KV section lives on part 1). GGUFWriter's ctor auto-adds
            # general.architecture — drop it so the tail part matches the upstream
            # convention (verified against real llama-gguf-split output at b9867).
            w.kv_data[0].pop(Keys.General.ARCHITECTURE, None)
        w.add_uint16(SPLIT_NO, split_no)
        w.add_uint16(SPLIT_COUNT, 2)
        w.add_uint16(SPLIT_TENSORS, len(names))
        for t in tensors:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        w.write_header_to_file(path)
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    _write(p1, r.tensors[:cut], first=True, split_no=0)
    _write(p2, r.tensors[cut:], first=False, split_no=1)
    return p1, p2


def carve_two_parts_with_kvs(src, out_dir, *, part1_extra=None, part2_extra=None,
                             boundary_prefix="blk.2.", arch="qwen3moe"):
    """Like :func:`carve_two_parts` but injects arbitrary extra string KVs onto a
    named part — the receipt method GPT pass-3 used to build the reader-accepted
    laundering layouts (model/namespace markers on a tail part). ``part{1,2}_extra``
    are ``{key: value}`` dicts. Every part still gets valid, monotonic split.* KVs
    and unique tensors, so only the new tail-part-KV precondition can reject them."""
    r = GGUFReader(src)
    names = [t.name for t in r.tensors]
    cut = next(i for i, n in enumerate(names) if n.startswith(boundary_prefix))
    stem = "carved"
    p1 = out_dir / f"{stem}-00001-of-00002.gguf"
    p2 = out_dir / f"{stem}-00002-of-00002.gguf"

    def _write(path, tensors, *, first, split_no, extra):
        w = GGUFWriter(path, arch)
        if first:
            copy_source_kvs(r, w, arch)
        else:
            # tail part starts convention-clean (split.* only); ``extra`` then injects
            # exactly the violating KV(s) under test — see carve_two_parts.
            w.kv_data[0].pop(Keys.General.ARCHITECTURE, None)
        for key, value in (extra or {}).items():
            w.add_string(key, value)
        w.add_uint16(SPLIT_NO, split_no)
        w.add_uint16(SPLIT_COUNT, 2)
        w.add_uint16(SPLIT_TENSORS, len(names))
        for t in tensors:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        w.write_header_to_file(path)
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    _write(p1, r.tensors[:cut], first=True, split_no=0, extra=part1_extra)
    _write(p2, r.tensors[cut:], first=False, split_no=1, extra=part2_extra)
    return p1, p2


def _tensor_bytes(path):
    """{name: bytes-or-None} via the ghost-tolerant info reader (F5: the stock
    GGUFReader cannot read a head_ghost file). Ghost entries compare as None."""
    from ff.split.gguf_io import read_tensor_infos
    return {name: (None if iv.data is None else iv.data.tobytes())
            for name, iv in read_tensor_infos(path).items()}


def _do_split(source, workdir, *, meta, **kw):
    out = workdir / "out"
    out.mkdir(parents=True, exist_ok=True)
    head = out / "head.gguf_ff"
    res = split(source=source, out_dir=out, **kw)
    return res, head, out


@pytest.fixture()
def carved(tmp_path):
    """One source, carved: returns (single_src, part1, part2, meta)."""
    src = build_gguf(tmp_path / "single.gguf")   # qwen3moe, 3 layers, 4 experts, f16
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    p1, p2 = carve_two_parts(src, parts_dir)
    return src, p1, p2, minimal_metadata()


# -- the reds -----------------------------------------------------------------


def test_find_parts(carved, tmp_path):
    src, p1, p2, _ = carved
    assert find_parts(src) is None                       # plain name -> single-file path
    assert find_parts(p1) == [p1, p2]                    # any member resolves the set
    assert find_parts(p2) == [p1, p2]
    p2.rename(p2.with_name("gone"))                      # incomplete set is LOUD
    with pytest.raises(FFSplitError) as ei:
        find_parts(p1)
    assert "incomplete" in str(ei.value)


def test_multipart_reader_union_and_kv_strip(carved):
    _, p1, p2, _ = carved
    r = MultiPartReader([p1, p2])
    single_names = {t.name for t in GGUFReader(p1).tensors} | \
                   {t.name for t in GGUFReader(p2).tensors}
    assert {t.name for t in r.tensors} == single_names
    assert r.get_field(SPLIT_NO) is None                 # split.* stripped
    assert r.get_field(SPLIT_COUNT) is None
    assert r.get_field(Keys.General.ARCHITECTURE) is not None
    assert r.part_index("blk.2.ffn_up_exps.weight") == 1
    assert r.part_index("blk.0.ffn_up_exps.weight") == 0


def test_split_equivalence_single_vs_multipart(carved, tmp_path):
    """THE decisive red: same model, single-file vs multi-part source — every
    shard's and the head's tensor bytes identical; no split.* KV in any artifact;
    the manifest carries the per-part digests."""
    src, p1, _, meta = carved
    ref, ref_head, ref_out = _do_split(src, tmp_path / "ref", meta=meta)
    got, got_head, got_out = _do_split(p1, tmp_path / "mp", meta=meta)

    ref_shards = sorted(path.name for path in ref.shard_paths)
    got_shards = sorted(path.name for path in got.shard_paths)
    assert ref_shards == got_shards and len(ref_shards) == 3 * 4   # 3 layers x 4 experts

    for name in ref_shards:
        assert _tensor_bytes(ref_out / name) == _tensor_bytes(got_out / name), name
    assert _tensor_bytes(ref_head) == _tensor_bytes(got_head)

    for artifact in (got_head, got_out / got_shards[0]):
        kvs = read_kvs(artifact)
        assert SPLIT_NO not in kvs and SPLIT_COUNT not in kvs and SPLIT_TENSORS not in kvs

    parts_block = got.manifest["source"]["parts"]
    assert [e["part_index"] for e in parts_block] == [0, 1]
    assert all(e["sha256"] and e["size_bytes"] > 0 for e in parts_block)
    assert got.manifest["source"]["aggregate_sha256"] != ref.manifest["source"]["aggregate_sha256"]


def test_staged_eviction_deletes_consumed_parts(carved, tmp_path):
    """--evict-consumed-parts: part 2 (the boundary layer's tensors) is DELETED
    after its last shard; part 1 SURVIVES (the KV-owner is never evicted); the
    outputs' tensor bytes still match the single-file reference."""
    src, p1, p2, meta = carved
    work = tmp_path / "evict"
    work.mkdir()
    ep1, ep2 = work / p1.name, work / p2.name
    shutil.copy2(p1, ep1)
    shutil.copy2(p2, ep2)

    ref, ref_head, ref_out = _do_split(src, tmp_path / "ref2", meta=meta)
    got, got_head, got_out = _do_split(ep1, work, meta=meta, evict_consumed_parts=True)

    assert not ep2.exists()                              # consumed -> gone
    assert ep1.exists()                                  # part 1 kept by design
    for name in sorted(path.name for path in ref.shard_paths):
        assert _tensor_bytes(ref_out / name) == _tensor_bytes(got_out / name), name
    assert _tensor_bytes(ref_head) == _tensor_bytes(got_head)


def test_evict_requires_multipart(carved, tmp_path):
    src, _, _, meta = carved
    with pytest.raises(FFSplitError) as ei:
        _do_split(src, tmp_path / "bad", meta=meta, evict_consumed_parts=True)
    assert "requires a multi-part source" in str(ei.value)


def test_inspect_unions_parts(carved):
    """SI-038's exact failure shape: inspect on part 1 alone must NOT report a
    truncated layer map — the union sees every MoE layer."""
    _, p1, _, _ = carved
    res = inspect_source(p1)
    assert res.moe_layers == [0, 1, 2]
    assert res.n_layers == 3


# -- gap-fix-3: tail-part-KV precondition (GPT pass-3 laundering counter-layouts) --
#
# The part-1-only namespace/KV checks in canonical.py are only sound if a tail part
# CANNOT carry a model/artifact KV the part-1 read would miss. MultiPartReader now
# enforces that upstream first-part-only layout as a validated precondition
# (branch="multipart-kv-on-tail-part"). These reproduce GPT pass-3's two executed
# counter-layouts (built by its receipt method) plus the precondition itself.


def test_reject_both_namespace_markers_on_tail_part(tmp_path):
    """GPT counter-layout #1: part 1 has NO artifact namespace, part 2 carries BOTH
    markers. The old reader accepted it (façade only exposes part-1 fields), so the
    mixed source laundered into a clean cut. Now the tail-part KVs are rejected
    LOUD before any namespace read."""
    src = build_gguf(tmp_path / "single.gguf")
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    p1, p2 = carve_two_parts_with_kvs(
        src, parts_dir,
        part2_extra={NS_NEW + "file_kind": "head", NS_OLD + "file_kind": "head"})
    with pytest.raises(FFSplitError) as ei:
        MultiPartReader([p1, p2])
    assert ei.value.branch == "multipart-kv-on-tail-part"
    assert NS_NEW + "file_kind" in str(ei.value)
    # and the full pipeline refuses the same set (no silent clean cut).
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FFSplitError) as ei2:
        split(source=p1, out_dir=out)
    assert ei2.value.branch == "multipart-kv-on-tail-part"


def test_reject_cross_part_namespace_mix(tmp_path):
    """GPT counter-layout #2: part 1 carries the NEW marker, part 2 the LEGACY
    marker. Per-part each is single-namespace, so the part-1 namespace read sees
    only NS_NEW and passes — but the SET mixes namespaces. The tail-part-KV
    precondition rejects the legacy marker on part 2 before that laundering."""
    src = build_gguf(tmp_path / "single.gguf")
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    p1, p2 = carve_two_parts_with_kvs(
        src, parts_dir,
        part1_extra={NS_NEW + "file_kind": "head"},
        part2_extra={NS_OLD + "file_kind": "head"})
    with pytest.raises(FFSplitError) as ei:
        MultiPartReader([p1, p2])
    assert ei.value.branch == "multipart-kv-on-tail-part"
    assert NS_OLD + "file_kind" in str(ei.value)


def test_reject_any_model_kv_on_tail_part(tmp_path):
    """The precondition itself: ANY non-split, non-header KV on a tail part is
    fatal, not just namespace markers. A stray model fact (general.architecture)
    on part 2 means the full KV section did not live on part 1 alone."""
    src = build_gguf(tmp_path / "single.gguf")
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    p1, p2 = carve_two_parts_with_kvs(
        src, parts_dir, part2_extra={"general.architecture": "qwen3moe"})
    with pytest.raises(FFSplitError) as ei:
        MultiPartReader([p1, p2])
    assert ei.value.branch == "multipart-kv-on-tail-part"
    assert "general.architecture" in str(ei.value)


def test_convention_multipart_still_accepted(carved):
    """Non-regression: the well-formed carved set (part 1 = full KVs, part 2 =
    split.* only) — the upstream gguf-split layout — is STILL accepted; the
    precondition does not fire on convention-compliant tail parts."""
    _, p1, p2, _ = carved
    r = MultiPartReader([p1, p2])           # no raise
    assert r.n_parts == 2
    assert r.get_field(Keys.General.ARCHITECTURE) is not None
