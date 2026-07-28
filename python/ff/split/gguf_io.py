"""GGUF I/O for ff-split: the ghost-capable writer + ghost-tolerant reader.

All ordinary GGUF I/O goes through the fork-tree gguf-py 0.19.0 unchanged
(ff_split_v0_v8 §3.2.1: "Do not hand-roll the binary layout"). This module holds
the *only* two narrow overrides ghost emission requires — the §8.1 fallback the
planner's primary-source reads proved mandatory (hld §2, re-proven in test-plan
group A). Upstream line numbers cited below are for gguf-py 0.19.0 at the fork
tree ``cpp/ff_llama.cpp/gguf-py/gguf/`` (§13 pinning note; the recorded
``speedwagon.gguf_py_version`` is the tripwire if they drift).

Why a subclass and not the public API (the §8.1 "likely but not guaranteed"
resolved to NOT-supported):

  * F1 — ``GGUFWriter.add_tensor_info`` registers a tensor-info entry without
    data, but ``write_tensors_to_file`` asserts ``ti.tensor is not None``
    (gguf_writer.py:467) for *every* registered entry → an info-only (ghost)
    entry aborts the write. So we override ``write_tensors_to_file`` to skip
    ghosts.
  * F2 (as of SI-006 Option-B, human ruling 2026-07-04 / human-5) — ghost
    tensor-info entries now carry **contiguous VIRTUAL offsets**: each ghost's
    ``offset`` advances the running data size as if its bytes followed, exactly as
    a real tensor would (``offset_tensor += ggml_pad(ti.nbytes, alignment)``), even
    though NO ghost bytes are written and the file still ends at the real-data end.
    This is precisely the stock ``write_ti_data_to_file`` behaviour, so there is no
    longer a ``write_ti_data_to_file`` override — the stock method already emits the
    virtual offsets. The point of the change: a contiguous-offset head passes stock
    ``gguf_init_from_file`` NATIVELY (b9867 enforces ``ti.offset == ctx->size`` for
    every entry; virtual offsets satisfy it), so the loader needs NO ggml edit
    (the D-043 (guarded gguf offset-contiguity relaxation) is reverted). The earlier
    all-equal aligned-EOF §5.7
    convention tripped that gate on the 2nd+ ghost (SPEC_ISSUES SI-006).
  * F5 — the stock ``GGUFReader`` eagerly materializes every tensor's bytes
    (gguf_reader.py:367 ``.reshape(np_dims)`` over ``_get(data_offs, ...)``); a
    ghost offset at aligned-EOF with nonzero nbytes yields a short memmap slice
    → reshape raises. Verification/tests therefore read head files through
    ``read_tensor_infos`` (info-level, ghost-tolerant) rather than GGUFReader.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

import gguf
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGML_QUANT_SIZES, GGUF_MAGIC, GGMLQuantizationType, GGUFValueType, Keys


class FFHeadWriter(GGUFWriter):
    """A ``GGUFWriter`` that can emit *ghost* tensor-info entries (data omitted).

    Usage mirrors the stock writer for real tensors (``add_tensor``); ghosts are
    added via :meth:`add_ghost` and MUST come after every real tensor (the F3
    ghosts-last invariant, enforced — not assumed — in :meth:`add_tensor`). Head
    files with zero ghosts (``head_prefill_local``) drive the identical code path
    with the override degrading to stock behavior (§8.1: "only the head-file
    emission is potentially special").

    Ghost offsets are contiguous VIRTUAL offsets (SI-006 Option-B / human-5): the
    stock ``write_ti_data_to_file`` already advances the running size over every
    registered entry, so ghosts (registered last, with real nbytes but no data)
    land at contiguous aligned positions past the real-data end. The only override
    still needed is :meth:`write_tensors_to_file` (F1: ghosts write no bytes).
    """

    def __init__(self, path, arch: str, **kw):
        super().__init__(path, arch, **kw)
        self._ghost_names: list[str] = []
        self._ghost_set: set[str] = set()

    # -- ghost registration ---------------------------------------------------

    def add_ghost(self, name: str, data_shape, data_dtype, nbytes: int,
                  raw_dtype: GGMLQuantizationType | None = None) -> None:
        """Register a data-less tensor-info entry (a ghost), after every real one.

        ``data_shape``/``data_dtype``/``nbytes``/``raw_dtype`` are taken verbatim
        from the source ReaderTensor being ghosted (``t.data.shape``,
        ``t.data.dtype``, ``t.data.nbytes``, ``t.tensor_type``) so the head's
        ghost tensor-info is byte-for-byte what a real copy would have declared —
        the graph-build loader sees the exact original shape/type.
        """
        if name in self._ghost_set:
            raise ValueError(f"duplicate ghost tensor {name!r}")
        # add_tensor_info registers into self.tensors[-1] without data; the
        # TensorInfo.tensor field stays None (that is what marks it a ghost).
        self.add_tensor_info(name, data_shape, data_dtype, nbytes, raw_dtype=raw_dtype)
        self._ghost_names.append(name)
        self._ghost_set.add(name)

    @property
    def ghost_tensor_names(self) -> list[str]:
        return list(self._ghost_names)

    def add_tensor(self, name, tensor, *a, **kw):  # type: ignore[override]
        # Enforce F3: no real tensor may be registered once a ghost exists, so
        # the ghost offsets computed below land at the true aligned end of real
        # data. This is an invariant we assert, never trust the caller for.
        if self._ghost_names:
            raise ValueError(
                f"real tensor {name!r} registered after a ghost "
                f"({self._ghost_names[-1]!r}) — ghosts must be last (F3)")
        return super().add_tensor(name, tensor, *a, **kw)

    # -- the one ghost-specific override (F1) ---------------------------------
    # (F2 no longer needs an override: contiguous virtual ghost offsets are exactly
    #  what the stock write_ti_data_to_file emits — SI-006 Option-B / human-5.)

    def write_tensors_to_file(self, *, progress: bool = False) -> None:  # type: ignore[override]
        """Like the stock method (gguf_writer.py:432) but skips ghost entries
        (they have no data — the stock assert ``ti.tensor is not None`` would
        abort, F1)."""
        from gguf.gguf_writer import WriterState  # local: internal enum

        if self.state is not WriterState.TI_DATA:
            raise ValueError(f"Expected output file to contain tensor info, got {self.state}")
        assert self.fout is not None

        # Align the start of the data section (mirrors gguf_writer.py:443-444).
        for fout in self.fout:
            self.write_padding(fout, fout.tell())

        for fout, tensors in zip(self.fout, self.tensors):
            for name, ti in tensors.items():
                if name in self._ghost_set:
                    continue  # ghost: info only, no bytes
                assert ti.tensor is not None
                assert ti.tensor.nbytes == ti.nbytes
                ti.tensor.tofile(fout)
                self.write_padding(fout, ti.nbytes)
                ti.tensor = None
        self.state = WriterState.WEIGHTS


# -- canonical source digest (ignores inherited Speedwagon artifact KVs) ------


def _parse_kv_intervals(data: np.ndarray) -> list[tuple[str, int, int]]:
    """Return ``(key, start_offset, end_offset)`` for every source KV entry."""
    def u32(o):
        return int(data[o:o + 4].view("<u4")[0])

    def u64(o):
        return int(data[o:o + 8].view("<u8")[0])

    def read_str(o):
        slen = u64(o)
        return bytes(data[o + 8:o + 8 + slen]).decode("utf-8"), o + 8 + slen

    def skip_value(o, vtype):
        sizes = {
            GGUFValueType.UINT8: 1, GGUFValueType.INT8: 1, GGUFValueType.BOOL: 1,
            GGUFValueType.UINT16: 2, GGUFValueType.INT16: 2,
            GGUFValueType.UINT32: 4, GGUFValueType.INT32: 4, GGUFValueType.FLOAT32: 4,
            GGUFValueType.UINT64: 8, GGUFValueType.INT64: 8, GGUFValueType.FLOAT64: 8,
        }
        if vtype == GGUFValueType.STRING:
            slen = u64(o)
            return o + 8 + slen
        if vtype == GGUFValueType.ARRAY:
            itype = GGUFValueType(u32(o)); o += 4
            alen = u64(o); o += 8
            for _ in range(alen):
                o = skip_value(o, itype)
            return o
        return o + sizes[vtype]

    if u32(0) != GGUF_MAGIC:
        raise ValueError("GGUF magic invalid")
    kv_count = u64(16)
    offs = 24
    out: list[tuple[str, int, int]] = []
    for _ in range(kv_count):
        start = offs
        key, offs = read_str(offs)
        vtype = GGUFValueType(u32(offs)); offs += 4
        offs = skip_value(offs, vtype)
        out.append((key, start, offs))
    return out


def _hash_chunks(digest, data: np.ndarray, start: int, end: int,
                 chunk: int = 1 << 20) -> None:
    mv = memoryview(data)
    for o in range(start, end, chunk):
        digest.update(mv[o:min(o + chunk, end)])


def canonical_source_digest(path) -> tuple[str, int]:
    """Hash a source GGUF after removing every inherited artifact-namespace KV.

    BOTH namespaces are stripped (``speedwagon.*`` and legacy ``frankenfence.*``)
    so that source identity is INVARIANT across the rename: a legacy-key artifact
    used as a re-split source and its new-key equivalent must hash the same source.
    Stripping only one namespace would silently drift ``source_sha256`` (SI-056).
    """
    import struct
    from .namespace import is_ns_key
    path = Path(path)
    data = np.memmap(path, mode="r")
    try:
        intervals = _parse_kv_intervals(data)
        ff_intervals = [(s, e) for key, s, e in intervals if is_ns_key(key)]
        kv_section_end = intervals[-1][2] if intervals else 24
        tensor_count = int(data[8:16].view("<u8")[0])
        tensor_info_end = kv_section_end
        for _ in range(tensor_count):
            name_len = int(data[tensor_info_end:tensor_info_end + 8].view("<u8")[0])
            tensor_info_end += 8 + name_len
            n_dims = int(data[tensor_info_end:tensor_info_end + 4].view("<u4")[0])
            tensor_info_end += 4 + 8 * n_dims + 4 + 8
        alignment = _read_alignment_kv(data, len(intervals)) or 32
        old_pad = (-tensor_info_end) % alignment
        old_data_start = tensor_info_end + old_pad
        kept_kv_bytes = kv_section_end - 24 - sum(end - start for start, end in ff_intervals)
        canonical_tensor_info_start = 24 + kept_kv_bytes
        canonical_data_start = tensor_info_end - kv_section_end + canonical_tensor_info_start
        canonical_pad = (-canonical_data_start) % alignment

        digest = hashlib.sha256()
        _hash_chunks(digest, data, 0, 16)
        digest.update(struct.pack("<Q", len(intervals) - len(ff_intervals)))
        cursor = 24
        for start, end in ff_intervals:
            _hash_chunks(digest, data, cursor, start)
            cursor = end
        _hash_chunks(digest, data, cursor, kv_section_end)
        _hash_chunks(digest, data, kv_section_end, tensor_info_end)
        digest.update(b"\0" * canonical_pad)
        _hash_chunks(digest, data, old_data_start, len(data))
        canonical_size = canonical_data_start + canonical_pad + len(data) - old_data_start
        return digest.hexdigest(), canonical_size
    finally:
        _close_memmap(data)


# -- KV copy (F8 reference: gguf-py scripts/gguf_new_metadata.py) --------------


# Architecture metadata is a closed b9867 vocabulary.  Build it from gguf-py's
# shared Keys registry, then apply the exact delta to pinned llama-arch.cpp: the
# Python package is slightly newer than the b9867 C++ map.
_B9867_ARCH_KEY_GROUPS = (
    Keys.LLM, Keys.Attention, Keys.HyperConnection, Keys.Rope, Keys.SSM,
    Keys.KDA, Keys.WKV, Keys.PosNet, Keys.ConvNext, Keys.Classifier,
    Keys.ShortConv,
)
_B9867_ARCH_KEYS_MISSING_FROM_GGUF_PY = frozenset({
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "attention.recurrent_layers",
    "dense_2_feat_in",
    "dense_2_feat_out",
    "dense_3_feat_in",
    "dense_3_feat_out",
    "rope.scale_linear",
})
_GGUF_PY_ARCH_KEYS_POST_B9867 = frozenset({
    "activation_sparsity_scale",
    "altup.active_idx",
    "altup.num_inputs",
    "block_size",
})
B9867_ARCH_METADATA_SUFFIXES = frozenset(
    suffix
    for group in _B9867_ARCH_KEY_GROUPS
    for value in vars(group).values()
    if isinstance(value, str) and value.startswith("{arch}.")
    for suffix in (value.removeprefix("{arch}."),)
    if "{" not in suffix
).difference(_GGUF_PY_ARCH_KEYS_POST_B9867).union(
    _B9867_ARCH_KEYS_MISSING_FROM_GGUF_PY)

# ``Keys.General`` in the bundled b9867 gguf-py tree is the normative GGUF
# model/provenance registry. Keep an explicit snapshot so dependency drift cannot
# silently widen canonical admission. The C++ loader also recognizes the legacy
# Hugging Face repository spelling, which is absent from gguf-py's newer spelling.
B9867_GENERAL_METADATA_TEMPLATES = frozenset({
    "general.alignment",
    "general.architecture",
    "general.author",
    "general.base_model.count",
    "general.base_model.{id}.author",
    "general.base_model.{id}.description",
    "general.base_model.{id}.doi",
    "general.base_model.{id}.name",
    "general.base_model.{id}.organization",
    "general.base_model.{id}.repo_url",
    "general.base_model.{id}.url",
    "general.base_model.{id}.uuid",
    "general.base_model.{id}.version",
    "general.basename",
    "general.dataset.count",
    "general.dataset.{id}.author",
    "general.dataset.{id}.description",
    "general.dataset.{id}.doi",
    "general.dataset.{id}.name",
    "general.dataset.{id}.organization",
    "general.dataset.{id}.repo_url",
    "general.dataset.{id}.url",
    "general.dataset.{id}.uuid",
    "general.dataset.{id}.version",
    "general.description",
    "general.doi",
    "general.file_type",
    "general.finetune",
    "general.languages",
    "general.license",
    "general.license.link",
    "general.license.name",
    "general.name",
    "general.organization",
    "general.quantization_version",
    "general.quantized_by",
    "general.repo_url",
    "general.sampling.min_p",
    "general.sampling.mirostat",
    "general.sampling.mirostat_eta",
    "general.sampling.mirostat_tau",
    "general.sampling.penalty_last_n",
    "general.sampling.penalty_repeat",
    "general.sampling.sequence",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
    "general.sampling.xtc_probability",
    "general.sampling.xtc_threshold",
    "general.size_label",
    "general.source.doi",
    "general.source.huggingface.repository",
    "general.source.repo_url",
    "general.source.url",
    "general.source.uuid",
    "general.tags",
    "general.type",
    "general.url",
    "general.uuid",
    "general.version",
})
B9867_GENERAL_METADATA_KEYS = frozenset(
    template for template in B9867_GENERAL_METADATA_TEMPLATES if "{id}" not in template
)
_B9867_INDEXED_GENERAL_PATTERNS = tuple(
    re.compile("^" + re.escape(template).replace(r"\{id\}", r"[0-9]+") + "$")
    for template in sorted(B9867_GENERAL_METADATA_TEMPLATES)
    if "{id}" in template
)

# b9867's quantizer writes these source-provenance fields. They are not a prefix
# namespace: an unknown ``quantize.*`` key remains fatal.
B9867_QUANTIZATION_METADATA_KEYS = frozenset({
    "quantize.imatrix.chunks_count",
    "quantize.imatrix.dataset",
    "quantize.imatrix.entries_count",
    "quantize.imatrix.file",
})
_FORBIDDEN_CUSTOM_METADATA_FRAGMENTS = (
    "address", "endpoint", "node", "placement", "session", "topology",
)


def source_kv_is_admitted(name: str, arch: str) -> bool:
    """Return whether a source KV is in b9867's model/container vocabulary."""
    if (name in B9867_GENERAL_METADATA_KEYS or
            any(pattern.fullmatch(name) for pattern in _B9867_INDEXED_GENERAL_PATTERNS) or
            name in B9867_QUANTIZATION_METADATA_KEYS):
        return True
    arch_prefix = f"{arch}."
    if name.startswith(arch_prefix):
        return name.removeprefix(arch_prefix) in B9867_ARCH_METADATA_SUFFIXES
    lowered = name.lower()
    if any(fragment in lowered for fragment in _FORBIDDEN_CUSTOM_METADATA_FRAGMENTS):
        return False
    return name.startswith(("split.", "tokenizer."))


def copy_source_kvs(reader: GGUFReader, writer: GGUFWriter, arch: str) -> None:
    """Copy admitted source KVs verbatim into ``writer``.

    Only standard model/tokenizer/multipart namespaces are admitted; inherited
    artifact/session KVs are always stripped — BOTH the new ``speedwagon.*`` and
    the legacy ``frankenfence.*`` namespaces (SI-056 dual-read: a re-split source
    may carry either).

      * ``general.architecture`` — set by ``GGUFWriter.__init__`` via the arch arg.
      * ``general.alignment``    — re-added through ``add_custom_alignment`` so the
        writer's ``data_alignment`` stays in sync with the KV (ff_split §3.2.1:
        shards MUST inherit a non-default alignment; a plain KV copy would set the
        key but leave ``data_alignment`` at the 32-byte default → corrupt offsets).

    ``GGUF.*`` virtual fields (version / counts) are structural, never copied.
    """
    from .errors import EXIT_SOURCE, FFSplitError
    from .namespace import is_ns_key
    for field in reader.fields.values():
        if is_ns_key(field.name):
            continue
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        if field.name == Keys.General.ALIGNMENT:
            continue  # handled below via add_custom_alignment
        if not source_kv_is_admitted(field.name, arch):
            raise FFSplitError(
                EXIT_SOURCE,
                f"source carries unadmitted custom key {field.name!r}; canonical "
                "artifacts admit only b9867 general, architecture, quantization, "
                "multipart, and tokenizer metadata",
                branch="source-metadata")
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
    if reader.get_field(Keys.General.ALIGNMENT) is not None:
        writer.add_custom_alignment(int(reader.alignment))


def gguf_py_version() -> str:
    """The gguf-py package version (``gguf.__version__`` does not exist at
    0.19.0 — read the installed distribution metadata instead)."""
    try:
        import importlib.metadata as _md
        return _md.version("gguf")
    except Exception:  # pragma: no cover - defensive
        return "unknown"


# -- ghost-tolerant info-level reader (F5) -------------------------------------


class TensorInfoView(NamedTuple):
    name: str
    ggml_type: GGMLQuantizationType
    shape: tuple[int, ...]        # ggml dim order (innermost-first), as on disk
    n_bytes: int
    offset: int                   # relative to the data section start
    data: np.ndarray | None       # real tensor bytes (uint8 view) or None for ghosts


def _close_memmap(mm) -> None:
    """Deterministically release the file descriptor a ``np.memmap`` holds.

    ``np.memmap`` wraps a ``mmap.mmap`` (``mm._mmap``) that owns a *duplicated*
    fd; that fd is only reclaimed when the mmap object is garbage-collected, not
    at refcount-zero (numpy defers the close so it can't pull the buffer out from
    under any live views). Across tens of thousands of files that gc lag lets fds
    pile past ``RLIMIT_NOFILE`` → ``[Errno 24] Too many open files`` (the 30,720-
    shard split-verify leak). Callers that no longer need the mapped bytes call
    this to close the underlying mmap now. Safe to call on a plain ``np.memmap``;
    a no-op if there is no live ``_mmap`` (already closed or not a memmap)."""
    inner = getattr(mm, "_mmap", None)
    if inner is not None:
        inner.close()


def read_tensor_infos(path, *, copy_data: bool = True) -> dict[str, TensorInfoView]:
    """Parse a GGUF's tensor-info table WITHOUT materializing (reshaping) data,
    so a ``head_ghost`` file (whose ghost entries point at aligned-EOF) reads
    cleanly where the stock ``GGUFReader`` would raise (F5).

    Real tensors get a flat ``uint8`` array of their exact ``n_bytes``; entries
    whose offset+nbytes runs past the file (ghosts at aligned-EOF) get ``data=None``.
    The offset is returned relative to the data section so §5.7 checks read directly
    off it.

    fd discipline (the 30,720-shard split-verify leak): the returned tensor bytes are
    real in-memory copies, not memmap slices, so the underlying mmap fd is closed
    deterministically before this returns (via ``finally``). Callers thus never
    accumulate one open fd per file — critical when the verify loop touches tens of
    thousands of shards. Shard/head files are small (≈ MBs), so the copy is cheap;
    bulk source reads use :func:`read_source_metadata`, not this.
    """
    path = Path(path)
    data = np.memmap(path, mode="r")
    try:
        return _parse_tensor_infos(path, data, copy_data=copy_data)
    finally:
        _close_memmap(data)


def _parse_tensor_infos(path, data, *, copy_data: bool = True,
                        payload_hashes: dict | None = None) -> dict[str, TensorInfoView]:
    file_len = data.shape[0]
    offs = 0

    def u32(o):
        return int(data[o:o + 4].view("<u4")[0])

    def u64(o):
        return int(data[o:o + 8].view("<u8")[0])

    if u32(0) != GGUF_MAGIC:
        raise ValueError(f"{path}: GGUF magic invalid")
    offs = 4
    version = u32(offs); offs += 4
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    tensor_count = u64(offs); offs += 8
    kv_count = u64(offs); offs += 8

    def skip_str(o):
        slen = u64(o)
        return o + 8 + slen

    def skip_value(o, vtype):
        # scalars
        sizes = {
            GGUFValueType.UINT8: 1, GGUFValueType.INT8: 1, GGUFValueType.BOOL: 1,
            GGUFValueType.UINT16: 2, GGUFValueType.INT16: 2,
            GGUFValueType.UINT32: 4, GGUFValueType.INT32: 4, GGUFValueType.FLOAT32: 4,
            GGUFValueType.UINT64: 8, GGUFValueType.INT64: 8, GGUFValueType.FLOAT64: 8,
        }
        if vtype == GGUFValueType.STRING:
            return skip_str(o)
        if vtype == GGUFValueType.ARRAY:
            itype = GGUFValueType(u32(o)); o += 4
            alen = u64(o); o += 8
            for _ in range(alen):
                o = skip_value(o, itype)
            return o
        return o + sizes[vtype]

    # skip KV section
    for _ in range(kv_count):
        offs = skip_str(offs)                    # key
        vtype = GGUFValueType(u32(offs)); offs += 4
        offs = skip_value(offs, vtype)

    # parse tensor-info entries + discover alignment
    alignment = 32
    raw_infos = []
    for _ in range(tensor_count):
        name_len = u64(offs)
        name = bytes(data[offs + 8:offs + 8 + name_len]).decode("utf-8")
        offs += 8 + name_len
        n_dims = u32(offs); offs += 4
        dims = [u64(offs + 8 * j) for j in range(n_dims)]
        offs += 8 * n_dims
        ggml_type = GGMLQuantizationType(u32(offs)); offs += 4
        offset_tensor = u64(offs); offs += 8
        raw_infos.append((name, ggml_type, tuple(dims), offset_tensor))

    # alignment KV (general.alignment) affects the data-section start; re-read it
    # cheaply via a full GGUFReader field parse is overkill — recompute the pad.
    align_kv = _read_alignment_kv(data, kv_count)
    if align_kv is not None:
        alignment = align_kv
    pad = offs % alignment
    data_start = offs + (alignment - pad if pad else 0)

    out: dict[str, TensorInfoView] = {}
    for name, ggml_type, dims, offset_tensor in raw_infos:
        if name in out:
            raise ValueError(f"{path}: duplicate tensor-info name {name!r}")
        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
        n_elems = 1
        for d in dims:
            n_elems *= d
        n_bytes = n_elems * type_size // block_size
        abs_off = data_start + offset_tensor
        if abs_off + n_bytes <= file_len:
            if payload_hashes is not None:
                digest = hashlib.sha256()
                for chunk_off in range(abs_off, abs_off + n_bytes, 1 << 20):
                    chunk_end = min(chunk_off + (1 << 20), abs_off + n_bytes)
                    digest.update(memoryview(data[chunk_off:chunk_end]))
                payload_hashes[name] = digest.hexdigest()
            # Verification only needs real-vs-ghost and can avoid copying a model-sized
            # dense head.  The zero-length ndarray is an intentional "real" sentinel.
            view = (np.array(data[abs_off:abs_off + n_bytes]) if copy_data
                    else np.empty(0, dtype=np.uint8))
        else:
            view = None  # ghost at aligned-EOF (F5)
            if payload_hashes is not None:
                payload_hashes[name] = None
        out[name] = TensorInfoView(name, ggml_type, dims, n_bytes, offset_tensor, view)
    return out


def read_tensor_payload_hashes(path) -> dict[str, str | None]:
    """Hash each real tensor payload with bounded memory; ghosts map to ``None``."""
    path = Path(path)
    data = np.memmap(path, mode="r")
    hashes: dict[str, str | None] = {}
    try:
        _parse_tensor_infos(path, data, copy_data=False, payload_hashes=hashes)
        return hashes
    finally:
        _close_memmap(data)


def read_source_metadata(path):
    """One metadata-only memmap pass returning ``(scalar_kvs, tensor_infos)``.

    Built for ``ff model inspect`` (todo-2-17a): a real source GGUF's KV section carries a
    ~100k-entry tokenizer vocab whose eager decode is what makes the stock ``GGUFReader``
    take multiple seconds — but ff model inspect needs only the SCALAR hparams (block_count,
    embedding_length, expert_count …, general.file_type) plus the tensor-info table.
    This walks the KV section ONCE, DECODING scalar/string values but SKIPPING array
    values (the vocab) without materializing them, then parses the tensor infos exactly as
    :func:`read_tensor_infos` does. One pass, no data materialization → sub-2 s on a
    multi-GB file where a full ``GGUFReader`` is ~4 s. ``scalar_kvs`` maps each non-array
    key to its python value; ``tensor_infos`` is the same ``{name: TensorInfoView}`` map
    :func:`read_tensor_infos` returns (F5 ghost-tolerant)."""
    path = Path(path)
    data = np.memmap(path, mode="r")
    file_len = data.shape[0]

    def u32(o):
        return int(data[o:o + 4].view("<u4")[0])

    def u64(o):
        return int(data[o:o + 8].view("<u8")[0])

    _SCALAR = {
        GGUFValueType.UINT8: ("<u1", 1), GGUFValueType.INT8: ("<i1", 1),
        GGUFValueType.UINT16: ("<u2", 2), GGUFValueType.INT16: ("<i2", 2),
        GGUFValueType.UINT32: ("<u4", 4), GGUFValueType.INT32: ("<i4", 4),
        GGUFValueType.FLOAT32: ("<f4", 4), GGUFValueType.UINT64: ("<u8", 8),
        GGUFValueType.INT64: ("<i8", 8), GGUFValueType.FLOAT64: ("<f8", 8),
    }

    def read_str(o):
        slen = u64(o)
        return bytes(data[o + 8:o + 8 + slen]).decode("utf-8"), o + 8 + slen

    def skip_value(o, vtype):
        if vtype == GGUFValueType.STRING:
            return u64(o) + o + 8
        if vtype == GGUFValueType.ARRAY:
            itype = GGUFValueType(u32(o)); o += 4
            alen = u64(o); o += 8
            for _ in range(alen):
                o = skip_value(o, itype)
            return o
        return o + _SCALAR[vtype][1]

    if u32(0) != GGUF_MAGIC:
        raise ValueError(f"{path}: GGUF magic invalid")
    offs = 4
    version = u32(offs); offs += 4
    if version != 0 and version & 0xFFFF == 0:
        # Review-1 F3: an opposite-endian (big-endian) GGUF — the version u32 read
        # little-endian has its low 16 bits zero, the SAME detection the pinned
        # GGUFReader uses (gguf_reader.py:143 "temp_version[0] & 65535 == 0"). The fast
        # path below hardcodes little-endian views, so FALL BACK to the pinned
        # GGUFReader for this file: slower but correct — the <2 s inspect pin only
        # matters for the common little-endian case, and a BE source ff split accepts
        # must never be rejected here (nor its byteswapped version number printed as
        # if it were real).
        return _read_source_metadata_via_gguf_reader(path)
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    tensor_count = u64(offs); offs += 8
    kv_count = u64(offs); offs += 8

    scalar_kvs: dict = {}
    for _ in range(kv_count):
        key, offs = read_str(offs)
        vtype = GGUFValueType(u32(offs)); offs += 4
        if vtype == GGUFValueType.STRING:
            scalar_kvs[key], offs = read_str(offs)
        elif vtype == GGUFValueType.BOOL:
            scalar_kvs[key] = bool(int(data[offs])); offs += 1
        elif vtype == GGUFValueType.ARRAY:
            offs = skip_value(offs, vtype)   # arrays (the vocab) skipped, never materialized
        else:
            dt, size = _SCALAR[vtype]
            scalar_kvs[key] = data[offs:offs + size].view(dt)[0].item(); offs += size

    # tensor-info table (identical geometry to read_tensor_infos).
    raw_infos = []
    for _ in range(tensor_count):
        name_len = u64(offs)
        name = bytes(data[offs + 8:offs + 8 + name_len]).decode("utf-8")
        offs += 8 + name_len
        n_dims = u32(offs); offs += 4
        dims = [u64(offs + 8 * j) for j in range(n_dims)]
        offs += 8 * n_dims
        ggml_type = GGMLQuantizationType(u32(offs)); offs += 4
        offset_tensor = u64(offs); offs += 8
        raw_infos.append((name, ggml_type, tuple(dims), offset_tensor))

    alignment = int(scalar_kvs.get(Keys.General.ALIGNMENT, 32))
    pad = offs % alignment
    data_start = offs + (alignment - pad if pad else 0)

    infos: dict[str, TensorInfoView] = {}
    for name, ggml_type, dims, offset_tensor in raw_infos:
        if name in infos:
            raise ValueError(f"{path}: duplicate tensor-info name {name!r}")
        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
        n_elems = 1
        for d in dims:
            n_elems *= d
        n_bytes = n_elems * type_size // block_size
        abs_off = data_start + offset_tensor
        view = data[abs_off:abs_off + n_bytes] if abs_off + n_bytes <= file_len else None
        infos[name] = TensorInfoView(name, ggml_type, dims, n_bytes, offset_tensor, view)
    return scalar_kvs, infos


def _read_source_metadata_via_gguf_reader(path):
    """The opposite-endian fallback for :func:`read_source_metadata` (review-1 F3): the
    pinned ``GGUFReader`` detects + byteswaps a big-endian GGUF natively, so build the
    same ``(scalar_kvs, tensor_infos)`` result through it. Slower (it eagerly decodes
    the vocab) but correct, and only reached for the rare BE file. Same shape contract:
    arrays skipped from ``scalar_kvs`` (parity with the fast path); each tensor's
    ``data`` is the flat uint8 view of its on-disk bytes, ``offset`` relative to the
    data-section start."""
    from .errors import EXIT_SOURCE, FFSplitError
    try:
        reader = GGUFReader(path)
    except ValueError as exc:
        if "reshape" in str(exc):
            # Confirm-loop fix 2 (the F2 diagnostic contract on the BE path): a truncated
            # payload makes the eager GGUFReader fail its numpy reshape DURING
            # construction, before any tensor object exists — so the offending tensor's
            # name is NOT recoverable here. Refuse with the truncation diagnostic without
            # fabricating a name (the LE fast path names the tensor; this rare
            # opposite-endian path honestly cannot).
            raise FFSplitError(
                EXIT_SOURCE,
                "a tensor payload runs past the end of the file — the GGUF is truncated "
                "or corrupt (opposite-endian source read via the pinned GGUFReader, "
                "which cannot name the offending tensor)",
                branch="truncated") from exc
        raise
    scalar_kvs: dict = {}
    for field in reader.fields.values():
        if field.name.startswith("GGUF."):
            continue   # structural virtual fields (version/counts), parity with fast path
        if field.types and field.types[0] == GGUFValueType.ARRAY:
            continue   # arrays (the vocab) skipped, parity with the fast path
        scalar_kvs[field.name] = field.contents()
    infos: dict[str, TensorInfoView] = {}
    for t in reader.tensors:
        raw = reader.data[t.data_offset:t.data_offset + t.n_bytes]
        infos[t.name] = TensorInfoView(
            t.name, t.tensor_type, tuple(int(d) for d in t.shape), int(t.n_bytes),
            int(t.data_offset - reader.data_offset), raw)
    return scalar_kvs, infos


def read_kvs(path) -> dict:
    """Parse a GGUF's KV section into a ``{key: value}`` dict WITHOUT building
    tensors, so a ``head_ghost`` file's artifact-namespace keys are readable where
    the stock ``GGUFReader`` raises in ``_build_tensors`` (F5). Scalars become
    python numbers/bools, strings become ``str``, arrays become ``list``.

    fd discipline: every returned value is a plain-Python copy (``.item()`` /
    decoded ``str`` / ``list``), so the mmap is closed deterministically before
    return — no fd leaks across the 30,720-shard verify loop."""
    path = Path(path)
    data = np.memmap(path, mode="r")
    try:
        return _parse_kvs(path, data)
    finally:
        _close_memmap(data)


def _parse_kvs(path, data) -> dict:
    def u32(o):
        return int(data[o:o + 4].view("<u4")[0])

    def u64(o):
        return int(data[o:o + 8].view("<u8")[0])

    _SCALAR = {
        GGUFValueType.UINT8: ("<u1", 1), GGUFValueType.INT8: ("<i1", 1),
        GGUFValueType.UINT16: ("<u2", 2), GGUFValueType.INT16: ("<i2", 2),
        GGUFValueType.UINT32: ("<u4", 4), GGUFValueType.INT32: ("<i4", 4),
        GGUFValueType.FLOAT32: ("<f4", 4), GGUFValueType.UINT64: ("<u8", 8),
        GGUFValueType.INT64: ("<i8", 8), GGUFValueType.FLOAT64: ("<f8", 8),
    }

    def read_str(o):
        slen = u64(o)
        return bytes(data[o + 8:o + 8 + slen]).decode("utf-8"), o + 8 + slen

    def read_value(o, vtype):
        if vtype == GGUFValueType.STRING:
            return read_str(o)
        if vtype == GGUFValueType.BOOL:
            return bool(int(data[o])), o + 1
        if vtype == GGUFValueType.ARRAY:
            itype = GGUFValueType(u32(o)); o += 4
            alen = u64(o); o += 8
            vals = []
            for _ in range(alen):
                v, o = read_value(o, itype)
                vals.append(v)
            return vals, o
        dt, size = _SCALAR[vtype]
        return data[o:o + size].view(dt)[0].item(), o + size

    if u32(0) != GGUF_MAGIC:
        raise ValueError(f"{path}: GGUF magic invalid")
    offs = 4 + 4              # magic + version
    offs += 8                 # tensor_count
    kv_count = u64(offs); offs += 8

    out: dict = {}
    for _ in range(kv_count):
        key, offs = read_str(offs)
        vtype = GGUFValueType(u32(offs)); offs += 4
        value, offs = read_value(offs, vtype)
        out[key] = value
    return out


def _read_alignment_kv(data: np.ndarray, kv_count: int):
    """Return the general.alignment value if present, else None (mirrors the
    KV walk in read_tensor_infos but only to fish out one uint32 key)."""
    offs = 4 + 4 + 8 + 8  # magic + version + tensor_count + kv_count

    def u32(o):
        return int(data[o:o + 4].view("<u4")[0])

    def u64(o):
        return int(data[o:o + 8].view("<u8")[0])

    def skip_str(o):
        return o + 8 + u64(o)

    def read_str(o):
        slen = u64(o)
        return bytes(data[o + 8:o + 8 + slen]).decode("utf-8"), o + 8 + slen

    def skip_value(o, vtype):
        sizes = {
            GGUFValueType.UINT8: 1, GGUFValueType.INT8: 1, GGUFValueType.BOOL: 1,
            GGUFValueType.UINT16: 2, GGUFValueType.INT16: 2,
            GGUFValueType.UINT32: 4, GGUFValueType.INT32: 4, GGUFValueType.FLOAT32: 4,
            GGUFValueType.UINT64: 8, GGUFValueType.INT64: 8, GGUFValueType.FLOAT64: 8,
        }
        if vtype == GGUFValueType.STRING:
            return skip_str(o)
        if vtype == GGUFValueType.ARRAY:
            itype = GGUFValueType(u32(o)); o += 4
            alen = u64(o); o += 8
            for _ in range(alen):
                o = skip_value(o, itype)
            return o
        return o + sizes[vtype]

    for _ in range(kv_count):
        key, offs = read_str(offs)
        vtype = GGUFValueType(u32(offs)); offs += 4
        if key == Keys.General.ALIGNMENT and vtype == GGUFValueType.UINT32:
            return u32(offs)
        offs = skip_value(offs, vtype)
    return None
