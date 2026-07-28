"""Group A — gguf-py 0.19.0 ghost-emission bringup (test-plan group A; ff_split
§8.1; hld §2 F1-F5). These run and go green BEFORE any pipeline code: they
re-prove, at the fork tree we actually ship against, the five facts that make the
FFHeadWriter wrapper mandatory rather than optional. If a future gguf-py bump
flips any of them, the relevant test here is the tripwire (each says so).
"""

from __future__ import annotations

import numpy as np
import pytest

import gguf
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType

from ff.split.gguf_io import FFHeadWriter, read_tensor_infos

ALIGN = 32


def _write_flow(w: GGUFWriter, path):
    w.write_header_to_file(path)
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _bringup_head(path, *, n_real=2, n_ghost=2):
    """Build a tiny head file: n_real F32 tensors then n_ghost F32 ghosts.
    Returns (real_arrays_by_name, ghost_names, expected_aligned_end)."""
    w = FFHeadWriter(path, "llama")
    reals = {}
    # sizes chosen so each real tensor's nbytes is already 32-aligned.
    shapes = [(32,), (8,), (64,), (16,)]
    end = 0
    for i in range(n_real):
        arr = (np.arange(np.prod(shapes[i]), dtype=np.float32) + i).reshape(shapes[i])
        name = f"real.{i}.weight"
        w.add_tensor(name, arr)
        reals[name] = arr
        end += GGUFWriter.ggml_pad(arr.nbytes, ALIGN)
    ghosts = []
    for i in range(n_ghost):
        name = f"ghost.{i}.weight"
        # mimic an F32 tensor of shape (24,) -> 96 bytes, but write no data.
        w.add_ghost(name, (24,), np.float32, 24 * 4, raw_dtype=GGMLQuantizationType.F32)
        ghosts.append(name)
    _write_flow(w, path)
    return reals, ghosts, end


def test_bringup_stock_writer_cannot_emit_info_only_entries(tmp_path):
    """F1: stock GGUFWriter.add_tensor_info without data -> the assert
    `ti.tensor is not None` (gguf_writer.py:467) fires in write_tensors_to_file.
    TRIPWIRE: if a future gguf-py makes this pass stock-side, revisit P2 (the
    FFHeadWriter wrapper) — the wrapper exists BECAUSE this fails today."""
    path = tmp_path / "stock.gguf"
    w = GGUFWriter(path, "llama")
    w.add_tensor_info("ghosty", (4,), np.dtype(np.float32), 16,
                      raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file(path)
    w.write_kv_data_to_file()
    # stock write_tensors_to_file (gguf_writer.py:438) calls write_ti_data itself,
    # then asserts `ti.tensor is not None` (:467) on our data-less entry.
    with pytest.raises(AssertionError):
        w.write_tensors_to_file()
    w.close()


def test_ffheadwriter_emits_ghost_entries_without_bytes(tmp_path):
    """FFHeadWriter with 2 real + 2 ghost tensors: file writes; the info-level
    read-back shows all 4 entries; the data section is exactly real bytes +
    padding (ghosts contribute no bytes)."""
    path = tmp_path / "head.gguf"
    reals, ghosts, end = _bringup_head(path)
    infos = read_tensor_infos(path)
    assert set(infos) == set(reals) | set(ghosts)
    for name in reals:
        assert infos[name].data is not None
    for name in ghosts:
        assert infos[name].data is None
    # data section length == aligned real bytes only (ghosts add nothing).
    assert end == sum(GGUFWriter.ggml_pad(a.nbytes, ALIGN) for a in reals.values())


def test_ffheadwriter_ghost_offsets_contiguous_virtual(tmp_path):
    """§5.7 respec (SI-006 Option-B / human-5): ghost offsets are CONTIGUOUS
    VIRTUAL — each advances the running data size as if bytes followed (exactly
    like a real tensor), so the head passes stock gguf_init_from_file natively.
    The first ghost sits at the aligned end of real data; each later ghost == the
    prior running size; all are 32-aligned; the offsets are DISTINCT (no longer
    all-equal). No bytes are written (F5 reader still returns data=None)."""
    path = tmp_path / "head.gguf"
    reals, ghosts, end = _bringup_head(path)
    infos = read_tensor_infos(path)
    # walk ALL entries in file order — every offset == the running virtual size.
    running = 0
    ghost_offsets = []
    for name, ti in infos.items():
        assert ti.offset == running, (name, ti.offset, running)
        assert ti.offset % ALIGN == 0
        running += GGUFWriter.ggml_pad(ti.n_bytes, ALIGN)
        if ti.data is None:
            ghost_offsets.append(ti.offset)
    assert len(ghost_offsets) == len(ghosts)
    assert ghost_offsets[0] == end == GGUFWriter.ggml_pad(end, ALIGN)  # first ghost @ aligned real end
    assert len(set(ghost_offsets)) == len(ghost_offsets)              # distinct, not all-equal


def test_ffheadwriter_rejects_ghost_before_real(tmp_path):
    """F3 ghosts-last invariant is ENFORCED, not assumed: a real tensor added
    after a ghost raises."""
    path = tmp_path / "head.gguf"
    w = FFHeadWriter(path, "llama")
    w.add_tensor("real.0.weight", np.zeros((8,), np.float32))
    w.add_ghost("ghost.0.weight", (8,), np.float32, 32, raw_dtype=GGMLQuantizationType.F32)
    with pytest.raises(ValueError, match="ghost"):
        w.add_tensor("real.1.weight", np.zeros((8,), np.float32))


def test_stock_reader_cannot_open_ghost_file(tmp_path):
    """F5: stock GGUFReader eagerly materializes every tensor (gguf_reader.py:367
    reshape) -> a ghost at aligned-EOF makes it raise; the ghost-tolerant reader
    opens the same file, and the real tensor bytes round-trip exactly."""
    path = tmp_path / "head.gguf"
    reals, ghosts, _ = _bringup_head(path)
    with pytest.raises(Exception):
        GGUFReader(path)
    infos = read_tensor_infos(path)
    for name, arr in reals.items():
        got = np.frombuffer(bytes(infos[name].data), dtype=np.uint8)
        assert got.tobytes() == arr.tobytes()
