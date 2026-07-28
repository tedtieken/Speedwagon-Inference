"""Group 4.4 zero-copy mechanics + the bf16 receive finding (test-plan §3.6).

Test 50 is a RECORDED FINDING (reo-p §11): whether `torch.frombuffer` decodes
bf16 wire bytes correctly on the target stack. The writer records the pass/fail
+ torch version in lab-notes; a failure would trigger the documented fallback
(one explicit bf16 receive copy, logged) — never a silent deviation.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from _worker_helpers import HIDDEN, LAYER, WorkerHarness, compute_frames
from ff_worker.validation import _frombuffer
from ff_worker.wire import FLAG_ERROR, unpack_header


@dataclass
class _FrameLike:
    buffer: memoryview


@pytest.mark.parametrize("dtype,tt", [(np.float16, torch.float16), (np.float32, torch.float32)])
def test_frombuffer_shares_memory(dtype, tt):
    """The Receiver's frame→tensor helper is copy-free: mutating the underlying
    writable buffer is observed through the tensor (reo-p §11 method). Honest
    note: this proves the helper shares memory; live-socket allocation profiling
    is T15's tracemalloc test."""
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
    ba = bytearray(arr.tobytes())
    t = _frombuffer(_FrameLike(memoryview(ba)), tt, 4)
    assert t.dtype == tt
    # Mutate element 2 in the raw buffer; observe the change through the tensor.
    new = np.array([9.0], dtype=dtype).tobytes()
    es = arr.itemsize
    ba[2 * es:3 * es] = new
    assert float(t[2]) == 9.0


def _bf16_bytes_from_fp32(values):
    """bf16 wire bytes = the upper 16 bits of each fp32 (truncation), LE."""
    out = bytearray()
    for v in values:
        out += struct.pack("<f", v)[2:4]  # high 2 bytes of little-endian fp32
    return bytes(out)


def test_bf16_frombuffer_wire_semantics():
    """RECORDED FINDING (reo-p §11). Hand-built bf16 wire bytes decode via
    torch.frombuffer(dtype=bfloat16) to the expected values, and the buffer is
    shared (writable-buffer mutation observed through the tensor)."""
    values = [1.0, -2.5, 0.333, 100.0, -0.0078125, 65504.0]
    wire = _bf16_bytes_from_fp32(values)
    ba = bytearray(wire)
    t = _frombuffer(_FrameLike(memoryview(ba)), torch.bfloat16, len(values))
    assert t.dtype == torch.bfloat16
    got = t.float()

    # Expected = fp32 with the low 16 mantissa bits cleared (bf16 truncation).
    u32 = np.frombuffer(np.array(values, dtype=np.float32).tobytes(), dtype=np.uint32)
    expected = np.frombuffer((u32 & 0xFFFF0000).astype(np.uint32).tobytes(), dtype=np.float32)
    assert torch.equal(got, torch.from_numpy(expected.copy())), \
        f"bf16 decode mismatch: got {got.tolist()} expected {expected.tolist()}"

    # Shared-memory mutation: rewrite element 0 to 4.0's bf16 and observe it.
    ba[0:2] = _bf16_bytes_from_fp32([4.0])
    assert float(t.float()[0]) == 4.0


def _reference(shards, activation, ti, ei, w, hidden, dtype):
    n = activation.shape[0]
    out = torch.zeros(n, hidden, dtype=dtype)
    for t, e, wt in zip(ti, ei, w):
        sa = shards[(LAYER, int(e))]
        a = activation[int(t)].to(torch.float32)
        g = a @ torch.from_numpy(sa.gate)
        u = a @ torch.from_numpy(sa.up)
        hh = F.silu(g) * u
        out[int(t)] += ((hh @ torch.from_numpy(sa.down)) * float(wt)).to(dtype)
    return out


def test_response_payload_is_bytes_of_out_slice():
    """Response frame 1 equals out[:n_tokens] bytes via the uint8-view route
    (trap 10). Exercised for bf16, where plain `.numpy()` throws — this test
    pins the reliable `view(torch.uint8)` path."""
    harness = WorkerHarness(activation="bf16").start()
    try:
        torch.manual_seed(11)
        act = (torch.randn(3, HIDDEN) * 0.5).to(torch.bfloat16)
        ti, ei, w = [0, 0, 1, 2], [0, 1, 2, 3], [0.5, 0.5, 1.0, 1.0]
        resp = harness.request_reop(compute_frames(
            activation=act, token_idx=ti, expert_id=ei, weight=w, dtype_code=0))
        assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
        ref = _reference(harness.shards, act, ti, ei, w, HIDDEN, torch.bfloat16)
        expected = ref.contiguous().view(torch.uint8).numpy().tobytes()
        assert resp[1] == expected
        # Document the trap: plain .numpy() on bf16 raises; the view route does not.
        with pytest.raises(TypeError):
            ref.numpy()
    finally:
        harness.stop()
