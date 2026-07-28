"""T21 U-9 (test-plan) — the P1 Python NullBackend, exercised through the REAL Receiver + codec.

Two legs:
  * end-to-end: the production `ff_worker.Receiver` + `LaneRunner` serving a `NullBackend` lane
    over ipc, driven by the real `ff_worker.wire` codec (the same encoder the Dispatcher uses) —
    every response is a full-size (n_tokens×hidden×esize) ZERO payload, header bit0 clear. This is
    the P1 instrument's correctness: the full round-trip happens, only the matmul is skipped.
  * zero_() is load-bearing (PN-6 defeat / lesson-7 calibration): `NullBackend.compute` on a
    PRE-POISONED out buffer yields all zeros; a `_NoOpBackend` whose compute() does nothing leaves
    the poison — so the response would carry stale bytes from a prior request. The Receiver reuses
    one preallocated out buffer, so this is the exact failure the `out.zero_()` prevents; the
    Dispatcher would additionally panic on an undersized response (R8b), but zero_() is what makes
    the FULL bytes correct.

The launcher's backend-substitution logic (null vs pytorch_cpu) is checked without spawning a
process — it patches exactly the symbol `ff_worker.startup` instantiates.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _worker_helpers as wh  # noqa: E402
from ff_backends import BackendConfig, ModelMetadata  # noqa: E402

import profile_worker  # noqa: E402
from profile_worker import NullBackend  # noqa: E402


# ---------------------------------------------------------------------------
# end-to-end: real Receiver + LaneRunner + wire codec, NullBackend lane
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tokens,assignments", [
    (1, [(0, 0, 1.0)]),                                  # decode shape (n_tokens=1)
    (4, [(0, 0, 1.0), (1, 1, 0.5), (2, 2, 0.25), (3, 3, 0.75)]),
    (2, [(0, 0, 1.0), (0, 1, 1.0), (1, 2, 1.0), (1, 3, 1.0)]),  # top_k>1 per token
])
def test_null_backend_full_size_zeros(monkeypatch, n_tokens, assignments):
    # Substitute NullBackend for the backend the harness would build (mirrors the launcher's
    # mechanism) — the ONLY change from an M1r lane is the compute().
    monkeypatch.setattr(wh, "PytorchCpuBackend", NullBackend)
    hidden = wh.HIDDEN
    esize = 4  # fp32 wire (T21)
    with wh.WorkerHarness(activation="fp32", quant="f16") as h:
        act = torch.zeros((n_tokens, hidden), dtype=h.torch_dtype)
        # a non-zero activation so a leak (no-op compute) would be visible as non-zero bytes
        act.uniform_(-0.5, 0.5)
        tok = [a[0] for a in assignments]
        exp = [a[1] for a in assignments]
        w = [a[2] for a in assignments]
        frames = wh.compute_frames(activation=act, token_idx=tok, expert_id=exp, weight=w,
                                   dtype_code=h.dtype_code, request_id=1, layer_idx=h.layer,
                                   hidden=hidden)
        rep = h.request_reop(frames)

    from ff_worker.wire import unpack_header
    assert len(rep) == 2, "response must be exactly 2 frames (header + payload)"
    rh = unpack_header(rep[0])
    assert (rh.flags & 0x0001) == 0, "response header signals error (bit0 set)"
    # full-size payload, ALL zero bytes
    assert len(rep[1]) == n_tokens * hidden * esize, "payload is not the full n_tokens×hidden×esize"
    assert rep[1] == b"\x00" * (n_tokens * hidden * esize), "null payload is not all-zero (full bytes)"


# ---------------------------------------------------------------------------
# PN-6 defeat / calibration: zero_() is what produces the zeros
# ---------------------------------------------------------------------------


def _min_cfg(tmp_path) -> BackendConfig:
    meta = ModelMetadata(
        hidden_size=8, ffn_intermediate_size=16, activation_fn="silu",
        activation_dtype=torch.float32, quant_scheme="f16", n_experts_per_layer=4)
    return BackendConfig(
        expert_shard_root=str(tmp_path), expert_assignment=[(1, 0)],
        model_metadata=meta, resource_hints={"num_threads": 1})


def test_zero_is_load_bearing(tmp_path):
    cfg = _min_cfg(tmp_path)   # __init__ stores config only; no shard load needed for compute()
    act = torch.zeros((2, 8), dtype=torch.float32)
    ti = torch.tensor([0, 1], dtype=torch.int32)
    ei = torch.tensor([0, 0], dtype=torch.int32)
    w = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # NullBackend: pre-poison out, compute() must zero it.
    out = torch.full((2, 8), 7.0, dtype=torch.float32)
    NullBackend(cfg).compute(act, ti, ei, w, 1, out)
    assert torch.all(out == 0.0), "NullBackend.compute did not zero the out buffer"

    # DEFEAT: a compute() that does nothing leaves the poison — proves zero_() is load-bearing
    # (a no-op would leak stale buffer bytes into the response).
    class _NoOpBackend(NullBackend):
        def compute(self, *a, **k):  # noqa: D401
            pass

    out2 = torch.full((2, 8), 7.0, dtype=torch.float32)
    _NoOpBackend(cfg).compute(act, ti, ei, w, 1, out2)
    assert bool(torch.any(out2 != 0.0)), "calibration: a no-op compute must LEAK the poison " \
        "(else the zero assertion is vacuous)"


# ---------------------------------------------------------------------------
# launcher backend-substitution logic (no process spawn)
# ---------------------------------------------------------------------------


def test_launcher_null_substitutes_backend():
    # T20 D-122 (startup BACKENDS-registry dispatch): startup resolves the backend through the BACKENDS registry (the earlier
    # startup.PytorchCpuBackend hardcode + monkey-patch is retired), so the null leg substitutes
    # by patching the registry entry — which is what startup now actually instantiates.
    import ff_backends
    from ff_backends import PytorchCpuBackend
    real = ff_backends.BACKENDS["pytorch_cpu"]
    assert real is PytorchCpuBackend, "baseline: registry maps pytorch_cpu -> the real backend"
    try:
        profile_worker.install_null_backend()
        assert ff_backends.BACKENDS["pytorch_cpu"] is NullBackend, "null leg must patch the registry"
    finally:
        ff_backends.BACKENDS["pytorch_cpu"] = real


def test_launcher_unknown_backend_exit2():
    rc = profile_worker.main(["--backend", "bogus", "--from-swarm", "x", "--as", "y"])
    assert rc == 2, "unknown --backend must exit 2 without launching"
