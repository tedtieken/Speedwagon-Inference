"""Group 4.4 compute + response (test-plan §3.3) and lane recombination (§3.4).

Golden compute is checked against an INDEPENDENT fp32 reference implemented in
the test (a naive per-assignment loop; NOT imported from ff_backends). Tolerance
is exact after casting the reference through the activation dtype — top-k ≤ 2
means ≤ 2 terms per output row, so accumulation is commutative and the compare
is bitwise.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from _worker_helpers import HIDDEN, LAYER, WorkerHarness, compute_frames, make_header
from ff_worker.validation import ComputeRequest
from ff_worker.wire import (
    FLAG_ERROR,
    VERB_EXPERT_COMPUTE,
    Header,
    pack_header,
    unpack_header,
)

DTYPE_FP16 = 1


@pytest.fixture()
def h():
    harness = WorkerHarness().start()
    yield harness
    harness.stop()


def _reference(shards, activation, token_idx, expert_id, weight, hidden, dtype, layer=LAYER):
    """Naive per-assignment fp32 FFN loop, accumulated in the output dtype."""
    n = activation.shape[0]
    out = torch.zeros(n, hidden, dtype=dtype)
    for t, e, w in zip(token_idx, expert_id, weight):
        sa = shards[(layer, int(e))]
        a = activation[int(t)].to(torch.float32)
        g = a @ torch.from_numpy(sa.gate)
        u = a @ torch.from_numpy(sa.up)
        hidden_act = F.silu(g) * u
        eo = (hidden_act @ torch.from_numpy(sa.down)) * float(w)
        out[int(t)] += eo.to(dtype)
    return out


def _payload_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def test_compute_golden_single_token(h):
    torch.manual_seed(1)
    act = torch.randn(1, HIDDEN, dtype=torch.float16)
    ti, ei, w = [0, 0], [0, 1], [0.6, 0.4]
    resp = h.request_reop(compute_frames(activation=act, token_idx=ti, expert_id=ei,
                                         weight=w, dtype_code=DTYPE_FP16))
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
    ref = _reference(h.shards, act, ti, ei, w, HIDDEN, torch.float16)
    assert resp[1] == _payload_bytes(ref)


def test_compute_golden_batch(h):
    torch.manual_seed(2)
    act = torch.randn(8, HIDDEN, dtype=torch.float16)
    # mixed per-token counts; token 5 has ZERO assignments (row must be exactly 0).
    ti = [0, 0, 1, 2, 2, 3, 4, 6, 7]
    ei = [0, 1, 2, 0, 3, 1, 2, 0, 3]
    w = [0.5, 0.5, 1.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0]
    resp = h.request_reop(compute_frames(activation=act, token_idx=ti, expert_id=ei,
                                         weight=w, dtype_code=DTYPE_FP16))
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
    ref = _reference(h.shards, act, ti, ei, w, HIDDEN, torch.float16)
    assert resp[1] == _payload_bytes(ref)
    # token 5's row is exactly zero.
    out = torch.frombuffer(bytearray(resp[1]), dtype=torch.float16).reshape(8, HIDDEN)
    assert torch.equal(out[5], torch.zeros(HIDDEN, dtype=torch.float16))


def test_response_header_echo(h):
    act = torch.zeros(4, HIDDEN, dtype=torch.float16)
    fr = compute_frames(activation=act, token_idx=[0, 1, 2, 3], expert_id=[0, 1, 2, 3],
                        weight=[1.0] * 4, dtype_code=DTYPE_FP16, request_id=0xDEADBEEF,
                        layer_idx=LAYER)
    resp = h.request_reop(fr)
    rh = unpack_header(resp[0])
    assert rh.verb == VERB_EXPERT_COMPUTE
    assert rh.request_id == 0xDEADBEEF
    assert rh.layer_idx == LAYER
    assert rh.n_tokens == 4
    assert rh.hidden_dim == HIDDEN
    assert rh.activation_dtype == DTYPE_FP16
    assert rh.n_assignments == 0
    assert rh.flags == 0
    assert len(resp[1]) == 4 * HIDDEN * 2


def test_out_buffer_reuse_no_stale_rows(h):
    """PIN (test-plan 3.3/38): request A touches all rows with nonzero values;
    request B (fewer assignments) → B's unhit rows are exactly zero. Can-fail:
    comment out `.zero_()` in pytorch_cpu.compute (recorded in lab-notes)."""
    torch.manual_seed(3)
    actA = torch.randn(4, HIDDEN, dtype=torch.float16) * 4  # large → clearly nonzero rows
    respA = h.request_reop(compute_frames(activation=actA, token_idx=[0, 1, 2, 3],
                                          expert_id=[0, 1, 2, 3], weight=[1.0] * 4,
                                          dtype_code=DTYPE_FP16))
    outA = torch.frombuffer(bytearray(respA[1]), dtype=torch.float16).reshape(4, HIDDEN)
    # Precondition that makes the competing behavior reachable: A's rows 1..3 nonzero.
    assert all(bool(outA[r].abs().sum() > 0) for r in (1, 2, 3))
    # Request B: same n_tokens, only token 0 assigned → rows 1..3 must be zero.
    actB = torch.randn(4, HIDDEN, dtype=torch.float16)
    respB = h.request_reop(compute_frames(activation=actB, token_idx=[0], expert_id=[0],
                                          weight=[1.0], dtype_code=DTYPE_FP16))
    outB = torch.frombuffer(bytearray(respB[1]), dtype=torch.float16).reshape(4, HIDDEN)
    for r in (1, 2, 3):
        assert torch.equal(outB[r], torch.zeros(HIDDEN, dtype=torch.float16)), \
            f"row {r} not zeroed on reuse — stale data leaked"


def test_pass_agnosticism_bitwise(h):
    """PIN (4.4.10/39): identical input row + identical assignment for a shared
    token, n_tokens=1 vs n_tokens=64 → the shared row's output bytes are BITWISE
    identical. Can-fail: inject `if n_tokens > 1:` scaling into compute."""
    torch.manual_seed(4)
    row = torch.randn(HIDDEN, dtype=torch.float16)

    act1 = row.reshape(1, HIDDEN).clone()
    resp1 = h.request_reop(compute_frames(activation=act1, token_idx=[0], expert_id=[2],
                                          weight=[0.75], dtype_code=DTYPE_FP16))
    out1 = torch.frombuffer(bytearray(resp1[1]), dtype=torch.float16).reshape(1, HIDDEN)

    act64 = torch.randn(64, HIDDEN, dtype=torch.float16)
    act64[0] = row  # shared token row identical
    resp64 = h.request_reop(compute_frames(activation=act64, token_idx=[0], expert_id=[2],
                                           weight=[0.75], dtype_code=DTYPE_FP16))
    out64 = torch.frombuffer(bytearray(resp64[1]), dtype=torch.float16).reshape(64, HIDDEN)

    assert torch.equal(out1[0], out64[0]), "shared row differs between batch sizes"


def test_backend_exception_becomes_error_frame(h):
    """Generic + BackendComputeError + BackendTimeoutError all → backend-error
    frame, and the next valid request on the same socket succeeds (no escape)."""
    from ff_backends import BackendComputeError, BackendTimeoutError

    good = compute_frames(activation=torch.zeros(1, HIDDEN, dtype=torch.float16),
                          token_idx=[0], expert_id=[0], weight=[1.0], dtype_code=DTYPE_FP16)
    backend = h.receiver.cfg.lanes[0].backend
    orig = backend.compute
    for exc in (RuntimeError("boom"), BackendComputeError("bc"), BackendTimeoutError("to")):
        def _raise(*a, _e=exc, **k):
            raise _e
        backend.compute = _raise
        resp = h.request_reop(good)
        rh = unpack_header(resp[0])
        assert rh.flags & FLAG_ERROR
        assert resp[1].decode("utf-8").split(":", 1)[0] == "backend-error"
        backend.compute = orig
        ok = h.request_reop(good)
        assert not (unpack_header(ok[0]).flags & FLAG_ERROR)


def test_error_frame_utf8_truncation(h):
    """Force an error whose message exceeds 1024 bytes ending in multibyte chars
    → frame decodes as UTF-8 and is ≤ 1024 bytes (character-boundary truncation)."""
    backend = h.receiver.cfg.lanes[0].backend
    huge = "é" * 2000  # 2-byte-per-char UTF-8, 4000 bytes
    backend.compute = lambda *a, **k: (_ for _ in ()).throw(RuntimeError(huge))
    good = compute_frames(activation=torch.zeros(1, HIDDEN, dtype=torch.float16),
                          token_idx=[0], expert_id=[0], weight=[1.0], dtype_code=DTYPE_FP16)
    resp = h.request_reop(good)
    assert len(resp[1]) <= 1024
    resp[1].decode("utf-8")  # must not raise — truncated at a char boundary


# --- §3.4 lane recombination (unit-level, N-lane pin) — test 42 --------------


class _FakeBackend:
    def __init__(self, layer, expert, value):
        self._le = [(layer, expert)]
        self.value = value

    def describe(self):
        from ff_backends import BackendDescription
        return BackendDescription("fake", "fp16", ["none"], list(self._le), 0)

    def ready(self):
        return True

    def load(self):
        pass

    def shutdown(self):
        pass


class _FakeLane:
    def __init__(self, name, layer, expert, value):
        self.name = name
        self.backend = _FakeBackend(layer, expert, value)

    def ready(self):
        return True

    def load(self):
        pass

    def shutdown(self):
        pass

    def compute_into(self, activation, token_idx, expert_id, weight, layer_idx, out):
        out.zero_()
        rows = token_idx.to(torch.int64)
        out[rows] = self.backend.value  # order-sensitive constant contribution


def _fake_receiver(lanes, hidden):
    from ff_worker.receiver import Receiver, ReceiverConfig
    cfg = ReceiverConfig(
        management_endpoint="ipc:///tmp/na-m", reop_endpoint="ipc:///tmp/na-r",
        preload_endpoint="ipc:///tmp/na-p", worker_box_name="b", model_identity="m",
        hidden_size=hidden, ffn_intermediate_size=hidden, activation_fn="silu",
        activation_dtype_name="fp16", activation_dtype_code=1, weight_dtype_or_quant="f16",
        n_routed_experts_per_layer=8, n_shared_experts_per_layer=0, router_top_k=8,
        n_layers=3, moe_layers=(1,), max_tokens_per_request=8,
        max_assignments_per_request=64, max_preload_experts=64, reop_timeout_ms=1000,
        lanes=lanes)
    r = Receiver(cfg)
    r.load()  # builds ctx + _out + _partial from the fake backends
    return r


def test_lane_recombination_declaration_order():
    """PIN (test-plan 3.4/42): TWO+ fake lanes write order-sensitive fp16
    contributions; the Receiver accumulates in DECLARATION order regardless of
    lane name / completion order. Can-fail: sort lanes lexically before
    accumulation (recorded in lab-notes)."""
    hidden = 4
    tiny = 2.0 ** -11
    # Declaration order: big first, then two tinies. Names chosen so lexical sort
    # ("a","b","m") reverses the order — the mutation target.
    lanes = [_FakeLane("m", 1, 0, 1.0), _FakeLane("a", 1, 1, tiny), _FakeLane("b", 1, 2, tiny)]

    # Calibration: the two accumulation orders MUST differ in fp16, else vacuous.
    decl = torch.zeros(hidden, dtype=torch.float16)
    for v in (1.0, tiny, tiny):
        decl = decl + torch.full((hidden,), v, dtype=torch.float16)
    lex = torch.zeros(hidden, dtype=torch.float16)
    for v in (tiny, tiny, 1.0):
        lex = lex + torch.full((hidden,), v, dtype=torch.float16)
    assert not torch.equal(decl, lex), "calibration failed: orders do not differ in fp16"

    r = _fake_receiver(lanes, hidden)
    hdr = make_header(verb=VERB_EXPERT_COMPUTE, activation_dtype=1, n_tokens=1,
                      hidden_dim=hidden, n_assignments=3, layer_idx=1)
    req = ComputeRequest(
        header=hdr,
        activation=torch.zeros(1, hidden, dtype=torch.float16),
        token_idx=torch.tensor([0, 0, 0], dtype=torch.int32),
        expert_id=torch.tensor([0, 1, 2], dtype=torch.int32),
        weight=torch.ones(3, dtype=torch.float32),
        frames=[])
    out = r._recombine(req)
    assert torch.equal(out[0], decl), "recombination did not follow declaration order"
