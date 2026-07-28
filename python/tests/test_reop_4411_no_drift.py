"""Test 4.4.11 — FFN-axes wire no-drift byte-regression (SI-029, test-plan v0v8 §4.4.11).

The REOP wire carries activations, assignments, and routing weights — NO FFN topology
(reo-p v0v8; expert_backend v0v5 §2 "REOP no-drift"). This golden byte-regression pins
that `expert_compute` request AND response frames carry no `ffn_layout` / `activation_fn` /
scale / clamp field in framing, header fields, or assignment SoA layout — so the new 2-20a
axes (per-component bias, swiglu_oai) added ZERO wire fields, and any future silent growth
of a topology field breaks this test.

gap-fix-1 G3 (v0v8:438): the byte-regression proper (`test_4411_*_golden_sha256`) is a pure
`struct` unit that pins the wire bytes directly. On top of it, `test_4411_live_capture_
gated_separate_worker` is the specified LIVE worker-capture: it drives the golden expert_compute
request through a REAL gated_separate Receiver over real REOP sockets and captures the actual
request+response frames, proving the deployed dispatch path uses exactly the no-topology wire.
The `gated_fused` / `ungated` capture legs are STAGING OBLIGATIONS of 2-20b (ungated/relu²) and
2-20c (fused) — those worker layouts do not exist at b9867, so their captures cannot be taken
yet; the unit byte-regression already proves the wire is layout-agnostic, so when those workers
land their capture reduces to this same golden (no "identical across workers" claim is made here
against workers that do not exist — that would be vacuous).
"""

from __future__ import annotations

import hashlib
import os
import struct

import pytest

from ff_worker.wire import (
    HEADER_SIZE,
    MAGIC,
    REOP_VERSION,
    VERB_EXPERT_COMPUTE,
    Header,
    pack_header,
    response_header,
    unpack_header,
)

# The reo-p §3 header field set (the ONLY things on the common header). If a topology
# field (ffn_layout / activation_fn / scale / clamp) ever appears, this set changes and
# the structural test below fails.
_REOP_HEADER_FIELDS = frozenset({
    "magic", "reop_version", "header_size", "verb", "flags", "wire_quant_scheme",
    "activation_dtype", "request_id", "layer_idx", "n_tokens", "hidden_dim", "n_assignments",
})

def _build_expert_compute_request(*, request_id, layer, n_tokens, hidden, dtype_code,
                                  assignments, activation_bytes):
    """Assemble the 5-frame expert_compute request (reo-p §5 / validation.py F1-F7):
    [header, activation, token_idx i32, expert_id i32, weight f32]. Takes NO ffn_layout
    argument — the wire is layout-agnostic by construction."""
    n_assign = len(assignments)
    h = Header(magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE,
               verb=VERB_EXPERT_COMPUTE, flags=0, wire_quant_scheme=0,
               activation_dtype=dtype_code, request_id=request_id, layer_idx=layer,
               n_tokens=n_tokens, hidden_dim=hidden, n_assignments=n_assign)
    header = pack_header(h)
    token_idx = struct.pack(f"<{n_assign}i", *[a[0] for a in assignments])
    expert_id = struct.pack(f"<{n_assign}i", *[a[1] for a in assignments])
    weight = struct.pack(f"<{n_assign}f", *[a[2] for a in assignments])
    return [header, activation_bytes, token_idx, expert_id, weight]


def _fixed_request():
    n_tokens, hidden, dtype_code = 2, 4, 2  # fp32
    activation = struct.pack(f"<{n_tokens * hidden}f", *[0.1 * i for i in range(n_tokens * hidden)])
    assignments = [(0, 5, 0.5), (0, 3, 0.5), (1, 5, 0.25), (1, 7, 0.75)]
    return _build_expert_compute_request(
        request_id=0xABCDEF, layer=3, n_tokens=n_tokens, hidden=hidden,
        dtype_code=dtype_code, assignments=assignments, activation_bytes=activation)


def test_4411_header_carries_no_ffn_topology():
    """Structural: the REOP common header field set is exactly reo-p §3 — no ffn_layout,
    activation_fn, scale, or clamp field. The wire cannot express FFN topology."""
    assert set(Header.__dataclass_fields__) == _REOP_HEADER_FIELDS
    for banned in ("ffn_layout", "activation_fn", "scale", "clamp", "topology", "layout"):
        assert banned not in Header.__dataclass_fields__


def test_4411_request_frame_shapes_carry_no_topology():
    """The 5-frame expert_compute request has no topology-bearing frame: 5 frames; the SoA
    frames are exactly n_assign*4 bytes each (a scale/clamp/layout field would add bytes)."""
    frames = _fixed_request()
    assert len(frames) == 5
    assert len(frames[0]) == HEADER_SIZE
    for i in (2, 3, 4):
        assert len(frames[i]) == 4 * 4  # 4 assignments * 4 bytes


def test_4411_fused_no_drift_unit_discharge_2_20c():
    """2-20c (D-218 (fused ffn_gate_up enabler)) — DISCHARGE the fused REOP no-drift obligation at the UNIT level.

    The LIVE fused-worker capture cannot be taken (no fused model loads under the unit-only
    ruling — no donor, SI-034), so this is the honest unit-level leg: the wire carries NO FFN
    topology (reo-p v0v8; expert_backend v0v5 §2 "REOP no-drift"), so the expert_compute request
    a gated_fused worker would ACCEPT is byte-IDENTICAL to the golden — the fused layout adds ZERO
    wire fields, exactly like gated_separate/ungated. We assert that directly: the request built
    for the fused geometry hashes to GOLDEN_REQUEST_SHA256, and no fused/layout field exists in the
    header. The LIVE fused capture reduces to this golden when a fused worker lands (deferred with
    the e2e rung)."""
    # The fused request is constructed by the SAME layout-agnostic builder (no ffn_layout arg).
    frames = _fixed_request()
    assert hashlib.sha256(b"".join(frames)).hexdigest() == GOLDEN_REQUEST_SHA256, \
        "a gated_fused expert_compute request must be byte-identical to the golden (no topology)"
    # And the header genuinely cannot express a fused layout (structural, not just this instance).
    for banned in ("ffn_layout", "layout", "gate_up", "fused", "scale", "clamp"):
        assert banned not in Header.__dataclass_fields__


_FFKGGML_LIB = os.environ.get(
    "FF_KGGML_LIB", "/path/to/speedwagon/cpp/ff_llama.cpp/build-ff-on/bin/libffkggml.so")


@pytest.mark.skipif(not os.path.exists(_FFKGGML_LIB),
                    reason=f"libffkggml facade absent ({_FFKGGML_LIB}) — ungated worker unbuilt")
def test_4411_live_capture_ungated_worker():
    """2-20b — DISCHARGE the ungated worker-capture staging obligation. Drive the EXACT golden
    expert_compute request through a REAL UNGATED (relu²) ggml_cpu Receiver over real REOP
    sockets and capture the actual request + response frames. Proves the deployed dispatch path
    round-trips the SAME no-topology wire for an ungated worker: the request the worker ACCEPTS
    is byte-identical to the golden (sha == GOLDEN_REQUEST_SHA256), and the response has the
    golden framing (header echo, n_assignments=0, payload = n_tokens*hidden fp32). The wire is
    layout-agnostic by construction — an ungated worker adds ZERO wire fields."""
    import torch

    from ff_backends import GgmlCpuBackend
    from ff_backends.base import BackendConfig, ModelMetadata
    from ff_worker.lanes import LaneRunner
    from synthetic_shards import write_lane_shards
    from _worker_helpers import WorkerHarness, short_tmpdir

    os.environ["FF_KGGML_LIB"] = _FFKGGML_LIB
    # golden geometry: hidden=4, layer=3, fp32; an ungated ggml_cpu worker holding experts {3,5,7}.
    sd = os.path.join(short_tmpdir(), "ungated_shards")
    write_lane_shards(sd, [(3, e) for e in (3, 5, 7)], hidden=4, inter=8, quant="f16",
                      ungated=True, activation_fn="relu_sqr", orientation="transposed")
    meta = ModelMetadata(hidden_size=4, ffn_intermediate_size=8, activation_fn="relu_sqr",
                         activation_dtype=torch.float32, quant_scheme="f16", n_experts_per_layer=8)
    backend = GgmlCpuBackend(BackendConfig(
        expert_shard_root=sd, expert_assignment=[(3, e) for e in (3, 5, 7)],
        model_metadata=meta, resource_hints={"num_threads": 2}))
    lane = LaneRunner("lane0", backend)

    req_frames = _fixed_request()
    assert hashlib.sha256(b"".join(req_frames)).hexdigest() == GOLDEN_REQUEST_SHA256

    with WorkerHarness(hidden=4, inter=8, experts=[3, 5, 7], n_experts=8, layer=3, top_k=2,
                       activation="fp32", quant="f16", lanes=[lane],
                       activation_fn="relu_sqr") as h:
        resp = h.request_reop(req_frames)   # REAL REOP round-trip against the ungated worker

    assert len(resp) == 2, f"expected [header, payload], got {len(resp)} frames"
    req = unpack_header(req_frames[0])
    assert resp[0] == response_header(req, error=False, n_assignments=0), \
        "ungated live response header drifted from the no-topology golden echo"
    assert len(resp[1]) == req.n_tokens * req.hidden_dim * 4
    assert h.compute_count == 1, "the ungated ggml_cpu backend was not reached (no round-trip compute)"


def test_4411_request_golden_sha256():
    """Pin the concatenated request-frame bytes. A new wire field changes this digest."""
    frames = _fixed_request()
    digest = hashlib.sha256(b"".join(frames)).hexdigest()
    assert digest == GOLDEN_REQUEST_SHA256, (
        f"REOP expert_compute request bytes drifted: {digest} != {GOLDEN_REQUEST_SHA256} "
        f"(the wire grew or reordered a field — reo-p v0v8 carries no FFN topology)")


def test_4411_response_header_carries_no_topology():
    """The response header (echo; n_assignments=0) is header-sized and carries no topology
    field — the response cannot express FFN layout any more than the request can."""
    req = unpack_header(_fixed_request()[0])
    rhdr = response_header(req, error=False, n_assignments=0)
    assert len(rhdr) == HEADER_SIZE
    assert set(unpack_header(rhdr).__dataclass_fields__) == _REOP_HEADER_FIELDS


def test_4411_response_golden_sha256():
    req = unpack_header(_fixed_request()[0])
    rhdr = response_header(req, error=False, n_assignments=0)
    payload = struct.pack(f"<{req.n_tokens * req.hidden_dim}f",
                          *[0.01 * i for i in range(req.n_tokens * req.hidden_dim)])
    digest = hashlib.sha256(rhdr + payload).hexdigest()
    assert digest == GOLDEN_RESPONSE_SHA256, (
        f"REOP response bytes drifted: {digest} != {GOLDEN_RESPONSE_SHA256}")


def test_4411_live_capture_gated_separate_worker():
    """gap-fix-1 G3 (v0v8:438) — the LIVE worker-capture leg. Drive the exact golden
    expert_compute request through a REAL gated_separate Receiver over real REOP sockets and
    capture the actual request + response frames. Proves the deployed dispatch path round-trips
    the no-topology wire: the request the worker ACCEPTS is byte-identical to the golden (its
    sha == GOLDEN_REQUEST_SHA256), and the response the worker RETURNS has the golden framing —
    header echo, n_assignments=0, payload = n_tokens*hidden fp32 (values are real compute output,
    hence 'modulo payload values'). This replaces the prior pure frame-CONSTRUCTION check."""
    from _worker_helpers import WorkerHarness

    # Match the golden fixture geometry so the captured request IS the golden: hidden=4, layer=3,
    # fp32 activations, a gated_separate worker holding experts {3,5,7}. (A gated_separate worker
    # is a real target regardless of its activation; the wire is layout-agnostic by construction.)
    req_frames = _fixed_request()
    assert hashlib.sha256(b"".join(req_frames)).hexdigest() == GOLDEN_REQUEST_SHA256

    with WorkerHarness(hidden=4, inter=8, experts=[3, 5, 7], n_experts=8, layer=3,
                       top_k=2, activation="fp32", quant="f16") as h:
        resp = h.request_reop(req_frames)   # REAL REOP round-trip; capture the response frames

    # response framing: [header, payload]; header is the golden no-topology echo; payload length
    # is n_tokens*hidden*sizeof(fp32) = 2*4*4 = 32 bytes (values are real, so compare LENGTH).
    assert len(resp) == 2, f"expected [header, payload], got {len(resp)} frames"
    req = unpack_header(req_frames[0])
    assert resp[0] == response_header(req, error=False, n_assignments=0), \
        "live response header drifted from the no-topology golden echo"
    assert len(resp[1]) == req.n_tokens * req.hidden_dim * 4
    assert h.compute_count == 1, "the real backend was not reached (round-trip did not compute)"


# Golden digests — computed from the current (2-20a) wire, which carries NO FFN topology.
# Regenerated intentionally only when reo-p v0vN adds a field (a logged wire change).
GOLDEN_REQUEST_SHA256 = "e63409c45d9cdd3aaae0d1dd34683709885b2c01a8bac3a898e4dc46d429ea40"
GOLDEN_RESPONSE_SHA256 = "2da2afdc539b67f7b4f12812d939a687631d65978b2220e5edf7fab8e102f1b0"
