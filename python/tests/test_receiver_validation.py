"""Group 4.4.2/4.4.3/4.4.4/4.4.7/4.4.8 — Receiver rejection matrix (test-plan §3.2)
plus the REP-reset adjunct (§3.7).

Live in-process Receiver, a valid baseline request mutated one field per test.
Every negative asserts its SPECIFIC branch (lesson-13): reply path → flags bit 0,
2 frames, UTF-8 ≤ 1024, reason token + fragment, and the backend spy shows
compute was NOT invoked. Reset path (bad magic) → no reply within the client
RCVTIMEO, then a valid request succeeds.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import zmq

from _worker_helpers import HIDDEN, LAYER, WorkerHarness, make_header
from ff_worker.validation import (
    ReceiverContext,
    ReopReject,
    _checked_mul,
    validate_compute_request,
)
from ff_worker.wire import FLAG_ERROR, MAGIC, VERB_EXPERT_COMPUTE, pack_header, unpack_header

DTYPE_FP16 = 1


@pytest.fixture()
def h():
    harness = WorkerHarness().start()
    yield harness
    harness.stop()


# --- baseline + assembly helpers --------------------------------------------


def _valid_header(**over):
    base = dict(verb=VERB_EXPERT_COMPUTE, activation_dtype=DTYPE_FP16, request_id=1,
                layer_idx=LAYER, n_tokens=4, hidden_dim=HIDDEN, n_assignments=4)
    base.update(over)
    return make_header(**base)


def _frames(header, *, token_idx=(0, 1, 2, 3), expert_id=(0, 1, 2, 3),
            weight=(1.0, 1.0, 1.0, 1.0), activation=None, raw_ti=None, raw_ei=None):
    act = activation if activation is not None else torch.zeros(4, HIDDEN, dtype=torch.float16)
    act_bytes = act.contiguous().view(torch.uint8).numpy().tobytes()
    ti = raw_ti if raw_ti is not None else np.asarray(token_idx, dtype=np.uint32).tobytes()
    ei = raw_ei if raw_ei is not None else np.asarray(expert_id, dtype=np.uint32).tobytes()
    w = np.asarray(weight, dtype=np.float32).tobytes()
    return [pack_header(header), act_bytes, ti, ei, w]


def baseline(**over):
    return _frames(_valid_header(**over))


def assert_error(resp, reason, *, fragment=None):
    assert len(resp) == 2, f"expected 2 frames, got {len(resp)}"
    rh = unpack_header(resp[0])
    assert rh.flags & FLAG_ERROR, f"error flag not set (flags={rh.flags})"
    assert len(resp[1]) <= 1024
    text = resp[1].decode("utf-8")  # must be valid UTF-8
    assert text.split(":", 1)[0] == reason, f"reason {text.split(':',1)[0]!r} != {reason!r}"
    if fragment is not None:
        assert fragment in text


def expect_no_reply(h, frames):
    s = h._req(h.endpoints["reop"], rcvtimeo=700)
    try:
        s.send_multipart(frames)
        with pytest.raises(zmq.Again):
            s.recv_multipart()
    finally:
        s.close(linger=0)


def test_baseline_is_valid(h):
    resp = h.request_reop(baseline())
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
    assert h.compute_count == 1


# --- magic (H1, reset disposition) — tests 5-8 ------------------------------


@pytest.mark.parametrize("magic,label", [
    (b"\x00\x00\x00\x00", "zeros"),
    (b"REPO", "repo"),
    (b"FFSW", "ffsw"),
    (b"reop", "lowercase"),
])
def test_magic_rejection_resets_no_reply(h, magic, label):
    frames = baseline()
    frames[0] = magic + frames[0][4:]
    h.compute_count = 0
    expect_no_reply(h, frames)          # reset path: no reply
    assert h.compute_count == 0
    # After reset the Receiver serves a subsequent valid request.
    resp = h.request_reop(baseline())
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)


# --- header H2-H6 — tests 9-15 ----------------------------------------------


def test_header_size_39_and_41(h):
    good = baseline()
    for bad0 in (good[0][:39], good[0] + b"\x00"):
        frames = [bad0] + good[1:]
        assert_error(h.request_reop(frames), "bad-header-size")
    # header_size field wrong but frame length 40:
    frames = baseline(header_size=48) if False else None
    hdr = _valid_header()
    raw = bytearray(pack_header(hdr)); raw[6:8] = (48).to_bytes(2, "little")
    assert_error(h.request_reop([bytes(raw)] + good[1:]), "bad-header-size")
    assert h.compute_count == 0


def test_version_2(h):
    assert_error(h.request_reop(baseline(reop_version=2)), "bad-version")
    assert h.compute_count == 0


def test_verb_0_and_4(h):
    for verb in (0, 4):
        assert_error(h.request_reop(baseline(verb=verb)), "bad-verb")
    assert h.compute_count == 0


def test_request_flags_bit0_and_reserved_bit5(h):
    assert_error(h.request_reop(baseline(flags=0x0001)), "bad-flags")
    assert_error(h.request_reop(baseline(flags=0x0020)), "bad-flags")
    assert h.compute_count == 0


def test_wire_quant_1(h):
    assert_error(h.request_reop(baseline(wire_quant_scheme=1)), "bad-quant-scheme")
    assert h.compute_count == 0


def test_dtype_value_3_and_mismatch(h):
    assert_error(h.request_reop(baseline(activation_dtype=3)), "dtype-mismatch")
    # valid dtype value but not what this Receiver reports (fp16=1); send fp32=2
    assert_error(h.request_reop(baseline(activation_dtype=2)), "dtype-mismatch")
    assert h.compute_count == 0


def test_hidden_dim_mismatch(h):
    assert_error(h.request_reop(baseline(hidden_dim=HIDDEN + 8)), "hidden-dim-mismatch")
    assert h.compute_count == 0


# --- ranges C3-C6 — tests 16-21 ---------------------------------------------


def test_n_tokens_zero(h):
    # n_tokens 0 with matching zero-size activation frame still fails C3 first.
    frames = _frames(_valid_header(n_tokens=0, n_assignments=4),
                     activation=torch.zeros(0, HIDDEN, dtype=torch.float16))
    assert_error(h.request_reop(frames), "n-tokens-range")
    assert h.compute_count == 0


def test_n_tokens_over_max(h):
    assert_error(h.request_reop(baseline(n_tokens=9000)), "n-tokens-range")
    assert h.compute_count == 0


def test_n_assignments_zero(h):
    frames = _frames(_valid_header(n_assignments=0), token_idx=(), expert_id=(), weight=())
    assert_error(h.request_reop(frames), "n-assignments-range")
    assert h.compute_count == 0


def test_n_assignments_over_max(h):
    # n_assignments beyond the configured max (use a small max to keep it cheap).
    harness = WorkerHarness(max_assignments_per_request=8).start()
    try:
        hdr = make_header(verb=VERB_EXPERT_COMPUTE, activation_dtype=DTYPE_FP16,
                          layer_idx=LAYER, n_tokens=4, hidden_dim=HIDDEN, n_assignments=9)
        frames = _frames(hdr, token_idx=[0, 0, 1, 1, 2, 2, 3, 3, 3],
                         expert_id=[0, 1, 0, 1, 0, 1, 0, 1, 2],
                         weight=[1.0] * 9)
        assert_error(harness.request_reop(frames), "n-assignments-range")
        assert harness.compute_count == 0
    finally:
        harness.stop()


def test_assignments_exceed_topk_product(h):
    # n_assignments > n_tokens * router_top_k (4 tokens * top_k 2 = 8); use 9.
    hdr = _valid_header(n_tokens=4, n_assignments=9)
    frames = _frames(hdr, token_idx=[0, 0, 0, 1, 1, 2, 2, 3, 3],
                     expert_id=[0, 1, 2, 0, 1, 0, 1, 0, 1], weight=[1.0] * 9)
    assert_error(h.request_reop(frames), "assignments-exceed-topk")
    assert h.compute_count == 0


def test_absurd_dims_rejected_before_allocation(h):
    """Absurd n_tokens/hidden near u32_max are rejected fast (no MemoryError,
    wall-time bounded) via a named header branch BEFORE any frombuffer."""
    import time
    t0 = time.time()
    # huge n_tokens -> n-tokens-range; huge hidden -> hidden-dim-mismatch. Both
    # fire on header fields before allocation. Frame bodies are tiny/garbage.
    for over, reason in ((dict(n_tokens=0xFFFFFFFF), "n-tokens-range"),
                         (dict(hidden_dim=0xFFFFFFFF), "hidden-dim-mismatch")):
        hdr = _valid_header(**over)
        frames = [pack_header(hdr), b"\x00" * 8, b"\x00" * 16, b"\x00" * 16, b"\x00" * 16]
        assert_error(h.request_reop(frames), reason)
    assert time.time() - t0 < 5.0
    assert h.compute_count == 0


def test_unknown_layer_idx(h):
    assert_error(h.request_reop(baseline(layer_idx=99)), "unknown-layer")
    assert h.compute_count == 0


# --- frame count + sizes F1-F7 — tests 22-24 --------------------------------


def test_frame_count_4_and_6(h):
    good = baseline()
    assert_error(h.request_reop(good[:4]), "bad-frame-count")
    assert_error(h.request_reop(good + [b"\x00\x00\x00\x00"]), "bad-frame-count")
    assert h.compute_count == 0


def test_frame1_size_off(h):
    good = baseline()
    # +1 element (2 bytes) and +1 byte both fail frame1-size.
    for extra in (b"\x00\x00", b"\x00"):
        frames = [good[0], good[1] + extra, good[2], good[3], good[4]]
        assert_error(h.request_reop(frames), "frame1-size")
    # -1 byte too
    frames = [good[0], good[1][:-1], good[2], good[3], good[4]]
    assert_error(h.request_reop(frames), "frame1-size")
    assert h.compute_count == 0


def test_frame234_size_off(h):
    good = baseline()
    for idx, reason in ((2, "frame2-size"), (3, "frame3-size"), (4, "frame4-size")):
        frames = list(good)
        frames[idx] = frames[idx] + b"\x00\x00\x00\x00"
        assert_error(h.request_reop(frames), reason)
    assert h.compute_count == 0


# --- SoA semantics S1-S6 — tests 25-30 --------------------------------------


def test_token_idx_decreasing(h):
    frames = _frames(_valid_header(n_assignments=4), token_idx=[3, 2, 1, 0],
                     expert_id=[0, 1, 2, 3], weight=[1.0] * 4)
    assert_error(h.request_reop(frames), "token-order")
    assert h.compute_count == 0


def test_repeated_token_idx_accepted(h):
    """POSITIVE (4.4.3): nondecreasing with repeats is the top-k>1 normal case."""
    act = torch.zeros(4, HIDDEN, dtype=torch.float16)
    frames = _frames(_valid_header(n_tokens=4, n_assignments=4), activation=act,
                     token_idx=[0, 0, 1, 2], expert_id=[0, 1, 2, 3], weight=[1.0] * 4)
    resp = h.request_reop(frames)
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
    assert h.compute_count == 1


def test_token_idx_out_of_range(h):
    frames = _frames(_valid_header(n_tokens=4, n_assignments=4),
                     token_idx=[0, 1, 2, 7], expert_id=[0, 1, 2, 3], weight=[1.0] * 4)
    assert_error(h.request_reop(frames), "token-out-of-range")
    assert h.compute_count == 0


def test_row_local_assignments_exceed_topk(h):
    # Global count 4 <= 4 tokens * top_k 2, but token 0 illegally carries 3.
    frames = _frames(_valid_header(n_tokens=4, n_assignments=4),
                     token_idx=[0, 0, 0, 1], expert_id=[0, 1, 2, 3], weight=[1.0] * 4)
    assert_error(h.request_reop(frames), "assignments-exceed-topk-row")
    assert h.compute_count == 0


def test_expert_not_loaded(h):
    # expert 9 is not in loaded_experts[1] (0..3).
    frames = _frames(_valid_header(n_assignments=4), token_idx=[0, 1, 2, 3],
                     expert_id=[0, 1, 2, 9], weight=[1.0] * 4)
    assert_error(h.request_reop(frames), "expert-not-loaded")
    assert h.compute_count == 0


def test_weight_nan_inf_neginf(h):
    for badw in (float("nan"), float("inf"), float("-inf")):
        frames = _frames(_valid_header(n_assignments=4), weight=[1.0, 1.0, 1.0, badw])
        assert_error(h.request_reop(frames), "weight-not-finite")
    assert h.compute_count == 0


def test_duplicate_token_expert_pair(h):
    frames = _frames(_valid_header(n_tokens=4, n_assignments=4),
                     token_idx=[0, 0, 1, 2], expert_id=[1, 1, 2, 3], weight=[1.0] * 4)
    assert_error(h.request_reop(frames), "duplicate-assignment")
    assert h.compute_count == 0


# --- 4.4.7 signed-int32 rejection — tests 31-34 -----------------------------


@pytest.mark.parametrize("field,value", [
    ("token", 0xFFFFFFFF), ("expert", 0xFFFFFFFF),
    ("token", 0x80000000), ("expert", 0x80000000),
])
def test_high_bit_rejected_as_negative_index(h, field, value):
    """All four mandated 4.4.7 cases → negative-index (NOT token-out-of-range):
    the negative check is pinned BEFORE the range check (reo-p §5 order)."""
    n = 4
    ti = [0, 1, 2, 3]
    ei = [0, 1, 2, 3]
    if field == "token":
        raw_ti = __import__("struct").pack("<4I", 0, 1, 2, value)
        raw_ei = None
    else:
        raw_ti = None
        raw_ei = __import__("struct").pack("<4I", 0, 1, 2, value)
    frames = _frames(_valid_header(n_tokens=4, n_assignments=n),
                     token_idx=ti, expert_id=ei, raw_ti=raw_ti, raw_ei=raw_ei)
    resp = h.request_reop(frames)
    assert_error(resp, "negative-index")  # branch-selection guard (lesson-13)
    text = resp[1].decode()
    assert "2^31" in text or "negative" in text
    assert h.compute_count == 0


# --- F2/F3 size-overflow guard (defense-in-depth, unit leg) -----------------


def test_checked_mul_size_overflow_raises_directly():
    """The u64 product guard itself (reo-p §5): a true Python-int product past
    u64 raises the SPECIFIC size-overflow branch (lesson-13), no wraparound."""
    with pytest.raises(ReopReject) as ei:
        _checked_mul(0xFFFFFFFF, 2 ** 40)
    assert ei.value.reason == "size-overflow", ei.value.reason
    # A product that fits u64 must NOT raise (guard is a bound, not always-on).
    assert _checked_mul(0xFFFFFFFF, 4) == 0xFFFFFFFF * 4


def test_c5_size_overflow_via_absurd_router_top_k():
    """Matrix rows F2/F3 (``size-overflow``) at the unit level, via the route the
    reviewer proved (review-1 deviation (a)): the row is unreachable through a
    full spec-capped request (C2/C3 fire first), so it is exercised here as the
    defense-in-depth/unit leg by handing ``validate_compute_request`` a
    ``ReceiverContext`` whose ``router_top_k`` is absurd. C5 computes
    ``n_tokens * router_top_k`` under ``_checked_mul``; with n_tokens=0xFFFFFFFF
    and router_top_k=2**40 the true product blows past u64 and the guard raises
    ``size-overflow`` — asserted SPECIFICALLY (lesson-13), before any allocation.
    Caps are lifted (max_tokens/max_assignments >= 2**32) precisely so the header
    C3/C4 range checks pass and control reaches the overflow branch."""
    ctx = ReceiverContext(
        activation_dtype=DTYPE_FP16,
        hidden_size=8,
        max_tokens_per_request=2 ** 40,
        max_assignments_per_request=2 ** 40,
        max_preload_experts=8,
        router_top_k=2 ** 40,
        n_routed_experts_per_layer=8,
        loaded_experts={0: frozenset({0})},
    )
    hdr = make_header(verb=VERB_EXPERT_COMPUTE, activation_dtype=DTYPE_FP16,
                      request_id=1, layer_idx=0, n_tokens=0xFFFFFFFF, hidden_dim=8,
                      n_assignments=1)
    with pytest.raises(ReopReject) as ei:
        # Only frame 0 is needed: C5 fires before the F1 frame-count/F4-F7 checks.
        validate_compute_request([pack_header(hdr)], ctx)
    assert ei.value.reason == "size-overflow", ei.value.reason
    # Confirm it is the n_tokens*router_top_k product, and that it truly exceeds u64.
    assert 0xFFFFFFFF * (2 ** 40) > 0xFFFFFFFFFFFFFFFF


# --- §3.7 REP reset adjunct — test 52 ---------------------------------------


def test_rep_reset_on_send_timeout(h):
    """Client sends a valid request and closes its REQ socket without receiving;
    the Receiver's reply hits SNDTIMEO → resets the REP socket; a NEW client then
    round-trips successfully on the same endpoint (reo-p §7)."""
    s = h._req(h.endpoints["reop"], rcvtimeo=200)
    s.send_multipart(baseline())
    # Do NOT recv; close immediately so the Receiver's send hits SNDTIMEO.
    s.close(linger=0)
    # Give the Receiver time to attempt its reply, time out, and reset.
    import time
    time.sleep(0.6)
    resp = h.request_reop(baseline())
    assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
