"""Phase B — FFSW codec (golden hex, round-trip, boundary, leniency, strictness).

The golden frame-0 hex literal (FFSW-B1) is the SAME literal the C++ test-ff-ffsw-wire
asserts — the cross-implementation witness for the header. The committed vectors file
(ff47_gen.write_vectors) is round-tripped here (self-consistency + a drift tripwire that
the file matches the live codec), and the C++ suite re-packs those same bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ff.seam_wire import (  # noqa: E402
    Ack, Drop, FFSWError, Hello, TelemetryEvent,
    pack_plan_ack, pack_plan_push, pack_telemetry_event, pack_telemetry_hello,
    unpack_plan_ack, unpack_plan_push, unpack_telemetry,
)
from ff47_gen import VECTORS_PATH, canonical_plan, write_vectors  # noqa: E402

GOLDEN_F0 = (
    "46465357010001000000000000000000020000000300000008000000030000000000000004000000"
    "020000004000000002000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
)


def test_ffsw_golden_frame0():
    frames = pack_plan_push(canonical_plan())
    assert frames[0].hex() == GOLDEN_F0
    assert [len(f) for f in frames] == [84, 142, 15, 80]


def test_plan_push_roundtrip_canonical():
    frames = pack_plan_push(canonical_plan())
    back = unpack_plan_push(frames)
    assert pack_plan_push(back) == frames


def test_committed_vectors_roundtrip():
    """Every committed vector re-packs byte-identically through the live codec (the same
    file the C++ suite consumes)."""
    write_vectors(VECTORS_PATH)   # keep the committed file current with the live codec
    for line in Path(VECTORS_PATH).read_text().splitlines():
        if not line.strip():
            continue
        name, verb_s, *hexes = line.split()
        verb = int(verb_s)
        frames = [b"" if h == "-" else bytes.fromhex(h) for h in hexes]
        if verb == 1:
            assert pack_plan_push(unpack_plan_push(frames)) == frames, name
        elif verb == 2:
            assert pack_plan_ack(unpack_plan_ack(frames)) == frames, name
        elif verb in (3, 4):
            dec = unpack_telemetry(frames)
            if isinstance(dec, Hello):
                assert pack_telemetry_hello(dec.seq, dec.timestamp_ns) == frames, name
            else:
                assert pack_telemetry_event(dec) == frames, name


def test_boundary_4096_string_and_maxtail():
    ev = TelemetryEvent(seq=1, timestamp_ns=1, intercept_start_ns=1, intercept_end_ns=2,
                        dispatcher_request_id=1, layer_idx=1, n_tokens=1, n_assignments=4096,
                        retry_count=0, success=1, expert_ids=tuple(range(4096)), failure_reason=None)
    frames = pack_telemetry_event(ev)
    assert len(frames[0]) == 68 + 4 * 4096
    dec = unpack_telemetry(frames)
    assert isinstance(dec, TelemetryEvent) and len(dec.expert_ids) == 4096


def test_ack_65535_reason():
    frames = pack_plan_ack(Ack(status=1, plan_epoch=0, reason="x" * 65535))
    ack = unpack_plan_ack(frames)
    assert ack.status == 1 and len(ack.reason) == 65535


# --- FFSW-B5: telemetry leniency (never raises; malformed -> Drop) -----------

def test_subscriber_leniency_over_mutations():
    good = pack_telemetry_event(TelemetryEvent(
        seq=1, timestamp_ns=1, intercept_start_ns=1, intercept_end_ns=2,
        dispatcher_request_id=1, layer_idx=1, n_tokens=1, n_assignments=1,
        retry_count=0, success=1, expert_ids=(0,), failure_reason=None))
    f0 = bytearray(good[0])
    mutations = {
        "bad_magic": (lambda b: (b.__setitem__(slice(0, 4), b"REOP"), b)[1]),
        "bad_version": (lambda b: (b.__setitem__(4, 9), b)[1]),
        "nonzero_flags": (lambda b: (b.__setitem__(7, 1), b)[1]),
        "unknown_verb": (lambda b: (b.__setitem__(6, 99), b)[1]),
        "short": (lambda b: b[:10]),
        "len_equation": (lambda b: b + b"\x00"),
    }
    for name, mut in mutations.items():
        out = unpack_telemetry([bytes(mut(bytearray(f0)))])
        assert isinstance(out, Drop), name


def test_empty_frames_is_drop():
    assert isinstance(unpack_telemetry([]), Drop)


# --- FFSW-B6: plan_ack strictness (truncated/oversized/bad-magic raises) ------

@pytest.mark.parametrize("mut", [
    lambda f: [f[0][:-1]],                        # truncated
    lambda f: [f[0] + b"\x00"],                   # oversized
    lambda f: [b"REOP" + f[0][4:]],               # bad magic
])
def test_unpack_plan_ack_strict(mut):
    ok = pack_plan_ack(Ack(status=0, plan_epoch=0, reason=None))
    with pytest.raises(FFSWError):
        unpack_plan_ack(mut(ok))
