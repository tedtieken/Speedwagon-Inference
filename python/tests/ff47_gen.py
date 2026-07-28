"""ff47_gen — FFSW cross-implementation vector generator (todo-11 / T10, Phase B).

Emits a shared, committed text file of hex-encoded FFSW frames (all four verbs at
representative + boundary + seeded-random values) that BOTH suites read:

  * the C++ test (test-ff-ffsw-wire) parses each vector, RE-PACKS it, and byte-compares
    against the committed bytes — proving the C++ codec parses AND reproduces the Python
    codec's wire (cross-implementation byte agreement, both directions of the codec).
  * the pytest (test_ff47_codec.py) reads the same file and round-trips it — self-
    consistency + a tripwire that the committed file matches the live Python codec.

Also exposes ``canonical_plan()`` — a small valid plan reused by the C++ rejection matrix
(test-ff-plan-sync) as the positive control every negative mutates exactly one field from.

File format (one record per line): ``<name> <verb> <hexframe0> [<hexframe1> ...]``.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ff.seam_wire import (  # noqa: E402
    Ack, PlanWire, ReceiverWire, TelemetryEvent,
    DTYPE_FP32, MODE_DECLINE, MODE_INTERCEPT,
    pack_plan_ack, pack_plan_push, pack_telemetry_event, pack_telemetry_hello,
)

VECTORS_PATH = Path(__file__).resolve().parents[1].parent / "cpp" / "ff" / "tests" / "vectors" / "ffsw_vectors.txt"


def canonical_plan() -> PlanWire:
    """A small VALID plan (n_layers=3: block 0 decline, 1+2 intercept; 4 experts split
    across 2 receivers). Passes validate_plan against canonical_facts()."""
    receivers = [
        ReceiverWire(0, "ipc:///tmp/ff/0m.sock", "ipc:///tmp/ff/0r.sock", "ipc:///tmp/ff/0p.sock"),
        ReceiverWire(1, "ipc:///tmp/ff/1m.sock", "ipc:///tmp/ff/1r.sock", "ipc:///tmp/ff/1p.sock"),
    ]
    modes = [(0, MODE_DECLINE), (1, MODE_INTERCEPT), (2, MODE_INTERCEPT)]
    assignments = []
    for layer in (1, 2):
        for e in range(4):
            assignments.append((layer, e, 0 if e < 2 else 1))
    return PlanWire(
        plan_epoch=0, n_layers=3, n_routed_experts=4, router_top_k=2, hidden_size=64,
        activation_dtype=DTYPE_FP32, swarm_yaml_sha256=bytes(range(32)),
        mtp_block_idx=(), receivers=receivers, modes=modes, assignments=assignments)


def _no_intercept_plan() -> PlanWire:
    """Positive edge: no intercept layers -> zero receivers is legal (hld D7 note)."""
    return PlanWire(n_layers=2, n_routed_experts=4, router_top_k=2, hidden_size=64,
                    activation_dtype=DTYPE_FP32, swarm_yaml_sha256=bytes(range(32)),
                    receivers=[], modes=[(0, MODE_DECLINE), (1, MODE_DECLINE)], assignments=[])


def _mtp_plan() -> PlanWire:
    """Positive: 2 MTP block indices past the main stack, all main-stack decline."""
    return PlanWire(n_layers=3, n_routed_experts=4, router_top_k=2, hidden_size=64,
                    activation_dtype=DTYPE_FP32, swarm_yaml_sha256=bytes(range(32)),
                    mtp_block_idx=(3, 5),
                    modes=[(0, MODE_DECLINE), (1, MODE_DECLINE), (2, MODE_DECLINE),
                           (3, MODE_DECLINE), (5, MODE_DECLINE)],
                    receivers=[], assignments=[])


def _random_plan(rng: random.Random) -> PlanWire:
    n_layers = rng.randint(2, 6)
    n_experts = rng.choice([2, 4, 8])
    n_recv = rng.randint(1, 3)
    receivers = [ReceiverWire(i, f"ipc:///t/{i}m", f"ipc:///t/{i}r", f"ipc:///t/{i}p")
                 for i in range(n_recv)]
    modes = []
    assignments = []
    for L in range(n_layers):
        if L == 0 or rng.random() < 0.4:
            modes.append((L, MODE_DECLINE))
        else:
            modes.append((L, MODE_INTERCEPT))
            for e in range(n_experts):
                assignments.append((L, e, rng.randrange(n_recv)))
    assignments.sort(key=lambda t: (t[0], t[1]))
    if not any(m == MODE_INTERCEPT for _, m in modes):
        receivers = []  # keep it legal (no intercept -> zero receivers ok)
    return PlanWire(n_layers=n_layers, n_routed_experts=n_experts, router_top_k=rng.randint(1, n_experts),
                    hidden_size=rng.choice([32, 64, 128]), activation_dtype=DTYPE_FP32,
                    swarm_yaml_sha256=bytes(rng.randrange(256) for _ in range(32)),
                    receivers=receivers, modes=modes, assignments=assignments)


def _records():
    """Yield (name, frames) for every committed vector."""
    yield "canonical", pack_plan_push(canonical_plan())
    yield "no_intercept", pack_plan_push(_no_intercept_plan())
    yield "mtp2", pack_plan_push(_mtp_plan())
    # boundary strings: 4096-byte endpoint
    big = PlanWire(n_layers=1, n_routed_experts=2, router_top_k=1, hidden_size=32,
                   activation_dtype=DTYPE_FP32, swarm_yaml_sha256=bytes(range(32)),
                   receivers=[ReceiverWire(0, "i" + "p" * 4095, "ipc:///r", "ipc:///p")],
                   modes=[(0, MODE_DECLINE)], assignments=[])
    yield "bigstr", pack_plan_push(big)
    rng = random.Random(4711)
    for i in range(40):
        yield f"rand{i}", pack_plan_push(_random_plan(rng))

    # acks
    # NB: the ack_rej / tel_fail reason strings below are the REAL wire output of the C++
    # reason producers (ffsw::reject_reason / Dispatcher panic / Scheduler miss), NOT free
    # fixture text. The producer-level pin test-ff-reason-prefix (P1) asserts
    #   reject_reason({token="[ffsw_bad_magic]", reason="nope"}) == "ff: [ffsw_bad_magic] nope"
    # verbatim, so this literal can never again diverge from the code that emits it (D-337 (metadata namespace dual-read window)).
    yield "ack_ok", pack_plan_ack(Ack(status=0, plan_epoch=0, reason=None))
    yield "ack_rej", pack_plan_ack(Ack(status=1, plan_epoch=0, reason="ff: [ffsw_bad_magic] nope"))
    yield "ack_bigreason", pack_plan_ack(Ack(status=1, plan_epoch=0, reason="x" * 65535))

    # telemetry
    yield "hello", pack_telemetry_hello(0, 123456789)
    yield "tel_ok", pack_telemetry_event(TelemetryEvent(
        seq=1, timestamp_ns=42, intercept_start_ns=1, intercept_end_ns=2,
        dispatcher_request_id=7, layer_idx=1, n_tokens=1, n_assignments=4,
        retry_count=0, success=1, expert_ids=(0, 1, 2, 3), failure_reason=None))
    yield "tel_fail", pack_telemetry_event(TelemetryEvent(
        seq=2, timestamp_ns=42, intercept_start_ns=1, intercept_end_ns=2,
        dispatcher_request_id=8, layer_idx=2, n_tokens=1, n_assignments=0,
        retry_count=1, success=0, expert_ids=(), failure_reason="ff: [disp_panic_timeout]"))
    yield "tel_maxtail", pack_telemetry_event(TelemetryEvent(
        seq=3, timestamp_ns=42, intercept_start_ns=1, intercept_end_ns=2,
        dispatcher_request_id=9, layer_idx=1, n_tokens=8, n_assignments=4096,
        retry_count=0, success=1, expert_ids=tuple(range(4096)), failure_reason=None))


def verb_of(name: str) -> int:
    if name.startswith("ack"):
        return 2
    if name == "hello":
        return 4
    if name.startswith("tel"):
        return 3
    return 1


def write_vectors(path: Path = VECTORS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, frames in _records():
        # an empty frame (zero-receiver / zero-assignment) is written as "-" so it does
        # not vanish under whitespace-delimited parsing on the C++ side.
        hexframes = " ".join(f.hex() if f else "-" for f in frames)
        lines.append(f"{name} {verb_of(name)} {hexframes}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(VECTORS_PATH))
    a = ap.parse_args(argv)
    p = write_vectors(Path(a.out))
    print(f"[ff47_gen] wrote {sum(1 for _ in _records())} vectors to {p}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
