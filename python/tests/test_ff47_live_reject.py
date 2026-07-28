"""Phase C level-2 — LIVE plan-sync rejection legs (test-plan §4.7 / hld D7).

Spawns a real ``ff-head`` in wire mode against the toy split artifacts and fires mutated
plan_push bytes over a real REQ, asserting: the REP replies-then-aborts (ack status=1 with the
named token) AND ff-head exits nonzero. This is the missing regression the PN-6 ledger row
"REP replies-then-aborts on malformed" names as its witness — the reviewer's manual probes
proved today's behavior; these commit it.

Three legs cover the three D7 families: structural (`[ffsw_bad_magic]`), consistency
(`[ffsw_expert_missing]`), scalar (`[ffsw_scalar_mismatch]`). A fourth leg pins the §3.3
epoch-echo: a rejected ack echoes the PUSHED plan_epoch (not 0).

No workers are needed: every leg is rejected inside ``validate_plan``, before provisioning
(a structurally-VALID plan would instead block at provisioning with no workers up, so there is
no live valid-plan positive control here — that path is the ctest E2E FF47-E1).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import zmq

import ff47_e2e_gen
from ff.builder import compute_swarm_sha256
from ff.seam_wire import (
    DTYPE_FP32, MODE_DECLINE, MODE_INTERCEPT, PlanWire, ReceiverWire, pack_plan_push,
    unpack_plan_ack,
)

REPO = Path(__file__).resolve().parents[2]
HEAD_BIN = REPO / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "ff-head"

pytestmark = pytest.mark.skipif(not HEAD_BIN.exists(),
                                reason="ff-head not built (build-ff-on)")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Generate the toy split artifacts once for the module (ff split over toy fixtures)."""
    out = tmp_path_factory.mktemp("ffrej")
    ff47_e2e_gen.generate(out)
    return out


def _facts(art: Path) -> dict:
    """Parse facts.txt (the injected-plan baseline sheet) into the fields a plan needs."""
    d: dict = {"receivers": [], "owners": []}
    for line in (art / "facts.txt").read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] in ("n_layers", "hidden", "top_k", "n_experts"):
            d[t[0]] = int(t[1])
        elif t[0] == "receiver":
            d["receivers"].append((int(t[1]), t[3], t[4], t[5]))
        elif t[0] == "owner":
            d["owners"].append((int(t[1]), int(t[2]), int(t[3])))
    return d


def _valid_plan(art: Path) -> PlanWire:
    """The genuine canonical plan for the toy split (matches ff-head's loaded facts)."""
    f = _facts(art)
    receivers = [ReceiverWire(rid, m, r, p) for (rid, m, r, p) in f["receivers"]]
    # modes: main-stack blocks; intercept exactly the blocks that own experts.
    intercept = {l for (l, _e, _r) in f["owners"]}
    modes = [(L, MODE_INTERCEPT if L in intercept else MODE_DECLINE) for L in range(f["n_layers"])]
    assignments = sorted(f["owners"], key=lambda t: (t[0], t[1]))
    return PlanWire(
        plan_epoch=0, n_layers=f["n_layers"], n_routed_experts=f["n_experts"],
        router_top_k=f["top_k"], hidden_size=f["hidden"], activation_dtype=DTYPE_FP32,
        swarm_yaml_sha256=compute_swarm_sha256(str(art / "swarm.yaml")),
        mtp_block_idx=(), receivers=receivers, modes=modes, assignments=assignments)


def _push_get_ack(art: Path, session: Path, frames: list):
    """Spawn ff-head (wire mode), push ``frames`` over a real REQ, return (ack, exit_code)."""
    ps = f"ipc://{session}/ps.sock"
    tel = f"ipc://{session}/tel.sock"
    proc = subprocess.Popen(
        [str(HEAD_BIN), "--head", str(art / "head.gguf_ff"),
         "--plan-sync-socket", ps, "--telemetry-socket", tel, "--n-ubatch", "64", "--steps", "4"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ctx = zmq.Context()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.setsockopt(zmq.RCVTIMEO, 30000)   # model load may be underway (wire §1 window)
    req.setsockopt(zmq.SNDTIMEO, 30000)
    req.connect(ps)
    try:
        req.send_multipart(frames)
        ack = unpack_plan_ack(req.recv_multipart())
    finally:
        req.close(linger=0)
        ctx.term()
    try:
        rc = proc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
        raise
    return ack, rc


def test_live_reject_structural(artifacts, tmp_path):
    # a "REOP" magic (cross-wired socket) -> S2 [ffsw_bad_magic]; REP replies then ff-head aborts.
    frames = pack_plan_push(_valid_plan(artifacts))
    frames[0] = b"REOP" + frames[0][4:]
    ack, rc = _push_get_ack(artifacts, tmp_path, frames)
    assert ack.status == 1
    assert "[ffsw_bad_magic]" in ack.reason
    assert rc != 0   # ff-head exits nonzero on a rejected plan


def test_live_reject_consistency(artifacts, tmp_path):
    # drop one intercept-block assignment -> C3a [ffsw_expert_missing].
    plan = _valid_plan(artifacts)
    plan.assignments = plan.assignments[:-1]
    ack, rc = _push_get_ack(artifacts, tmp_path, pack_plan_push(plan))
    assert ack.status == 1
    assert "[ffsw_expert_missing]" in ack.reason
    assert rc != 0


def test_live_reject_scalar(artifacts, tmp_path):
    # a scalar that disagrees with the loaded model -> C7 [ffsw_scalar_mismatch].
    plan = _valid_plan(artifacts)
    plan.hidden_size = plan.hidden_size * 2
    ack, rc = _push_get_ack(artifacts, tmp_path, pack_plan_push(plan))
    assert ack.status == 1
    assert "[ffsw_scalar_mismatch]" in ack.reason
    assert rc != 0


def test_live_reject_ack_echoes_pushed_epoch(artifacts, tmp_path):
    # §3.3: the rejected ack echoes the PUSHED plan_epoch (a nonzero epoch is itself the C9
    # reject, so this leg pins both the token and the echo in one shot).
    plan = _valid_plan(artifacts)
    plan.plan_epoch = 7
    ack, rc = _push_get_ack(artifacts, tmp_path, pack_plan_push(plan))
    assert ack.status == 1
    assert "[ffsw_epoch_nonzero]" in ack.reason
    assert ack.plan_epoch == 7   # echoed, not 0 (the iteration-2 fix)
    assert rc != 0
