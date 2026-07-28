"""PN-6 guard-liveness for fanout_join.py (D-H4 fan-out evidence derivation, test 2.3).

The join is the tool the gate-2.3 fan-out claim trusts; prove it live both ways:

  * engage: a two-receiver event set -> both-receivers criterion satisfied, exit 0, and the
    per-receiver distinct-expert counts equal the hand-computed join against the REAL
    committed gate23 swarm placement (experts 0..127 -> dev-worker, 128..255 -> the-reference-workstation-worker).
  * defeat: a doctored single-receiver event set with --require-both -> exit 1; the same set
    with --no-require-both (the gate-2.2 RTT capture mode) -> exit 0.
  * seq accounting: an injected gap is reported (telemetry is lossy-by-design; seq is the
    completeness witness).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE23_SWARM = (REPO_ROOT / "tests" / "evidence" / "t12-pass1" /
                "swarms-unexercised" / "gate23.yaml")

_spec = importlib.util.spec_from_file_location(
    "fanout_join", REPO_ROOT / "tests" / "integration" / "fanout_join.py")
fj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fj)


def _ev(seq, layer, experts):
    return {"seq": seq, "timestamp_ns": 0, "intercept_start_ns": 1000,
            "intercept_end_ns": 251000, "dispatcher_request_id": seq, "layer_idx": layer,
            "n_tokens": 1, "n_assignments": len(experts), "retry_count": 0, "success": 1,
            "expert_ids": list(experts), "failure_reason": None}


def _write_events(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def test_owner_map_from_real_gate23_swarm():
    owners, lane_to_node = fj.load_expert_owner_map(str(GATE23_SWARM))
    assert lane_to_node == {"lane-dev": "dev-worker", "lane-the-reference-workstation": "the-reference-workstation-worker"}
    assert set(owners) == {10, 25}
    assert owners[10][0] == "dev-worker" and owners[10][127] == "dev-worker"
    assert owners[10][128] == "the-reference-workstation-worker" and owners[25][255] == "the-reference-workstation-worker"


def test_join_engage_both_receivers(tmp_path):
    events = [
        _ev(1, 10, [3, 60, 127, 128, 200]),        # 3 dev + 2 the-reference-workstation
        _ev(2, 25, [140, 141, 255]),               # 0 dev + 3 the-reference-workstation
        _ev(3, 10, [0, 1]),                        # 2 dev + 0 the-reference-workstation
    ]
    evp = tmp_path / "events.jsonl"
    _write_events(evp, events)
    out = tmp_path / "fanout.yaml"
    rc = fj.main(["--events", str(evp), "--swarm", str(GATE23_SWARM),
                  "--out", str(out), "--gate", "2.3", "--prompt", "px"])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["n_intercepts_fanning_to_both_receivers"] == 1
    assert doc["per_receiver_intercepts_served"] == {"dev-worker": 2, "the-reference-workstation-worker": 2}
    assert doc["both_receivers_criterion"]["satisfied"] is True
    assert doc["intercepts"][0]["per_receiver_distinct_experts"] == {
        "dev-worker": 3, "the-reference-workstation-worker": 2}
    assert doc["seq_gaps"] == []
    assert doc["intercept_duration_us"]["p50"] == 250.0


def test_join_defeat_single_receiver_requires_both(tmp_path):
    events = [_ev(1, 10, [200, 201]), _ev(2, 25, [255])]   # the-reference-workstation only
    evp = tmp_path / "events.jsonl"
    _write_events(evp, events)
    out = tmp_path / "fanout.yaml"
    rc = fj.main(["--events", str(evp), "--swarm", str(GATE23_SWARM),
                  "--out", str(out), "--gate", "2.3"])
    assert rc == 1   # D-H4 criterion engages
    rc = fj.main(["--events", str(evp), "--swarm", str(GATE23_SWARM),
                  "--out", str(out), "--gate", "2.2", "--no-require-both"])
    assert rc == 0   # RTT-capture mode (gate 2.2 single-receiver topology)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["both_receivers_criterion"]["required"] is False


def test_seq_gap_reported(tmp_path):
    events = [_ev(1, 10, [0]), _ev(4, 25, [200])]   # gap 1 -> 4
    evp = tmp_path / "events.jsonl"
    _write_events(evp, events)
    out = tmp_path / "fanout.yaml"
    fj.main(["--events", str(evp), "--swarm", str(GATE23_SWARM),
             "--out", str(out), "--gate", "2.3", "--no-require-both"])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["seq_gaps"] == [[1, 4]]
