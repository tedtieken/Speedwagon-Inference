"""T14 §8.1 — ipc:// REP socket reset behaviour characterization.

Upstream: v0_test_plan_v0_v6 §8.1.1 — close/reopen the Receiver's REP on the same ipc
path, measure how quickly a Dispatcher's fresh REQ reconnects; the documented retry path
(Dispatcher closes the poisoned REQ on first timeout, retries) must succeed within the
window on every target platform (packet: dev box P2 + the-reference-workstation P3).

Extends the todo-6 test-52 template (`test_rep_reset_on_send_timeout`): here we drive N
reset cycles (client sends valid request, closes REQ without recv -> Receiver reply hits
SNDTIMEO -> `_reset_rep` unlink-and-rebinds the REP on the same ipc path), timing the fresh
REQ's successful round-trip after each reset. Characterization + evidence — records the
latency distribution; the pass criterion is that every fresh REQ succeeds within the window.

Linux filesystem ipc path: `_reset_rep` performs explicit unlink-and-rebind (documented in
operational notes here). Evidence: when `T14_REPRESET_OUT` is set, writes the record there
(P2 -> platform/rep-reset-devbox.yaml, P3 -> platform/rep-reset-the-reference-workstation.yaml).
"""

from __future__ import annotations

import json
import os
import platform
import time

import pytest

from _worker_helpers import WorkerHarness, compute_frames
from ff_worker.wire import FLAG_ERROR, unpack_header

import torch


N_TRIALS = 20
WINDOW_S = 5.0


@pytest.fixture()
def h():
    harness = WorkerHarness().start()
    yield harness
    harness.stop()


def _baseline_compute():
    """A minimal valid expert_compute request (token 0 -> expert 0), toy HIDDEN=64."""
    return compute_frames(activation=torch.zeros(1, 64, dtype=torch.float16),
                          token_idx=[0], expert_id=[0], weight=[1.0], dtype_code=1)


def test_8_1_1_rep_reset_reconnect_latency(h):
    latencies = []
    for _ in range(N_TRIALS):
        # poison: send a valid request, close the REQ WITHOUT receiving -> Receiver's reply
        # hits SNDTIMEO -> _reset_rep unlink-and-rebinds the REP on the same ipc path.
        s = h._req(h.endpoints["reop"], rcvtimeo=200)
        s.send_multipart(_baseline_compute())
        s.close(linger=0)
        # fresh REQ (the Dispatcher's retry path): time the successful round-trip.
        t0 = time.monotonic()
        deadline = t0 + WINDOW_S
        ok = False
        while time.monotonic() < deadline:
            try:
                resp = h.request_reop(_baseline_compute(), rcvtimeo=500)
                assert not (unpack_header(resp[0]).flags & FLAG_ERROR)
                ok = True
                break
            except Exception:
                time.sleep(0.05)
        dt = time.monotonic() - t0
        assert ok, f"fresh REQ failed to reconnect within {WINDOW_S}s after REP reset"
        latencies.append(dt)

    record = {
        "test": "8.1.1", "platform": {"machine": platform.machine(), "node": platform.node()},
        "transport": "ipc:// (linux filesystem path)",
        "n_trials": N_TRIALS, "retry_window_s": WINDOW_S,
        "reconnect_latency_s": {
            "min": min(latencies), "max": max(latencies),
            "mean": sum(latencies) / len(latencies)},
        "reset_mechanism": "Receiver _reset_rep: explicit unlink-and-rebind on the same ipc path "
                           "(Linux filesystem sockets require unlink before re-bind); the "
                           "Dispatcher retry path (close poisoned REQ, reconnect) succeeds every trial.",
        "verdict": "PASS",
    }
    out = os.environ.get("T14_REPRESET_OUT")
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as fh:
            json.dump(record, fh, indent=2)
    # every trial reconnected within the window
    assert all(dt < WINDOW_S for dt in latencies)
