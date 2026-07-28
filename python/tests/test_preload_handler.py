"""Group 4.4 preload handler (test-plan §3.5 tests 47-48).

Preload is PUSH/PULL, v0 no-op: validate → log → discard, NO reply (reo-p §6).
The tests confirm the Receiver stays alive and serving after each case.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pytest
import torch

from _worker_helpers import (
    HIDDEN,
    WorkerHarness,
    compute_frames,
    make_header,
    preload_frames,
)
from ff_worker.wire import FLAG_ERROR, VERB_PRELOAD, pack_header, unpack_header

DTYPE_FP16 = 1


@pytest.fixture()
def h():
    harness = WorkerHarness().start()
    yield harness
    harness.stop()


def _valid_compute(h):
    resp = h.request_reop(compute_frames(
        activation=torch.zeros(1, HIDDEN, dtype=torch.float16),
        token_idx=[0], expert_id=[0], weight=[1.0], dtype_code=DTYPE_FP16))
    return not (unpack_header(resp[0]).flags & FLAG_ERROR)


def test_preload_valid_is_discarded_quietly(h, caplog):
    with caplog.at_level(logging.INFO, logger="ff_worker.receiver"):
        h.push_preload(preload_frames([0, 1, 2, 3]))
        time.sleep(0.4)  # let the poller service the PULL socket
        # No reply channel exists; the Receiver still serves compute.
        assert _valid_compute(h)
    assert any("preload" in r.getMessage().lower() for r in caplog.records), \
        "expected an INFO/DEBUG log record for the discarded preload"


def _malformed_cases():
    # (frames, rule-fragment) — each must be discarded with a warning, no reply.
    cases = []
    # nonzero n_tokens
    hdr = make_header(verb=VERB_PRELOAD, n_tokens=5, n_assignments=1)
    cases.append(("nonzero-field", [pack_header(hdr), np.zeros(1, np.uint32).tobytes()]))
    # frame-1 size mismatch (n_assignments=2 but 1 u32)
    hdr = make_header(verb=VERB_PRELOAD, n_assignments=2)
    cases.append(("frame1-size", [pack_header(hdr), np.zeros(1, np.uint32).tobytes()]))
    # frame count != 2
    hdr = make_header(verb=VERB_PRELOAD, n_assignments=1)
    cases.append(("bad-frame-count", [pack_header(hdr)]))
    # n_assignments > max_preload_experts
    hdr = make_header(verb=VERB_PRELOAD, n_assignments=5000)
    cases.append(("too-many", [pack_header(hdr), np.zeros(5000, np.uint32).tobytes()]))
    return cases


@pytest.mark.parametrize("label,frames", _malformed_cases())
def test_preload_invalid_logged_and_discarded(label, frames, caplog):
    harness = WorkerHarness().start()
    try:
        with caplog.at_level(logging.WARNING, logger="ff_worker.receiver"):
            harness.push_preload(frames)
            time.sleep(0.4)
            # No reply, no crash — a valid compute still round-trips.
            assert _valid_compute(harness)
        assert any("preload" in r.getMessage().lower() for r in caplog.records), \
            f"expected a warning log naming the discarded preload ({label})"
    finally:
        harness.stop()
