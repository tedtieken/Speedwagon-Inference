"""Phase D — telemetry subscriber: drop-and-count, seq gaps, slow-joiner (pytest)."""

from __future__ import annotations

import os
import tempfile
import time
import uuid

import zmq

from ff.control_plane import MasterPlanner, SessionReport, compute_seq_gaps
from ff.seam_wire import (
    TelemetryEvent, pack_telemetry_event, pack_telemetry_hello,
)


def _short_ep() -> str:
    d = os.path.join(tempfile.gettempdir(), f"fftel-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    return f"ipc://{d}.sock"


def _event(seq, ok=True):
    return pack_telemetry_event(TelemetryEvent(
        seq=seq, timestamp_ns=1, intercept_start_ns=1, intercept_end_ns=2,
        dispatcher_request_id=seq, layer_idx=1, n_tokens=1, n_assignments=1,
        retry_count=0, success=1 if ok else 0, expert_ids=(0,),
        failure_reason=None if ok else "fail"))


# --- compute_seq_gaps unit ---------------------------------------------------

def test_seq_gaps_computed():
    assert compute_seq_gaps([0, 1, 2, 3]) == []
    assert compute_seq_gaps([0, 1, 2, 5, 6]) == [(2, 5)]
    assert compute_seq_gaps([1, 5, 6, 20]) == [(1, 5), (6, 20)]


# --- drop-and-count + slow-joiner over a live inproc PUB/SUB -----------------

def test_subscriber_drop_and_count():
    ep = _short_ep()
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(ep)

    mp = MasterPlanner(plan=None, plan_sync_ep="ipc:///dev/null", telemetry_ep=ep, ctx=ctx)
    mp.connect_sub()
    time.sleep(0.2)   # slow-joiner settle

    # hello (seq 0), then events with a deliberate gap (3 missing) + interleaved malformed.
    pub.send_multipart(pack_telemetry_hello(0, 123))
    pub.send_multipart(_event(1))
    pub.send_multipart([b"FFSW\x01\x00\x63\x00garbage"])   # unknown verb 0x63 -> Drop
    pub.send_multipart(_event(2))
    pub.send_multipart(_event(4))                          # seq gap 2 -> 4
    pub.send_multipart([b"not even ffsw"])                 # bad magic -> Drop
    time.sleep(0.2)

    report: SessionReport = mp.pump_telemetry(stop_when=lambda: True, drain_ms=800)
    assert report.hello_seen
    assert [e.seq for e in report.events] == [1, 2, 4]
    assert report.dropped_count == 2
    assert report.seq_gaps == [(2, 4)]

    pub.close(linger=0)
    mp.close()
    ctx.term()


def test_slow_joiner_hello_before_events():
    ep = _short_ep()
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(ep)
    mp = MasterPlanner(plan=None, plan_sync_ep="ipc:///dev/null", telemetry_ep=ep, ctx=ctx)
    mp.connect_sub()
    time.sleep(0.2)
    pub.send_multipart(pack_telemetry_hello(0, 1))
    pub.send_multipart(_event(1))
    time.sleep(0.2)
    report = mp.pump_telemetry(stop_when=lambda: True, drain_ms=500)
    assert report.hello_seen and [e.seq for e in report.events] == [1]
    pub.close(linger=0)
    mp.close()
    ctx.term()
