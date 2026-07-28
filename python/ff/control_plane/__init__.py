"""ff.control_plane — Master Planner + plan-sync REQ + telemetry SUB (T10 half of todo-11).

The Control Plane's REQ client: SUB connect (empty subscription) BEFORE plan_push (slow-
joiner handling, wire §4); one plan_push (10 s ack timeout, fatal); a telemetry event loop
that prints events and drop-and-counts malformed/loss (never fatal — §2 strictness split);
a seq-gap report at session end. Planning Backend = explicit no-op (v0spec §9).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import zmq

from ff.seam_wire import (
    Drop, Hello, PlanWire, ReceiverWire, TelemetryEvent,
    pack_plan_push, unpack_plan_ack, unpack_telemetry,
)


class PlanningBackend:
    """v0spec §9: the Planning Backend is an explicit no-op in v0 (static placement)."""

    def update(self) -> None:
        return None


class MasterPlannerError(Exception):
    """A fatal session error: plan rejected, ack timeout, or transport failure."""


@dataclass
class SessionReport:
    accepted: bool
    reject_reason: Optional[str]
    events: list = field(default_factory=list)   # list[TelemetryEvent]
    dropped_count: int = 0
    seq_gaps: list = field(default_factory=list)  # list[(prev_seq, next_seq)]
    hello_seen: bool = False


def compute_seq_gaps(seqs) -> list:
    """Gaps in a monotonic-but-lossy seq stream: list of (prev, next) where next > prev+1.
    Ignores seq 0 (the hello). Non-increasing seqs are skipped (out-of-order not expected)."""
    gaps = []
    prev = None
    for s in seqs:
        if s == 0:
            continue
        if prev is not None and s > prev + 1:
            gaps.append((prev, s))
        if prev is None or s > prev:
            prev = s
    return gaps


def _plan_wire(bp) -> PlanWire:
    return PlanWire(
        plan_epoch=0, n_layers=bp.n_layers, n_routed_experts=bp.n_routed_experts,
        router_top_k=bp.router_top_k, hidden_size=bp.hidden_size,
        activation_dtype=bp.activation_dtype, swarm_yaml_sha256=bp.swarm_yaml_sha256,
        mtp_block_idx=tuple(bp.mtp_block_idx),
        receivers=[ReceiverWire(r.receiver_id, r.management, r.reop, r.preload) for r in bp.receivers],
        modes=list(bp.modes), assignments=list(bp.assignments))


class MasterPlanner:
    """Holds the REQ (plan-sync) and SUB (telemetry) sides of the Control Plane."""

    def __init__(self, plan, plan_sync_ep: str, telemetry_ep: str, *,
                 ack_timeout_ms: int = 10000, ctx: Optional[zmq.Context] = None):
        self.plan = plan
        self.plan_sync_ep = plan_sync_ep
        self.telemetry_ep = telemetry_ep
        self.ack_timeout_ms = ack_timeout_ms
        self.backend = PlanningBackend()
        self._own_ctx = ctx is None
        self._ctx = ctx or zmq.Context.instance()
        self._sub: Optional[zmq.Socket] = None

    def connect_sub(self) -> None:
        """SUB connect + empty subscription BEFORE plan_push (slow-joiner, wire §4)."""
        s = self._ctx.socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"")
        s.setsockopt(zmq.RCVHWM, 1000)
        s.connect(self.telemetry_ep)
        self._sub = s

    def push_plan(self):
        """Send one plan_push, await the ack (fatal on timeout). Returns Ack; raises
        MasterPlannerError on rejection or timeout."""
        req = self._ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.setsockopt(zmq.RCVTIMEO, self.ack_timeout_ms)
        req.setsockopt(zmq.SNDTIMEO, self.ack_timeout_ms)
        req.connect(self.plan_sync_ep)
        try:
            req.send_multipart(pack_plan_push(_plan_wire(self.plan)))
            try:
                frames = req.recv_multipart()
            except zmq.Again as e:
                # todo-2-25 D-079 (ack-timeout knob): make the fatal timeout LOUD + load-aware. The ack
                # cannot be sent until the head finishes cold-loading its weights + provisioning
                # the Dispatcher (ADR-005 ack-after-PROVISIONED); a large real head can take
                # minutes, so the default 10 s window false-fires mid-load (2-20a/2-20b run
                # histories: a 24 GB cold re-read blew it). Name the cause AND the knob so an
                # operator raises the window instead of re-triaging from scratch.
                raise MasterPlannerError(
                    f"plan_ack timeout after {self.ack_timeout_ms} ms (fatal) — the head may "
                    f"still be cold-loading its weights and provisioning the Dispatcher (a large "
                    f"head can take minutes); if so, raise the D-079 (ack-timeout knob) "
                    f"--ack-timeout-ms.") from e
            ack = unpack_plan_ack(frames)
        finally:
            req.close(linger=0)
        if ack.status != 0:
            raise MasterPlannerError(f"plan REJECTED: {ack.reason}")
        return ack

    def _decode_into(self, frames, report, seqs, on_event):
        decoded = unpack_telemetry(frames)
        if isinstance(decoded, Drop):
            report.dropped_count += 1
        elif isinstance(decoded, Hello):
            report.hello_seen = True
            seqs.append(0)
        elif isinstance(decoded, TelemetryEvent):
            report.events.append(decoded)
            seqs.append(decoded.seq)
            on_event(decoded)

    def pump_telemetry(self, *, on_event: Callable = print,
                       stop_when: Optional[Callable[[], bool]] = None,
                       drain_ms: int = 500) -> SessionReport:
        """Read telemetry until ``stop_when`` is true, then drain briefly. Lenient decode:
        malformed events are dropped and counted, never fatal (§2 split)."""
        report = SessionReport(accepted=True, reject_reason=None)
        seqs: list = []
        assert self._sub is not None, "connect_sub() must run before pump_telemetry()"
        poller = zmq.Poller()
        poller.register(self._sub, zmq.POLLIN)

        # main loop: read while the session runs.
        while stop_when is None or not stop_when():
            socks = dict(poller.poll(100))
            if self._sub in socks:
                self._decode_into(self._sub.recv_multipart(), report, seqs, on_event)
            if stop_when is None:
                break
        # final drain (events in flight after the child exits).
        deadline = time.monotonic() + drain_ms / 1000.0
        while time.monotonic() < deadline:
            socks = dict(poller.poll(50))
            if self._sub in socks:
                self._decode_into(self._sub.recv_multipart(), report, seqs, on_event)

        report.seq_gaps = compute_seq_gaps(seqs)
        return report

    def run_session(self, *, on_event: Callable = print,
                    stop_when: Optional[Callable[[], bool]] = None,
                    settle_ms: int = 100,
                    on_plan_ack: Optional[Callable] = None) -> SessionReport:
        """SUB connect FIRST -> plan_push (fatal ack timeout) -> telemetry event loop ->
        SessionReport. Raises MasterPlannerError on rejection/timeout.

        ``on_plan_ack`` (T13 rider 1): fired with the accepted ``Ack`` immediately after
        plan_push returns status 0, so callers can emit the control-phase transcript
        (plan ACCEPTED/PROVISIONED) at the moment provisioning is confirmed."""
        self.connect_sub()
        time.sleep(settle_ms / 1000.0)   # a small slow-joiner window (the ack adds more)
        try:
            ack = self.push_plan()
        except MasterPlannerError:
            self.close()
            raise
        if on_plan_ack is not None:
            on_plan_ack(ack)
        try:
            return self.pump_telemetry(on_event=on_event, stop_when=stop_when)
        finally:
            self.close()

    def close(self) -> None:
        if self._sub is not None:
            self._sub.close(linger=0)
            self._sub = None
        if self._own_ctx:
            self._ctx.term()
            self._own_ctx = False


__all__ = [
    "PlanningBackend", "MasterPlanner", "MasterPlannerError", "SessionReport", "compute_seq_gaps",
]
