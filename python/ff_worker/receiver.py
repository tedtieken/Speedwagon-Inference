"""The REOP Receiver — three ZeroMQ sockets, single-thread poller loop.

Thread/socket model is D-025 (single-threaded poller Receiver); the out buffer
and recombination are D-026 (preallocated out buffer).

One process, one thread, one zmq context (arch §1). The concurrency contract is
one intercept in flight held at the Seam (reo-p "Concurrency model"), so a poller
serializing the three sockets is correct and hazard-free: no locks, no queue, no
GIL games. The Lane Runner runs inline.

Socket options are set BEFORE bind (reo-p §7). No exception ever escapes a
handler (reo-p §5): every failure becomes an error frame (bit 0 + UTF-8 ≤ 1024),
except bad magic, which resets the REP socket with no reply.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

import torch
import zmq

from .describe import build_describe_body
from .phase_trace import TRACE
from .validation import (
    ReceiverContext,
    ReopReject,
    error_payload,
    validate_compute_request,
    validate_describe_request,
    validate_preload,
)
from .wire import (
    TORCH_DTYPE,
    VERB_DESCRIBE,
    VERB_EXPERT_COMPUTE,
    best_effort_response_header,
    response_header,
)

log = logging.getLogger("ff_worker.receiver")

FF_WORKER_VERSION = "0.1.0"
_SNDTIMEO_MS = 100
_HWM_REP = 1000
_HWM_PULL = 100
_POLL_TIMEOUT_MS = 250


@dataclass
class ReceiverConfig:
    # endpoints (bind addresses)
    management_endpoint: str
    reop_endpoint: str
    preload_endpoint: str
    # identity
    worker_box_name: str
    model_identity: str
    # model metadata (describe + validation)
    hidden_size: int
    ffn_intermediate_size: int
    activation_fn: str
    activation_dtype_name: str          # "bf16"/"fp16"/"fp32"
    activation_dtype_code: int          # 0/1/2
    weight_dtype_or_quant: str
    n_routed_experts_per_layer: int
    n_shared_experts_per_layer: int
    router_top_k: int
    n_layers: int
    moe_layers: tuple
    # operational limits
    max_tokens_per_request: int
    max_assignments_per_request: int
    max_preload_experts: int
    reop_timeout_ms: int
    # lanes (declaration order)
    lanes: list = field(default_factory=list)
    # describe v0v6 (schema 2): the model-wide per-layer FFN layout map (moe_layers ->
    # {gated_separate|gated_fused|ungated}). None for a v1 swarm that omits it (describe
    # then falls back to schema_version 1). From swarm model.metadata.ffn_layout_by_layer.
    ffn_layout_by_layer: dict = None


def _ipc_path(endpoint: str):
    if endpoint.startswith("ipc://"):
        return endpoint[len("ipc://"):]
    return None


class Receiver:
    def __init__(self, cfg: ReceiverConfig):
        self.cfg = cfg
        self.ctx: ReceiverContext | None = None
        self._zmq: zmq.Context | None = None
        self._management = None
        self._reop = None
        self._preload = None
        self._out: torch.Tensor | None = None
        self._partial: torch.Tensor | None = None
        self._stop = False
        self._start_time = time.time()

    # ---- lifecycle ----------------------------------------------------------

    def load(self) -> None:
        """Load every lane's backend and build the validation context + buffers.

        Load-before-serve (arch §1): a BackendLoadError here propagates as a
        fatal startup error (the caller refuses to come online)."""
        for lane in self.cfg.lanes:
            if not lane.ready():
                lane.load()
        loaded: dict[int, set] = {}
        for lane in self.cfg.lanes:
            for (layer, expert) in lane.backend.describe().loaded_experts:
                loaded.setdefault(int(layer), set()).add(int(expert))
        self.ctx = ReceiverContext(
            activation_dtype=self.cfg.activation_dtype_code,
            hidden_size=self.cfg.hidden_size,
            max_tokens_per_request=self.cfg.max_tokens_per_request,
            max_assignments_per_request=self.cfg.max_assignments_per_request,
            max_preload_experts=self.cfg.max_preload_experts,
            router_top_k=self.cfg.router_top_k,
            n_routed_experts_per_layer=self.cfg.n_routed_experts_per_layer,
            loaded_experts={l: frozenset(s) for l, s in loaded.items()},
        )
        dtype = TORCH_DTYPE[self.cfg.activation_dtype_code]
        self._out = torch.zeros((self.cfg.max_tokens_per_request, self.cfg.hidden_size), dtype=dtype)
        if len(self.cfg.lanes) > 1:
            self._partial = torch.zeros_like(self._out)

    def bind(self) -> None:
        self._zmq = zmq.Context()
        self._management = self._make_rep(self.cfg.management_endpoint)
        self._reop = self._make_rep(self.cfg.reop_endpoint)
        self._preload = self._make_pull(self.cfg.preload_endpoint)

    def _make_rep(self, endpoint: str):
        s = self._zmq.socket(zmq.REP)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVHWM, _HWM_REP)
        s.setsockopt(zmq.SNDHWM, _HWM_REP)
        s.setsockopt(zmq.RCVTIMEO, -1)
        s.setsockopt(zmq.SNDTIMEO, _SNDTIMEO_MS)
        self._unlink_stale(endpoint)
        s.bind(endpoint)
        return s

    def _make_pull(self, endpoint: str):
        s = self._zmq.socket(zmq.PULL)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVHWM, _HWM_PULL)
        self._unlink_stale(endpoint)
        s.bind(endpoint)
        return s

    @staticmethod
    def _unlink_stale(endpoint: str) -> None:
        path = _ipc_path(endpoint)
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass

    def request_stop(self) -> None:
        self._stop = True

    def serve_forever(self) -> None:
        while not self._stop:
            # Rebuild the poller each iteration: a REP reset swaps the socket
            # object, and a stale registration would silently drop its traffic.
            poller = zmq.Poller()
            poller.register(self._management, zmq.POLLIN)
            poller.register(self._reop, zmq.POLLIN)
            poller.register(self._preload, zmq.POLLIN)
            try:
                socks = dict(poller.poll(timeout=_POLL_TIMEOUT_MS))
            except zmq.ZMQError:
                if self._stop:
                    break
                raise
            if self._management is not None and socks.get(self._management) == zmq.POLLIN:
                self._on_management()
            if self._reop is not None and socks.get(self._reop) == zmq.POLLIN:
                self._on_reop()
            if self._preload is not None and socks.get(self._preload) == zmq.POLLIN:
                self._on_preload()

    def close(self) -> None:
        for lane in self.cfg.lanes:
            try:
                lane.shutdown()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                log.exception("lane %s shutdown failed", getattr(lane, "name", "?"))
        for s in (self._management, self._reop, self._preload):
            if s is not None:
                s.close(linger=0)
        for endpoint in (self.cfg.management_endpoint, self.cfg.reop_endpoint,
                         self.cfg.preload_endpoint):
            self._unlink_stale(endpoint)
        if self._zmq is not None:
            self._zmq.destroy(linger=0)

    # ---- management (describe) ----------------------------------------------

    def _on_management(self) -> None:
        frames = self._management.recv_multipart(copy=False)
        try:
            hdr = validate_describe_request(frames)
        except ReopReject as e:
            if e.reset:
                log.warning("describe: %s — resetting management REP", e)
                self._management = self._reset_rep(self._management, self.cfg.management_endpoint)
                return
            self._reply(self._management, self.cfg.management_endpoint, [
                best_effort_response_header(frames[0], VERB_DESCRIBE, error=True),
                error_payload(e.reason, e.message)])
            return
        try:
            body = build_describe_body(self.cfg, self.cfg.lanes, diagnostic=self._diagnostic())
            self._reply(self._management, self.cfg.management_endpoint,
                        [response_header(hdr, error=False), body])
        except Exception as e:  # noqa: BLE001 - never escape (reo-p §5)
            log.exception("describe body build failed")
            self._reply(self._management, self.cfg.management_endpoint,
                        [response_header(hdr, error=True),
                         error_payload("describe-error", repr(e))])

    def _diagnostic(self) -> dict:
        return {
            "ff_worker_version": FF_WORKER_VERSION,
            "process_uptime_seconds": int(time.time() - self._start_time),
            "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
            "pytorch_version": str(torch.__version__),
        }

    # ---- reop (expert_compute) ----------------------------------------------

    def _on_reop(self) -> None:
        recv_start = TRACE.now_ns() if TRACE.active else 0
        frames = self._reop.recv_multipart(copy=False)
        recv_end = TRACE.now_ns() if TRACE.active else 0
        validate_start = recv_end
        try:
            req = validate_compute_request(frames, self.ctx)
        except ReopReject as e:
            if e.reset:
                log.warning("expert_compute: %s — resetting reop REP", e)
                self._reop = self._reset_rep(self._reop, self.cfg.reop_endpoint)
                return
            self._reply(self._reop, self.cfg.reop_endpoint, [
                best_effort_response_header(frames[0], VERB_EXPERT_COMPUTE, error=True),
                error_payload(e.reason, e.message)])
            return
        except Exception as e:  # noqa: BLE001 - never escape
            log.exception("expert_compute validation crashed")
            self._reply(self._reop, self.cfg.reop_endpoint, [
                best_effort_response_header(frames[0], VERB_EXPERT_COMPUTE, error=True),
                error_payload("internal-error", repr(e))])
            return
        validate_end = TRACE.now_ns() if TRACE.active else 0
        rid = int(req.header.request_id)
        layer = int(req.header.layer_idx)
        traced = TRACE.enabled(rid)
        parent = f"request-{rid}"
        if traced:
            TRACE.emit("worker_recv", recv_start, recv_end, request_id=rid, layer_idx=layer,
                       span_suffix="recv", parent_span_id=parent, backend="zmq",
                       n_tokens=int(req.header.n_tokens),
                       n_assignments=int(req.header.n_assignments))
            TRACE.emit("worker_decode", validate_start, validate_end, request_id=rid,
                       layer_idx=layer, span_suffix="decode", parent_span_id=parent,
                       backend="python", n_tokens=int(req.header.n_tokens),
                       n_assignments=int(req.header.n_assignments))
        try:
            compute_start = TRACE.now_ns() if traced else 0
            out = self._recombine(req, _trace=traced)
            compute_end = TRACE.now_ns() if traced else 0
            profile = getattr(self, "_last_native_profile", None)
            if traced:
                if profile:
                    TRACE.emit("worker_graph_setup", profile["setup_start_ns"],
                               profile["setup_end_ns"], request_id=rid, layer_idx=layer,
                               span_suffix="graph", parent_span_id=parent, backend="ggml_cpu",
                               n_tokens=int(req.header.n_tokens),
                               n_assignments=int(req.header.n_assignments), graph_reuse=False,
                               allocator_reuse=True)
                    TRACE.emit("worker_ffn", profile["compute_start_ns"],
                               profile["compute_end_ns"], request_id=rid, layer_idx=layer,
                               span_suffix="ffn", parent_span_id=parent, backend="ggml_cpu",
                               n_tokens=int(req.header.n_tokens),
                               n_assignments=int(req.header.n_assignments), graph_reuse=False,
                               allocator_reuse=True)
                    TRACE.emit("worker_encode", profile["output_start_ns"],
                               profile["output_end_ns"], request_id=rid, layer_idx=layer,
                               span_suffix="native-output", parent_span_id=parent,
                               backend="ggml_cpu", bytes_=int(req.header.n_tokens) *
                               int(req.header.hidden_dim) * 4,
                               direction="device_to_host", src_backend="ggml_cpu",
                               dst_backend="host")
                else:
                    TRACE.emit("worker_ffn", compute_start, compute_end, request_id=rid,
                               layer_idx=layer, span_suffix="combined-compute",
                               parent_span_id=parent, backend="unknown",
                               n_tokens=int(req.header.n_tokens),
                               n_assignments=int(req.header.n_assignments),
                               detail="backend supplied no native phase profile")
            encode_start = TRACE.now_ns() if traced else 0
            payload = out.contiguous().view(torch.uint8).numpy().tobytes()  # trap-10 route
            header = response_header(req.header, error=False)
            encode_end = TRACE.now_ns() if traced else 0
            if traced:
                TRACE.emit("worker_encode", encode_start, encode_end, request_id=rid,
                           layer_idx=layer, span_suffix="python-encode",
                           parent_span_id=parent, backend="python", bytes_=len(payload),
                           direction="host_copy", src_backend="torch_cpu",
                           dst_backend="python_bytes")
            reply_start = TRACE.now_ns() if traced else 0
            self._reply(self._reop, self.cfg.reop_endpoint, [header, payload])
            reply_end = TRACE.now_ns() if traced else 0
            if traced:
                TRACE.emit("ipc_reply", reply_start, reply_end, request_id=rid,
                           layer_idx=layer, span_suffix="reply", parent_span_id=parent,
                           backend="zmq", bytes_=len(header) + len(payload),
                           direction="worker_to_head", src_backend="host",
                           dst_backend="ipc")
                if rid == TRACE.last:
                    TRACE.flush()
        except Exception as e:  # noqa: BLE001 - backend errors → error frame
            log.exception("expert_compute backend error")
            self._reply(self._reop, self.cfg.reop_endpoint,
                        [response_header(req.header, error=True),
                         error_payload("backend-error", repr(e))])

    def _recombine(self, req, _trace=False):
        """Partition assignments per lane ownership and accumulate lane partials
        in placement-plan declaration order (describe §5) — D-026 (declaration-order recombination).
        Degenerate at N=1; code structured and unit-pinned for N>1 (test-plan 3.4)."""
        n = req.header.n_tokens
        layer = req.header.layer_idx
        out = self._out[:n]
        lanes = self.cfg.lanes
        if len(lanes) == 1:
            self._last_native_profile = lanes[0].compute_into_profiled(
                req.activation, req.token_idx, req.expert_id, req.weight, layer, out
            ) if _trace else None
            if not _trace:
                lanes[0].compute_into(req.activation, req.token_idx, req.expert_id,
                                      req.weight, layer, out)
            return out
        out.zero_()
        partial = self._partial[:n]
        for lane in lanes:  # DECLARATION ORDER — never sorted (test-plan 3.4 pin)
            owned = {e for (l, e) in lane.backend.describe().loaded_experts if l == layer}
            allowed = torch.tensor(sorted(owned) or [-1], dtype=torch.int32)
            mask = torch.isin(req.expert_id, allowed)
            if not bool(mask.any()):
                continue
            lane.compute_into(req.activation, req.token_idx[mask], req.expert_id[mask],
                              req.weight[mask], layer, partial)
            out += partial
        return out

    # ---- preload (PULL, no reply) -------------------------------------------

    def _on_preload(self) -> None:
        frames = self._preload.recv_multipart(copy=False)
        try:
            validate_preload(frames, self.cfg.max_preload_experts)
            log.info("preload received (%d frames) — v0 no-op, discarded", len(frames))
        except ReopReject as e:
            log.warning("preload discarded: %s", e)
        # No reply — PUSH/PULL has no reply channel (reo-p §6).

    # ---- REP reset / reply --------------------------------------------------

    def _reply(self, socket, endpoint, parts) -> None:
        try:
            socket.send_multipart(parts)
        except zmq.Again:
            log.warning("send timeout on %s — resetting REP (dead peer)", endpoint)
            new = self._reset_rep(socket, endpoint)
            if socket is self._management:
                self._management = new
            elif socket is self._reop:
                self._reop = new

    def _reset_rep(self, socket, endpoint):
        """Close + recreate + reapply options + rebind (reo-p §7 REP reset)."""
        try:
            socket.close(linger=0)
        except Exception:  # noqa: BLE001
            pass
        return self._make_rep(endpoint)
