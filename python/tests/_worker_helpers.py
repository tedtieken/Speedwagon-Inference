"""Shared harness for group 4.4 Receiver-side tests (test-plan §0).

- Receiver runs in-process on a background thread with sockets created in that
  thread (sockets never cross threads); the mock Dispatcher client uses its own
  context. ``ipc://`` endpoints live under a short /tmp dir (path limit ~107 B).
- The mock client is raw pyzmq REQ/PUSH + the ``ff_worker.wire`` codec — the
  same encoder the real Dispatcher (T8) will cross-check against.
"""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
import threading
import uuid

import numpy as np
import torch
import zmq

from ff_backends import BackendConfig, ModelMetadata, PytorchCpuBackend
from ff_backends.base import TORCH_DTYPE_FROM_NAME
from ff_worker.lanes import LaneRunner
from ff_worker.receiver import Receiver, ReceiverConfig
from ff_worker.wire import (
    DTYPE_FROM_NAME,
    HEADER_SIZE,
    MAGIC,
    REOP_VERSION,
    VERB_DESCRIBE,
    VERB_EXPERT_COMPUTE,
    VERB_PRELOAD,
    Header,
    pack_header,
)

from synthetic_shards import write_lane_shards

# Toy geometry (matches ff_fixtures specs: hidden 64, n_ff 96, 4 experts, top_k 2).
HIDDEN = 64
INTER = 96
N_EXPERTS = 4
TOP_K = 2
LAYER = 1
ACTIVATION = "fp16"
IDENTITY = "toy_moe@f16"


def short_tmpdir() -> str:
    d = os.path.join(tempfile.gettempdir(), f"ffw-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(d, exist_ok=True)
    return d


class WorkerHarness:
    """A loaded single-lane Receiver serving on ipc:// + a mock REQ/PUSH client."""

    def __init__(self, *, experts=range(N_EXPERTS), layer=LAYER, quant="f16",
                 activation=ACTIVATION, hidden=HIDDEN, inter=INTER, top_k=TOP_K,
                 n_experts=N_EXPERTS, identity=IDENTITY, lanes=None,
                 shard_dir=None, **cfg_overrides):
        self.dir = short_tmpdir()
        self.hidden = hidden
        self.inter = inter
        self.activation = activation
        self.dtype_code = DTYPE_FROM_NAME[activation]
        self.torch_dtype = TORCH_DTYPE_FROM_NAME[activation]
        self.layer = layer
        self.top_k = top_k

        pairs = [(layer, e) for e in experts]
        sd = shard_dir or os.path.join(self.dir, "shards")
        self.shards = write_lane_shards(
            sd, pairs, hidden=hidden, inter=inter, quant=quant, identity=identity)

        if lanes is None:
            meta = ModelMetadata(
                hidden_size=hidden, ffn_intermediate_size=inter, activation_fn="silu",
                activation_dtype=self.torch_dtype, quant_scheme=quant,
                n_experts_per_layer=n_experts)
            backend = PytorchCpuBackend(BackendConfig(
                expert_shard_root=sd, expert_assignment=pairs, model_metadata=meta,
                resource_hints={"num_threads": 2}, expected_identity=identity))
            lanes = [LaneRunner("lane0", backend)]

        endpoints = {name: f"ipc://{os.path.join(self.dir, name + '.sock')}"
                     for name in ("management", "reop", "preload")}
        self.endpoints = endpoints
        cfg = ReceiverConfig(
            management_endpoint=endpoints["management"],
            reop_endpoint=endpoints["reop"],
            preload_endpoint=endpoints["preload"],
            worker_box_name=cfg_overrides.pop("worker_box_name", "toy-box"),
            model_identity=cfg_overrides.pop("model_identity", identity),
            hidden_size=hidden, ffn_intermediate_size=inter, activation_fn="silu",
            activation_dtype_name=activation, activation_dtype_code=self.dtype_code,
            weight_dtype_or_quant=quant, n_routed_experts_per_layer=n_experts,
            n_shared_experts_per_layer=0, router_top_k=top_k, n_layers=3,
            moe_layers=(1, 2),
            max_tokens_per_request=cfg_overrides.pop("max_tokens_per_request", 8192),
            max_assignments_per_request=cfg_overrides.pop("max_assignments_per_request", 65536),
            max_preload_experts=cfg_overrides.pop("max_preload_experts", 1024),
            reop_timeout_ms=1000, lanes=lanes)
        for k, v in cfg_overrides.items():
            setattr(cfg, k, v)
        self.cfg = cfg
        self.receiver = Receiver(cfg)
        self._thread = None
        self._client_ctx = None
        # Spy: count compute invocations so validation negatives can assert the
        # backend was NOT reached (test-plan §3.2).
        self.compute_count = 0
        self.backend = lanes[0].backend if len(lanes) == 1 else None
        if self.backend is not None:
            _real = self.backend.compute

            def _counting(*a, **k):
                self.compute_count += 1
                return _real(*a, **k)

            self.backend.compute = _counting

    # ---- lifecycle ----------------------------------------------------------

    def start(self):
        self.receiver.load()

        def _run():
            self.receiver.bind()
            self._bound.set()
            try:
                self.receiver.serve_forever()
            finally:
                # Close sockets + context in the thread that owns them (reo-p
                # "sockets never shared across threads"); an un-closed context
                # blocks zmq_ctx_term at exit.
                self.receiver.close()

        self._bound = threading.Event()
        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        self._bound.wait(timeout=10)
        return self

    def stop(self):
        self.receiver.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=10)  # serve thread closes the receiver in-thread
        if self._client_ctx is not None:
            self._client_ctx.destroy(linger=0)
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---- mock client --------------------------------------------------------

    def _ctx(self):
        if self._client_ctx is None:
            self._client_ctx = zmq.Context()
        return self._client_ctx

    def _req(self, endpoint, rcvtimeo=2000):
        s = self._ctx().socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVTIMEO, rcvtimeo)
        s.setsockopt(zmq.SNDTIMEO, 2000)
        s.connect(endpoint)
        return s

    def request_reop(self, frames, rcvtimeo=2000):
        s = self._req(self.endpoints["reop"], rcvtimeo)
        try:
            s.send_multipart(frames)
            return s.recv_multipart()
        finally:
            s.close(linger=0)

    def request_management(self, frames, rcvtimeo=2000):
        s = self._req(self.endpoints["management"], rcvtimeo)
        try:
            s.send_multipart(frames)
            return s.recv_multipart()
        finally:
            s.close(linger=0)

    def push_preload(self, frames):
        s = self._ctx().socket(zmq.PUSH)
        s.setsockopt(zmq.LINGER, 200)
        s.connect(self.endpoints["preload"])
        try:
            s.send_multipart(frames)
        finally:
            s.close(linger=200)


# --- frame builders (mock encoder) ------------------------------------------


def make_header(**kw) -> Header:
    base = dict(magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE,
                verb=VERB_EXPERT_COMPUTE, flags=0, wire_quant_scheme=0,
                activation_dtype=0, request_id=0, layer_idx=0, n_tokens=0,
                hidden_dim=0, n_assignments=0)
    base.update(kw)
    return Header(**base)


def compute_frames(*, activation, token_idx, expert_id, weight, dtype_code,
                   request_id=1, layer_idx=LAYER, hidden=HIDDEN):
    """Build the 5 expert_compute request frames from arrays.

    activation: torch.Tensor [n_tokens, hidden] in the wire dtype.
    token_idx/expert_id: numpy uint32; weight: numpy float32.
    """
    n_tokens = activation.shape[0]
    n_assign = len(token_idx)
    hdr = make_header(verb=VERB_EXPERT_COMPUTE, activation_dtype=dtype_code,
                      request_id=request_id, layer_idx=layer_idx, n_tokens=n_tokens,
                      hidden_dim=hidden, n_assignments=n_assign)
    act_bytes = activation.contiguous().view(torch.uint8).numpy().tobytes()
    ti = np.asarray(token_idx, dtype=np.uint32).tobytes()
    ei = np.asarray(expert_id, dtype=np.uint32).tobytes()
    w = np.asarray(weight, dtype=np.float32).tobytes()
    return [pack_header(hdr), act_bytes, ti, ei, w]


def describe_frames(request_id=7):
    return [pack_header(make_header(verb=VERB_DESCRIBE, request_id=request_id))]


def preload_frames(expert_ids, *, layer_idx=LAYER):
    ids = np.asarray(list(expert_ids), dtype=np.uint32)
    hdr = make_header(verb=VERB_PRELOAD, request_id=0, layer_idx=layer_idx,
                      n_assignments=len(ids))
    return [pack_header(hdr), ids.tobytes()]


def u32_bytes_with_raw(values):
    """Pack raw u32 values (allowing high-bit patterns like 0xFFFFFFFF)."""
    return struct.pack(f"<{len(values)}I", *[v & 0xFFFFFFFF for v in values])
