"""G-FFSW core (todo-2-15) — the productized ggml_cpu lane over the REAL Receiver wire.

Brings up an actual ``ff_worker.receiver.Receiver`` (the SAME Receiver run_gate/ff-worker
--from-swarm drives — it speaks REOP + FFSW plan-sync) hosting a ``GgmlCpuBackend`` lane on
the real gate21 layer-10 Q4 shards, sends a real 5-frame expert_compute REOP request over
ipc://, and asserts the 2-frame full-size response is BIT-IDENTICAL to a direct
GgmlCpuBackend.compute — i.e. the wire path (validate -> lanes.compute_into -> ggml_cpu ->
libffkggml -> response) is transparent. This is the concrete demonstration that the packaged
Python ff-worker HOSTS ff::kggml (retiring T23's "the Python ff-worker cannot host it" and
"run_gate NOT usable"). The full 8-prompt run_gate --mode real / ff-head E2E is the heavier
G-FFSW/E-STRANGER leg run out-of-band (needs the 21 GB head); this pins the hosting itself.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest
import torch
import zmq

from ff_backends import GgmlCpuBackend
from ff_backends.base import BackendConfig, ModelMetadata
from ff_worker.lanes import LaneRunner
from ff_worker.receiver import Receiver, ReceiverConfig
from ff_worker.wire import DTYPE_FROM_NAME

from _worker_helpers import compute_frames, short_tmpdir

SHARDS = os.environ.get("FF_T23_SHARDS", "/path/to/scratch/splits/gate21/shards")
LAYER = 10
N_EXPERTS = 16
HIDDEN = 2048
INTER = 512

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(SHARDS, f"model-layer-{LAYER}-expert-0.q4_k_m.gguf_ff")),
    reason=f"staged Q4 shards absent under {SHARDS} (real-artifact test)")


def _make_backend():
    mm = ModelMetadata(hidden_size=HIDDEN, ffn_intermediate_size=INTER, activation_fn="silu",
                       activation_dtype=torch.float32, quant_scheme="q4_k_m",
                       n_experts_per_layer=256)
    return GgmlCpuBackend(BackendConfig(
        expert_shard_root=SHARDS, expert_assignment=[(LAYER, e) for e in range(N_EXPERTS)],
        model_metadata=mm, resource_hints={"num_threads": 8}))


def test_ggml_cpu_lane_over_reop_wire():
    d = short_tmpdir()
    endpoints = {n: f"ipc://{os.path.join(d, n + '.sock')}" for n in ("management", "reop", "preload")}
    backend = _make_backend()
    cfg = ReceiverConfig(
        management_endpoint=endpoints["management"], reop_endpoint=endpoints["reop"],
        preload_endpoint=endpoints["preload"], worker_box_name="ggml-box",
        model_identity="gate21@q4_k_m", hidden_size=HIDDEN, ffn_intermediate_size=INTER,
        activation_fn="silu", activation_dtype_name="fp32",
        activation_dtype_code=DTYPE_FROM_NAME["fp32"], weight_dtype_or_quant="q4_k_m",
        n_routed_experts_per_layer=256, n_shared_experts_per_layer=1, router_top_k=8,
        n_layers=40, moe_layers=(LAYER, 25), max_tokens_per_request=8192,
        max_assignments_per_request=65536, max_preload_experts=1024, reop_timeout_ms=2000,
        lanes=[LaneRunner("lane0", backend)])
    receiver = Receiver(cfg)
    receiver.load()
    assert backend.ready()
    assert backend.describe().backend_kind == "ggml_cpu"

    bound = threading.Event()

    def _run():
        receiver.bind()
        bound.set()
        try:
            receiver.serve_forever()
        finally:
            receiver.close()

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    assert bound.wait(timeout=10)

    try:
        # A valid token-major/rank-order SoA over resident experts [0,16), n_tokens=3, k=8.
        n_tokens, k = 3, 8
        act = torch.rand((n_tokens, HIDDEN), dtype=torch.float32) * 2 - 1
        tok = np.repeat(np.arange(n_tokens, dtype=np.uint32), k)
        eid = np.array([(t + j) % N_EXPERTS for t in range(n_tokens) for j in range(k)], dtype=np.uint32)
        w = np.array([0.05 + 0.1 * j + 0.01 * t for t in range(n_tokens) for j in range(k)],
                     dtype=np.float32)

        frames = compute_frames(activation=act, token_idx=tok, expert_id=eid, weight=w,
                                dtype_code=DTYPE_FROM_NAME["fp32"], request_id=1,
                                layer_idx=LAYER, hidden=HIDDEN)
        ctx = zmq.Context()
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVTIMEO, 10000)
        s.setsockopt(zmq.SNDTIMEO, 5000)
        s.connect(endpoints["reop"])
        s.send_multipart(frames)
        resp = s.recv_multipart()

        assert len(resp) == 2, f"expected 2-frame response, got {len(resp)}"
        wire_out = np.frombuffer(resp[1], dtype=np.float32).reshape(n_tokens, HIDDEN)
        assert np.all(np.isfinite(wire_out))
        assert np.any(wire_out != 0)

        # Real ragged FF-Q4 request with an interior zero-owned row and three k buckets.
        ragged_tokens = 5
        ragged_tok = np.array([0, 0, 2, 3, 3, 3, 4, 4], dtype=np.uint32)
        ragged_eid = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint32)
        ragged_w = np.array([0.11, 0.22, 0.33, 0.14, 0.25, 0.36, 0.47, 0.58], dtype=np.float32)
        ragged_act = torch.rand((ragged_tokens, HIDDEN), dtype=torch.float32) * 2 - 1
        ragged_frames = compute_frames(
            activation=ragged_act, token_idx=ragged_tok, expert_id=ragged_eid,
            weight=ragged_w, dtype_code=DTYPE_FROM_NAME["fp32"], request_id=2,
            layer_idx=LAYER, hidden=HIDDEN)
        s.send_multipart(ragged_frames)
        ragged_resp = s.recv_multipart()
        assert len(ragged_resp) == 2
        ragged_wire_out = np.frombuffer(ragged_resp[1], dtype=np.float32).reshape(ragged_tokens, HIDDEN)
        s.close(linger=0)
        ctx.destroy(linger=0)

        # Direct uniform and exact one-token references on the same backend/device path.
        ref = _make_backend()
        ref.load()
        ref_out = torch.zeros((n_tokens, HIDDEN), dtype=torch.float32)
        ref.compute(act, torch.from_numpy(tok.astype(np.int32)),
                    torch.from_numpy(eid.astype(np.int32)), torch.from_numpy(w),
                    LAYER, ref_out)
        assert np.array_equal(wire_out, ref_out.numpy()), "wire response != direct backend.compute"

        ragged_ref = torch.zeros((ragged_tokens, HIDDEN), dtype=torch.float32)
        for token in range(ragged_tokens):
            mask = np.flatnonzero(ragged_tok == token)
            if mask.size == 0:
                continue
            local_tok = torch.zeros(mask.size, dtype=torch.int32)
            local_out = torch.empty((1, HIDDEN), dtype=torch.float32)
            ref.compute(ragged_act[token:token + 1], local_tok,
                        torch.from_numpy(ragged_eid[mask].astype(np.int32)),
                        torch.from_numpy(ragged_w[mask]), LAYER, local_out)
            ragged_ref[token].copy_(local_out[0])
        ref.shutdown()
        assert np.array_equal(ragged_wire_out, ragged_ref.numpy())
        assert ragged_wire_out[1].tobytes() == bytes(HIDDEN * np.dtype(np.float32).itemsize)
        assert np.any(ragged_wire_out[[0, 2, 3, 4]] != 0)
    finally:
        receiver.request_stop()
        th.join(timeout=10)
        import shutil
        shutil.rmtree(d, ignore_errors=True)
