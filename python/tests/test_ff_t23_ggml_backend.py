"""ggml_cpu backend registration — regression locks + the todo-2-15 D-122 (startup BACKENDS-registry dispatch) flip.

  P-1  (G-SWARM)  swarm validation accepts a `backend: ggml_cpu` lane; still rejects unknown.
  P-2  (G-BUILDER) Builder 9.8 D-123 (backend_kind cross-check) accepts a ggml_cpu lane whose
       describe echoes backend_kind: ggml_cpu; rejects a describe/swarm mismatch.
  P-3  (G-STARTUP) ff_worker startup for a ggml_cpu lane now RESOLVES BACKENDS["ggml_cpu"]
       -> GgmlCpuBackend and builds a LaneRunner (todo-2-15 CLOSED the D-122 (startup BACKENDS-registry dispatch) gap —
       the T23 "the Python ff-worker cannot host it / N/A-declared" reality is retired). The
       honest-fail path still survives for a genuinely unregistered backend (defensive lookup).

Crafted-mapping fast path (test_ff45_helpers precedent). No live worker (construction only —
no load(), so no shards/facade .so are touched).
"""

from __future__ import annotations

import copy
import os
import tempfile
import uuid

import pytest
import yaml

import ff_swarm
from ff_swarm import SwarmValidationError
from ff.builder import BuilderValidationError, HeadMeta, validate_session
from ff_worker.startup import WorkerStartupError, worker_config_from_swarm

from test_ff45_helpers import body_for_node, canonical_swarm_dict, worker_nodes


def _set_worker_backend(swarm_dict: dict, backend: str) -> None:
    for box in swarm_dict["boxes"]:
        for node in box["nodes"]:
            if node.get("role") == "worker":
                node["lanes"][0]["backend"] = backend


# --- P-1: swarm validation (D-121 (swarm registration lift) analog: ggml_cpu is KNOWN) -------

def test_swarm_accepts_ggml_cpu_lane():
    d = canonical_swarm_dict()
    _set_worker_backend(d, "ggml_cpu")
    ff_swarm.validate(copy.deepcopy(d))   # no raise


def test_swarm_still_rejects_unknown_backend():
    d = canonical_swarm_dict()
    _set_worker_backend(d, "bogus_backend_xyz")
    with pytest.raises(SwarmValidationError):
        ff_swarm.validate(copy.deepcopy(d))


def test_swarm_rejects_device_id_on_ggml_cpu_lane():
    # ggml_cpu is a CPU-kind backend (not in _GPU_BACKENDS) — the reserved device_id field
    # is rejected on it exactly as on pytorch_cpu (swarm reserved-field check).
    d = canonical_swarm_dict()
    _set_worker_backend(d, "ggml_cpu")
    for box in d["boxes"]:
        for node in box["nodes"]:
            if node.get("role") == "worker":
                node["lanes"][0]["device_id"] = 0
    with pytest.raises(SwarmValidationError):
        ff_swarm.validate(copy.deepcopy(d))


# --- P-2: Builder 9.8 D-123 (backend_kind cross-check) exercised at the ggml_cpu name --

def _ggml_session():
    """A VALID crafted (loaded, responses, head_meta) with ggml_cpu lanes end-to-end."""
    swarm_dict = canonical_swarm_dict()
    _set_worker_backend(swarm_dict, "ggml_cpu")
    loaded = ff_swarm.validate(copy.deepcopy(swarm_dict))
    responses = {}
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            if node.role == "worker":
                body = body_for_node(loaded, node, box.name)
                body["lane_runners"][0]["backend_kind"] = "ggml_cpu"   # describe echoes the name
                responses[node.name] = body
    head_meta = HeadMeta(file_kind="head_ghost", swarm_yaml_sha256_hex=None,
                         n_layers=loaded.swarm.model.metadata.n_layers, mtp_layers=())
    return loaded, responses, head_meta


def test_builder_accepts_ggml_cpu_matching_describe():
    loaded, responses, head_meta = _ggml_session()
    plan = validate_session(loaded, head_meta, responses, n_ubatch=64)
    assert len(plan.receivers) >= 1


def test_builder_rejects_ggml_cpu_describe_mismatch():
    loaded, responses, head_meta = _ggml_session()
    # describe reports pytorch_cpu while the swarm lane declares ggml_cpu -> 9.8 fatal.
    first = worker_nodes(loaded)[0][0].name
    responses[first]["lane_runners"][0]["backend_kind"] = "pytorch_cpu"
    with pytest.raises(BuilderValidationError) as e:
        validate_session(loaded, head_meta, responses, n_ubatch=64)
    assert e.value.check_id == "9.8"


# --- P-3: startup RESOLVES a ggml_cpu lane (todo-2-15 closed D-122 (startup BACKENDS-registry dispatch)); honest-fail survives --

def _write_ggml_swarm_yaml() -> str:
    sockdir = os.path.join(tempfile.gettempdir(), f"ffs-t23-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(sockdir, exist_ok=True)

    def ep(name):
        return f"ipc://{os.path.join(sockdir, name + '.sock')}"

    d = {
        "swarm_version": 1, "schema_version": 0,
        "model": {
            "identity": "t23-ggml@q4_k_m", "full_model_path": "/x/full.gguf",
            "head_path": "/x/head.gguf_ff", "shard_root": "/x/shards",
            "metadata": {
                "hidden_size": 64, "ffn_intermediate_size": 96, "activation_fn": "silu",
                "activation_dtype": "fp32", "weight_dtype_or_quant": "q4_k_m", "n_layers": 3,
                "n_routed_experts_per_layer": 4, "n_shared_experts_per_layer": 0,
                "router_top_k": 2, "moe_layers": [0, 1, 2],
            },
        },
        "boxes": [{
            "name": "box0",
            "nodes": [
                {"name": "head-node", "role": "head"},
                {"name": "ggml-worker", "role": "worker",
                 "transport": {"management": ep("mgmt"), "reop": ep("reop"), "preload": ep("preload")},
                 "lanes": [{"name": "lane0", "backend": "ggml_cpu", "num_threads": 4}]},
            ],
        }],
        "placement": {"rules": [
            {"layer": 0, "mode": "decline"},
            {"layer_range": [1, 2], "mode": "intercept",
             "experts": [{"expert_range": [0, 3], "lane": "lane0"}]},
        ]},
        "operational": {"prefill_local": False},
    }
    path = os.path.join(sockdir, "swarm.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(d, f)
    return path


def test_startup_ggml_cpu_lane_resolves_backend():
    # todo-2-15: the D-122 (startup BACKENDS-registry dispatch) point is CLOSED — worker_config_from_swarm now
    # resolves BACKENDS["ggml_cpu"] -> GgmlCpuBackend and builds a LaneRunner (construction
    # only; no load(), so the facade .so / shards are NOT touched). This is the concrete
    # retirement of the T23 "the Python ff-worker cannot host it" declaration.
    from ff_backends import GgmlCpuBackend
    path = _write_ggml_swarm_yaml()
    cfg = worker_config_from_swarm(path, "ggml-worker")
    assert len(cfg.lanes) == 1
    backend = cfg.lanes[0].backend
    assert isinstance(backend, GgmlCpuBackend)
    assert not backend.ready()   # construction only — not loaded
    assert backend.describe().backend_kind == "ggml_cpu"


def test_startup_unregistered_backend_still_fails_fast(monkeypatch):
    # The honest-fail path survives: if a lane resolves to a backend NOT in the registry,
    # startup raises WorkerStartupError listing the known backends (startup.py defensive
    # lookup). Simulated by removing ggml_cpu from the registry the startup module reads.
    import ff_worker.startup as startup_mod
    patched = dict(startup_mod.BACKENDS)
    patched.pop("ggml_cpu", None)
    monkeypatch.setattr(startup_mod, "BACKENDS", patched)
    path = _write_ggml_swarm_yaml()
    with pytest.raises(WorkerStartupError) as e:
        worker_config_from_swarm(path, "ggml-worker")
    msg = str(e.value)
    assert "ggml_cpu" in msg and "unknown backend" in msg
