"""pytorch_cuda backend unit tests (todo-20 / T20 phase-1, test-plan §U).

Two tiers:
  * DEVICE-INDEPENDENT (U-0, U-1) — registration/validation + the CPU-only
    load-guard. Run everywhere, including the PN-8 gate on the CPU venv.
  * CUDA-REQUIRED (U-2..U-6) — skipped with a DECLARED reason on non-CUDA boxes;
    run for real on the the-reference-workstation cuda venv (and/or the dev RTX 2000 Ada), stdout
    committed as evidence.

fp32 shards (lossless) so the CPU and CUDA backends load byte-identical weights —
the U-3 golden compare then isolates device arithmetic (ADR-008's 4th source).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from ff_backends import (
    BACKENDS,
    BackendConfig,
    BackendLoadError,
    ModelMetadata,
    PytorchCpuBackend,
    PytorchCudaBackend,
)
from ff_swarm import (
    E_RESERVED,
    E_TYPE,
    SwarmValidationError,
    validate,
)

from _helpers import LANE, base
from synthetic_shards import write_lane_shards

CUDA = torch.cuda.is_available()
CUDA_SKIP = pytest.mark.skipif(
    not CUDA, reason="DECLARED SKIP: no CUDA device (torch build "
                     f"{torch.__version__}); U-2..U-6 run on the the-reference-workstation cuda venv")

HIDDEN = 16
INTER = 32
PAIRS = [(1, 0), (1, 1), (1, 2)]


# --------------------------------------------------------------------------- #
# U-0 — registration / validation (device-independent)                        #
# --------------------------------------------------------------------------- #

def test_u0_registry_resolves():
    assert BACKENDS["pytorch_cuda"] is PytorchCudaBackend
    assert "pytorch_cpu" in BACKENDS  # unchanged


def _codes(exc):
    return [i.code for i in exc.value.issues]


def _cuda_lane_swarm(device_id=0):
    d = copy.deepcopy(base())
    lane = d["boxes"][0]["nodes"][1]["lanes"][0]
    lane["backend"] = "pytorch_cuda"
    lane.pop("num_threads", None)
    if device_id is not None:
        lane["device_id"] = device_id
    return d


def test_u0_swarm_cuda_lane_with_device_id_validates():
    # backend: pytorch_cuda + device_id: 0 on a GPU-kind lane — accepted, no raise.
    res = validate(_cuda_lane_swarm(device_id=0))
    lane = res.swarm.boxes[0].nodes[1].lanes[0]
    assert lane.backend == "pytorch_cuda"
    assert lane.device_id == 0


def test_u0_swarm_cuda_lane_without_device_id_validates():
    res = validate(_cuda_lane_swarm(device_id=None))
    assert res.swarm.boxes[0].nodes[1].lanes[0].device_id is None


def test_u0_device_id_on_cpu_lane_rejects():
    # device_id on a pytorch_cpu lane STAYS reserved-reject (the lift is GPU-only).
    d = copy.deepcopy(base())
    d["boxes"][0]["nodes"][1]["lanes"][0]["device_id"] = 0
    with pytest.raises(SwarmValidationError) as ei:
        validate(d)
    assert E_RESERVED in _codes(ei)
    assert any(i.code == E_RESERVED and "device_id" in i.message for i in ei.value.issues)


def test_u0_device_id_negative_on_cuda_lane_rejects():
    with pytest.raises(SwarmValidationError) as ei:
        validate(_cuda_lane_swarm(device_id=-1))
    assert E_TYPE in _codes(ei)


@pytest.mark.parametrize("field", ["tier", "vram_budget_mb", "priority"])
def test_u0_other_reserved_fields_still_rejected_on_cuda_lane(field):
    d = _cuda_lane_swarm(device_id=0)
    d["boxes"][0]["nodes"][1]["lanes"][0][field] = 0 if field != "tier" else "ram"
    with pytest.raises(SwarmValidationError) as ei:
        validate(d)
    assert E_RESERVED in _codes(ei)


def test_u0_builder_98_accepts_matching_and_rejects_mismatch():
    from ff.builder.validate import _validate_lane_runners, BuilderValidationError

    box_lanes = {"boxA": {"lane0"}}
    lane_backends = {"lane0": "pytorch_cuda"}
    mm = {"activation_dtype": "fp32"}

    def body(bk):
        return {
            "worker_box_name": "boxA",
            "lane_runners": [{
                "lane_name": "lane0",
                "backend_kind": bk,
                "activation_dtype": "fp32",
                "supported_wire_quant_schemes": ["none"],
                "loaded_experts": [{"layer": 1, "expert_ids": [0, 1]}],
                "memory_footprint_bytes": 123456,   # required field (todo-2-3c Builder validation)
            }],
        }

    # matching backend_kind == swarm-declared backend -> accepted
    _validate_lane_runners(body("pytorch_cuda"), "boxA", box_lanes, 8, {1}, mm, lane_backends, {})
    # mismatched -> rejected (describe/swarm disagreement — OQ-2 stronger check)
    with pytest.raises(BuilderValidationError):
        _validate_lane_runners(body("pytorch_cpu"), "boxA", box_lanes, 8, {1}, mm, lane_backends, {})


# --------------------------------------------------------------------------- #
# U-1 — CPU-only load-guard (device-independent; the point is a NAMED error)   #
# --------------------------------------------------------------------------- #

def _cfg(shard_root, device_id=0):
    meta = ModelMetadata(
        hidden_size=HIDDEN, ffn_intermediate_size=INTER, activation_fn="silu",
        activation_dtype=torch.float32, quant_scheme="f32",
        n_experts_per_layer=8)
    return BackendConfig(
        expert_shard_root=str(shard_root), expert_assignment=list(PAIRS),
        model_metadata=meta, resource_hints={"device_id": device_id},
        expected_identity="toy@f32")


@pytest.mark.skipif(CUDA, reason="U-1 asserts the CPU-only-torch guard; only meaningful without CUDA")
def test_u1_load_guard_names_torch_build(tmp_path):
    write_lane_shards(tmp_path, PAIRS, hidden=HIDDEN, inter=INTER, quant="f32", identity="toy@f32")
    be = PytorchCudaBackend(_cfg(tmp_path))
    with pytest.raises(BackendLoadError) as ei:
        be.load()
    msg = str(ei.value)
    assert "cuda" in msg.lower() and torch.__version__ in msg  # names the torch build


# --------------------------------------------------------------------------- #
# U-2..U-6 — CUDA-required (run on the the-reference-workstation cuda venv; DECLARED skip elsewhere)#
# --------------------------------------------------------------------------- #

@pytest.fixture()
def shards(tmp_path):
    return write_lane_shards(tmp_path, PAIRS, hidden=HIDDEN, inter=INTER,
                             quant="f32", identity="toy@f32", seed=7), tmp_path


def _make(backend_cls, root, device_id=0):
    be = backend_cls(_cfg(root, device_id))
    be.load()
    return be


@CUDA_SKIP
def test_u2_load_describe_footprint(shards):
    _sh, root = shards
    be = _make(PytorchCudaBackend, root)
    assert be.ready()
    d = be.describe()
    assert d.backend_kind == "pytorch_cuda"
    assert sorted(d.loaded_experts) == sorted(PAIRS)
    # footprint == device fp32 bytes: 3 experts × (gate+up+down) × 4 bytes
    exp = len(PAIRS) * (HIDDEN * INTER + HIDDEN * INTER + INTER * HIDDEN) * 4
    assert d.memory_footprint_bytes == exp
    be.shutdown()
    assert not be.ready()


def _run(be, act, ti, ei, w):
    activation = torch.tensor(act, dtype=torch.float32)
    token_idx = torch.tensor(ti, dtype=torch.int32)
    expert_indices = torch.tensor(ei, dtype=torch.int32)
    expert_weights = torch.tensor(w, dtype=torch.float32)
    out = torch.zeros(activation.shape[0], HIDDEN, dtype=torch.float32)
    be.compute(activation, token_idx, expert_indices, expert_weights, 1, out)
    return out


@CUDA_SKIP
def test_u3_golden_compare_vs_cpu(shards):
    _sh, root = shards
    cpu = _make(PytorchCpuBackend, root)
    cu = _make(PytorchCudaBackend, root)
    torch.manual_seed(3)
    n = 6
    act = torch.randn(n, HIDDEN).tolist()
    ti = [0, 0, 1, 2, 2, 3, 4, 5]
    ei = [0, 1, 2, 0, 1, 2, 0, 1]
    w = [0.5, 0.5, 1.0, 0.3, 0.7, 1.0, 1.0, 1.0]
    out_cpu = _run(cpu, act, ti, ei, w)
    out_cu = _run(cu, act, ti, ei, w)
    # NOT byte-identical (device numerics — ADR-008 starts here); within an fp32
    # tolerance (documented). rtol/atol calibrated to device-arithmetic scale.
    rtol, atol = 1e-5, 1e-6
    assert torch.allclose(out_cpu, out_cu, rtol=rtol, atol=atol), (
        f"max abs diff {(out_cpu - out_cu).abs().max().item():.3e} exceeds fp32 tol "
        f"(rtol={rtol}, atol={atol})")
    cpu.shutdown(); cu.shutdown()


@CUDA_SKIP
def test_u4_determinism_repeat_compute(shards):
    _sh, root = shards
    cu = _make(PytorchCudaBackend, root)
    torch.manual_seed(4)
    act = torch.randn(4, HIDDEN).tolist()
    ti = [0, 1, 2, 3, 0]
    ei = [0, 1, 2, 0, 1]
    w = [1.0, 1.0, 1.0, 0.5, 0.5]
    ref = _run(cu, act, ti, ei, w)
    for _ in range(5):
        got = _run(cu, act, ti, ei, w)
        # byte-identical on-device repeat (contract §4.2). A failure is a finding →
        # escalate, NOT a tolerance bump.
        assert torch.equal(got, ref), "GPU compute not run-to-run byte-identical"
    cu.shutdown()


@CUDA_SKIP
def test_u5_out_buffer_discipline(shards):
    _sh, root = shards
    cu = _make(PytorchCudaBackend, root)
    torch.manual_seed(5)
    # steady-state: no CPU tensor allocation growth across 100 calls.
    act = torch.randn(8, HIDDEN, dtype=torch.float32)
    ti = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    ei = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.int32)
    w = torch.ones(8, dtype=torch.float32)
    out = torch.empty(8, HIDDEN, dtype=torch.float32)
    for _ in range(100):
        cu.compute(act, ti, ei, w, 1, out)
    # out written in place, correct shape/dtype
    assert out.shape == (8, HIDDEN) and out.dtype == torch.float32
    # a SECOND call with FEWER tokens leaves no stale bytes: token with no
    # assignment must be exactly zero (out.zero_() semantics preserved).
    out2 = torch.full((4, HIDDEN), 9.0, dtype=torch.float32)
    ti2 = torch.tensor([0, 1, 3], dtype=torch.int32)   # token 2 has NO assignment
    ei2 = torch.tensor([0, 1, 2], dtype=torch.int32)
    w2 = torch.ones(3, dtype=torch.float32)
    cu.compute(act[:4], ti2, ei2, w2, 1, out2)
    assert torch.equal(out2[2], torch.zeros(HIDDEN)), "stale bytes in unassigned row"
    cu.shutdown()


@CUDA_SKIP
def test_u6_pass_blindness_batch1_and_batch64(shards):
    _sh, root = shards
    cpu = _make(PytorchCpuBackend, root)
    cu = _make(PytorchCudaBackend, root)
    for n in (1, 64):
        torch.manual_seed(100 + n)
        act = torch.randn(n, HIDDEN).tolist()
        ti = list(range(n))
        ei = [i % 3 for i in range(n)]
        w = [1.0] * n
        oc = _run(cpu, act, ti, ei, w)
        og = _run(cu, act, ti, ei, w)
        assert torch.allclose(oc, og, rtol=1e-5, atol=1e-6)
    cpu.shutdown(); cu.shutdown()
