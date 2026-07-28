"""todo-2-6 leg (b) — GgmlCudaBackend tier (test-plan V-b1.2) + the lesson-38 vocabulary
roll-call parity cells (V-b1.4).

Three gates, all DECLARED (lesson-26/33 — a skipped leg is named, never silently green):
  * device-independent cells (registry/vocabulary/derivation/fp32) always run;
  * real-artifact cells (unknown-device fail-fast) need the staged shards + a dev-ABI
    libffkggml (SKIP-declared otherwise);
  * CUDA-required cells (load/describe/parity/determinism/fail-fast) additionally need
    FF_GGML_CUDA_TESTS=1 — set explicitly on the the-reference-workstation run against the CUDA-enabled
    facade (FF_KGGML_LIB), output committed as evidence.

Verdict vocabulary (lesson-35): the CUDA-vs-CPU compute cell is a NEW arithmetic class
(quantized MMQ/MMVQ vs CPU repack kernels — E-b4): the distribution is RECORDED (stdout,
committed) and only broad structural rails are asserted (finite, non-zero, cosine) —
NEVER a byte-exact expectation. Byte-exact language appears ONLY on the on-device 5x
determinism repeat (engine==engine same-device).
"""
from __future__ import annotations

import copy
import os

import pytest
import torch

from ff_backends import BACKENDS, GgmlCpuBackend, GgmlCudaBackend, GgmlVulkanBackend
from ff_backends.base import (
    BackendComputeError,
    BackendConfig,
    BackendLoadError,
    ModelMetadata,
)
from ff_swarm import E_RESERVED, SwarmValidationError, validate
from ff_swarm.validate import E_BACKEND_UNKNOWN

from _helpers import base

SHARDS = os.environ.get("FF_T23_SHARDS", "/path/to/scratch/splits/gate21/shards")
QUANT_TAG = "q4_k_m"
LAYER = int(os.environ.get("FF_GGML_TEST_LAYER", "10"))
N_EXPERTS = 16

CUDA_RUN = os.environ.get("FF_GGML_CUDA_TESTS") == "1"
CUDA_SKIP = pytest.mark.skipif(
    not CUDA_RUN, reason="DECLARED SKIP: FF_GGML_CUDA_TESTS!=1 — the CUDA cells run on the "
                         "the-reference-workstation 3090 against the CUDA-enabled libffkggml (FF_KGGML_LIB)")

# todo-2-6 gap-fix (codex GATE-C M1): the VULKAN-required cells (V-c1 == the V-b1.2 set
# re-instantiated on RADV). Run on the-reference-workstation against the GGML_VULKAN libffkggml with
# FF_GGML_VULKAN_TESTS=1 and FF_GGML_VULKAN_DEVICE_ID pointing at the iGPU (the
# two-ICD registry-index finding: on the-reference-workstation Vulkan1 = the 8060S, Vulkan0 = the 3090).
VULKAN_RUN = os.environ.get("FF_GGML_VULKAN_TESTS") == "1"
VULKAN_DEVICE_ID = int(os.environ.get("FF_GGML_VULKAN_DEVICE_ID", "0"))
VULKAN_SKIP = pytest.mark.skipif(
    not VULKAN_RUN, reason="DECLARED SKIP: FF_GGML_VULKAN_TESTS!=1 — the Vulkan cells run "
                           "on the the-reference-workstation 8060S (RADV) against the GGML_VULKAN libffkggml")


def _shards_present() -> bool:
    return os.path.exists(os.path.join(SHARDS, f"model-layer-{LAYER}-expert-0.{QUANT_TAG}.gguf_ff"))


needs_shards = pytest.mark.skipif(
    not _shards_present(), reason=f"DECLARED SKIP: staged shards absent under {SHARDS}")


def _mm(dtype=torch.float32):
    return ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=512, activation_fn="silu",
        activation_dtype=dtype, quant_scheme=QUANT_TAG, n_experts_per_layer=256)


def _cfg(dtype=torch.float32, device_id=0, n=N_EXPERTS):
    hints = {"num_threads": 8}
    if device_id is not None:
        hints["device_id"] = device_id
    return BackendConfig(
        expert_shard_root=SHARDS,
        expert_assignment=[(LAYER, e) for e in range(n)],
        model_metadata=_mm(dtype), resource_hints=hints)


def _soa(n_tokens, k=8, n=N_EXPERTS, seed=0):
    g = torch.Generator().manual_seed(seed)
    tok = torch.repeat_interleave(torch.arange(n_tokens, dtype=torch.int32), k)
    eid = torch.tensor([(t + j) % n for t in range(n_tokens) for j in range(k)], dtype=torch.int32)
    w = torch.rand(n_tokens * k, generator=g, dtype=torch.float32) * 0.2 + 0.05
    act = torch.rand((n_tokens, 2048), generator=g, dtype=torch.float32) * 2 - 1
    return act, tok, eid, w


def _ragged_soa(seed=0):
    g = torch.Generator().manual_seed(seed)
    act = torch.rand((5, 2048), generator=g, dtype=torch.float32) * 2 - 1
    tok = torch.tensor([0, 1, 1, 1, 2, 2, 3, 3, 3], dtype=torch.int32)
    eid = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
    w = torch.rand(tok.numel(), generator=g, dtype=torch.float32) * 0.2 + 0.05
    return act, tok, eid, w


# =============================================================================
# V-b1.4 — vocabulary roll-call parity (lesson-38; device-independent, always run)
# =============================================================================

def test_registry_resolves_ggml_cuda():
    assert BACKENDS["ggml_cuda"] is GgmlCudaBackend
    assert BACKENDS["ggml_cpu"] is GgmlCpuBackend   # unchanged


# --- todo-2-6 leg (c): the ggml_vulkan sibling (V-c1 vocabulary cells) -------

def test_registry_resolves_ggml_vulkan():
    assert BACKENDS["ggml_vulkan"] is GgmlVulkanBackend


def test_swarm_ggml_vulkan_lane_with_device_id_validates():
    res = validate(_lane_swarm("ggml_vulkan", device_id=1))
    lane = res.swarm.boxes[0].nodes[1].lanes[0]
    assert lane.backend == "ggml_vulkan"
    assert lane.device_id == 1


def test_vulkan_device_string_derivation():
    # registry-index semantics (probed: Vulkan0=3090 via NVIDIA ICD, Vulkan1=8060S)
    assert GgmlVulkanBackend(_cfg(device_id=1))._device() == "Vulkan1"
    assert GgmlVulkanBackend(_cfg(device_id=None))._device() == "Vulkan0"


def test_vulkan_kind_in_describe_and_fp32_assert():
    b = GgmlVulkanBackend(_cfg())
    assert b.describe().backend_kind == "ggml_vulkan"
    b2 = GgmlVulkanBackend(_cfg(dtype=torch.bfloat16))
    with pytest.raises(BackendLoadError) as e:
        b2.load()
    assert "ggml_vulkan" in str(e.value)


# =============================================================================
# V-c1 — VULKAN-required cells on real RADV hardware (codex GATE-C M1;
# the V-b1.2 set re-instantiated per test-plan:170). Strix: FF_GGML_VULKAN_TESTS=1,
# FF_GGML_VULKAN_DEVICE_ID=1 (the 8060S), FF_KGGML_LIB=<GGML_VULKAN build .so>.
# =============================================================================

@VULKAN_SKIP
@needs_shards
def test_vulkan_load_describe_footprint():
    b = GgmlVulkanBackend(_cfg(device_id=VULKAN_DEVICE_ID))
    b.load()
    try:
        assert b.ready()
        d = b.describe()
        assert d.backend_kind == "ggml_vulkan"
        assert d.memory_footprint_bytes > 0          # == ffkggml_nbytes_resident (UMA)
        assert sorted(d.loaded_experts) == [(LAYER, e) for e in range(N_EXPERTS)]
    finally:
        b.shutdown()
    assert not b.ready()


@VULKAN_SKIP
@needs_shards
def test_vulkan_compute_parity_vs_cpu_envelope():
    """A THIRD arithmetic class (RADV quantized kernels vs CPU repack — the b-0/c-0
    calibration): distribution RECORDED, broad structural rails asserted — never
    byte-exact vs CPU (lesson-35 vocabulary)."""
    cpu = GgmlCpuBackend(_cfg())
    vk = GgmlVulkanBackend(_cfg(device_id=VULKAN_DEVICE_ID))
    cpu.load(); vk.load()
    try:
        for n_tokens in (1, 8):
            act, tok, eid, w = _soa(n_tokens, seed=42 + n_tokens)
            out_cpu = torch.empty((n_tokens, 2048), dtype=torch.float32)
            out_vk = torch.empty((n_tokens, 2048), dtype=torch.float32)
            cpu.compute(act, tok, eid, w, LAYER, out_cpu)
            vk.compute(act, tok, eid, w, LAYER, out_vk)
            diff = (out_cpu - out_vk).abs()
            rel = diff / out_cpu.abs().clamp_min(1e-30)
            cos = torch.nn.functional.cosine_similarity(
                out_cpu.flatten(), out_vk.flatten(), dim=0).item()
            print(f"[V-c1 RECORD] n_tokens={n_tokens} abs max={diff.max():.3e} "
                  f"rel p50={rel.median():.3e} p95={rel.quantile(0.95):.3e} "
                  f"max={rel.max():.3e} cosine={cos:.6f}")
            assert torch.isfinite(out_vk).all(), "non-finite Vulkan output"
            assert out_vk.abs().sum() > 0, "all-zero Vulkan output"
            assert cos > 0.99, f"cosine {cos} — beyond any plausible envelope (escalate)"
    finally:
        cpu.shutdown(); vk.shutdown()


@VULKAN_SKIP
@needs_shards
def test_vulkan_determinism_5x_byte_exact():
    """On-device repeat IS byte-exact-expected (engine==engine same-device); a failure
    is a FINDING (E-a2-class), never a tolerance bump."""
    vk = GgmlVulkanBackend(_cfg(device_id=VULKAN_DEVICE_ID))
    vk.load()
    try:
        act, tok, eid, w = _soa(4, seed=7)
        ref = torch.empty((4, 2048), dtype=torch.float32)
        vk.compute(act, tok, eid, w, LAYER, ref)
        for i in range(5):
            got = torch.empty((4, 2048), dtype=torch.float32)
            vk.compute(act, tok, eid, w, LAYER, got)
            assert torch.equal(got, ref), f"repeat {i+1} not byte-identical (FINDING)"
    finally:
        vk.shutdown()


@VULKAN_SKIP
@needs_shards
def test_vulkan_fail_fast_cells():
    """The D-148 (ggml_cpu handle lifecycle)/M-2 guard set on the Vulkan kind:
    compute-before-load, double-load, wrong dtype."""
    b = GgmlVulkanBackend(_cfg(device_id=VULKAN_DEVICE_ID))
    with pytest.raises(BackendComputeError):
        act, tok, eid, w = _soa(1)
        out = torch.empty((1, 2048), dtype=torch.float32)
        b.compute(act, tok, eid, w, LAYER, out)
    b.load()
    try:
        with pytest.raises(BackendLoadError):
            b.load()
        act, tok, eid, w = _soa(1)
        out = torch.empty((1, 2048), dtype=torch.float32)
        with pytest.raises(BackendComputeError):
            b.compute(act.double(), tok, eid, w, LAYER, out)
    finally:
        b.shutdown()


def _lane_swarm(backend, device_id=None):
    d = copy.deepcopy(base())
    lane = d["boxes"][0]["nodes"][1]["lanes"][0]
    lane["backend"] = backend
    if device_id is not None:
        lane["device_id"] = device_id
    return d


def test_swarm_ggml_cuda_lane_with_device_id_validates():
    res = validate(_lane_swarm("ggml_cuda", device_id=0))
    lane = res.swarm.boxes[0].nodes[1].lanes[0]
    assert lane.backend == "ggml_cuda"
    assert lane.device_id == 0


def test_swarm_device_id_still_rejected_on_cpu_kinds():
    # the D-121 (device_id un-reserved lift) lift is GPU-kind-only: ggml_cpu + pytorch_cpu keep the reserved-reject.
    for cpu_kind in ("ggml_cpu", "pytorch_cpu"):
        with pytest.raises(SwarmValidationError) as ei:
            validate(_lane_swarm(cpu_kind, device_id=0))
        assert any(i.code == E_RESERVED and "device_id" in i.message for i in ei.value.issues), cpu_kind


def test_swarm_unknown_kind_stays_fail_closed():
    # fail-closed regression: an unknown kind is still E_BACKEND_UNKNOWN (never accepted).
    with pytest.raises(SwarmValidationError) as ei:
        validate(_lane_swarm("ggml_rocm"))
    assert any(i.code == E_BACKEND_UNKNOWN for i in ei.value.issues)


def test_builder_98_round_trips_ggml_cuda():
    from ff.builder.validate import _validate_lane_runners, BuilderValidationError

    box_lanes = {"boxA": {"lane0"}}
    lane_backends = {"lane0": "ggml_cuda"}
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

    _validate_lane_runners(body("ggml_cuda"), "boxA", box_lanes, 8, {1}, mm, lane_backends, {})
    with pytest.raises(BuilderValidationError):
        _validate_lane_runners(body("ggml_cpu"), "boxA", box_lanes, 8, {1}, mm, lane_backends, {})


# =============================================================================
# V-b1.2 — backend contract (device-independent cells)
# =============================================================================

def test_import_safe_and_kind():
    b = GgmlCudaBackend(_cfg())     # construction never dlopens / touches CUDA
    assert not b.ready()
    assert b.describe().backend_kind == "ggml_cuda"


def test_device_string_derivation():
    assert GgmlCudaBackend(_cfg(device_id=0))._device() == "CUDA0"
    assert GgmlCudaBackend(_cfg(device_id=1))._device() == "CUDA1"
    assert GgmlCudaBackend(_cfg(device_id=None))._device() == "CUDA0"   # default 0


def test_device_override_env(monkeypatch):
    # D-255 (kcache device override): FF_KCACHE_DEVICE wins verbatim (the cpu-arm
    # capacity-tier surface); unset/empty falls back to the D-121 (swarm registration lift) derivation exactly.
    monkeypatch.setenv("FF_KCACHE_DEVICE", "CPU")
    assert GgmlCudaBackend(_cfg(device_id=0))._device() == "CPU"
    monkeypatch.setenv("FF_KCACHE_DEVICE", "")
    assert GgmlCudaBackend(_cfg(device_id=1))._device() == "CUDA1"
    monkeypatch.delenv("FF_KCACHE_DEVICE")
    assert GgmlCudaBackend(_cfg(device_id=None))._device() == "CUDA0"


def test_fp32_lane_assertion_inherited():
    b = GgmlCudaBackend(_cfg(dtype=torch.bfloat16))
    with pytest.raises(BackendLoadError) as e:
        b.load()
    assert "fp32" in str(e.value) and "ggml_cuda" in str(e.value)


@needs_shards
def test_unknown_device_fails_structurally():
    """CUDA7 is not registered anywhere we run — the registry resolver must fail the load
    NAMING the device and the registered list (D-b1 fail-fast; works on the CPU-only dev
    facade too, which is the point: no silent fallback of any kind)."""
    b = GgmlCudaBackend(_cfg(device_id=7))
    with pytest.raises(BackendLoadError) as e:
        b.load()
    msg = str(e.value)
    assert "CUDA7" in msg and ("registry" in msg or "_dev ABI" in msg)


# =============================================================================
# V-b1.2 — CUDA-required cells (the-reference-workstation 3090; FF_GGML_CUDA_TESTS=1 + FF_KGGML_LIB)
# =============================================================================

@CUDA_SKIP
@needs_shards
def test_cuda_load_describe_footprint():
    b = GgmlCudaBackend(_cfg())
    b.load()
    try:
        assert b.ready()
        d = b.describe()
        assert d.backend_kind == "ggml_cuda"
        assert d.memory_footprint_bytes > 0            # == ffkggml_nbytes_resident (VRAM)
        assert sorted(d.loaded_experts) == [(LAYER, e) for e in range(N_EXPERTS)]
    finally:
        b.shutdown()
    assert not b.ready()


@CUDA_SKIP
@needs_shards
def test_cuda_compute_parity_vs_cpu_envelope():
    """E-b4: NEW arithmetic class (CUDA quantized kernels vs CPU repack kernels). The
    distribution is RECORDED (stdout, committed evidence); asserted rails are broad and
    structural — explicitly NOT byte-exact, NOT the Leg-6 fp32 prior."""
    cpu = GgmlCpuBackend(_cfg())
    cu = GgmlCudaBackend(_cfg())
    cpu.load(); cu.load()
    try:
        for n_tokens in (1, 8):
            act, tok, eid, w = _soa(n_tokens, seed=42 + n_tokens)
            out_cpu = torch.empty((n_tokens, 2048), dtype=torch.float32)
            out_cu = torch.empty((n_tokens, 2048), dtype=torch.float32)
            cpu.compute(act, tok, eid, w, LAYER, out_cpu)
            cu.compute(act, tok, eid, w, LAYER, out_cu)
            diff = (out_cpu - out_cu).abs()
            rel = diff / out_cpu.abs().clamp_min(1e-30)
            cos = torch.nn.functional.cosine_similarity(
                out_cpu.flatten(), out_cu.flatten(), dim=0).item()
            print(f"[E-b4 RECORD] n_tokens={n_tokens} abs max={diff.max():.3e} "
                  f"rel p50={rel.median():.3e} p95={rel.quantile(0.95):.3e} "
                  f"max={rel.max():.3e} cosine={cos:.6f}")
            assert torch.isfinite(out_cu).all(), "non-finite CUDA output"
            assert out_cu.abs().sum() > 0, "all-zero CUDA output"
            assert cos > 0.99, f"cosine {cos} — beyond any plausible envelope (escalate E-b4)"
    finally:
        cpu.shutdown(); cu.shutdown()


@CUDA_SKIP
@needs_shards
def test_cuda_determinism_5x_byte_exact():
    """On-device repeat IS byte-exact-expected (engine==engine same-device). A failure is
    a FINDING -> escalate (E-a2-class), never a tolerance bump."""
    cu = GgmlCudaBackend(_cfg())
    cu.load()
    try:
        act, tok, eid, w = _soa(4, seed=7)
        ref = torch.empty((4, 2048), dtype=torch.float32)
        cu.compute(act, tok, eid, w, LAYER, ref)
        for i in range(5):
            got = torch.empty((4, 2048), dtype=torch.float32)
            cu.compute(act, tok, eid, w, LAYER, got)
            assert torch.equal(got, ref), f"repeat {i+1} not byte-identical (E-a2 FINDING)"
    finally:
        cu.shutdown()


@CUDA_SKIP
@needs_shards
def test_cuda_ragged_matches_exact_one_token_calls_default_and_forced_reuse(monkeypatch):
    for name in list(os.environ):
        if name.startswith("FF_KCACHE"):
            monkeypatch.delenv(name, raising=False)
    cu = GgmlCudaBackend(_cfg())
    cu.load()
    try:
        act, tok, eid, w = _ragged_soa(seed=239)
        for forced in (False, True):
            if forced:
                monkeypatch.setenv("FF_KGGML_FORCE_REUSE", "1")
            else:
                monkeypatch.delenv("FF_KGGML_FORCE_REUSE", raising=False)
            one_token = torch.zeros((5, 2048), dtype=torch.float32)
            for token in range(5):
                mask = torch.nonzero(tok == token, as_tuple=False).flatten()
                if mask.numel() == 0:
                    continue
                local_out = torch.empty((1, 2048), dtype=torch.float32)
                cu.compute(act[token:token + 1], torch.zeros(mask.numel(), dtype=torch.int32),
                           eid.index_select(0, mask), w.index_select(0, mask), LAYER, local_out)
                one_token[token].copy_(local_out[0])
            assert one_token[4].view(torch.uint8).count_nonzero() == 0
            repeated = None
            for repetition in range(5):
                got = torch.empty((5, 2048), dtype=torch.float32)
                cu.compute(act, tok, eid, w, LAYER, got)
                assert torch.allclose(got, one_token, rtol=1e-5, atol=1e-9), (
                    f"CUDA ragged {'reuse' if forced else 'mirror'} repetition {repetition + 1} "
                    "exceeds the measured same-device graph-shape envelope")
                if repeated is None:
                    repeated = got.clone()
                else:
                    assert torch.equal(got, repeated), "same-shape CUDA ragged repeats are not byte exact"
                assert got[4].view(torch.uint8).count_nonzero() == 0
    finally:
        cu.shutdown()


@CUDA_SKIP
@needs_shards
def test_cuda_fail_fast_cells():
    """The D-148 (ggml_cpu handle lifecycle)/M-2 guard set inherited: double-load, compute-before-load, bad dtype."""
    b = GgmlCudaBackend(_cfg())
    with pytest.raises(BackendComputeError):
        act, tok, eid, w = _soa(1)
        out = torch.empty((1, 2048), dtype=torch.float32)
        b.compute(act, tok, eid, w, LAYER, out)      # compute before load
    b.load()
    try:
        with pytest.raises(BackendLoadError):
            b.load()                                  # double-load
        act, tok, eid, w = _soa(1)
        out = torch.empty((1, 2048), dtype=torch.float32)
        with pytest.raises(BackendComputeError):
            b.compute(act.double(), tok, eid, w, LAYER, out)   # wrong dtype
    finally:
        b.shutdown()
