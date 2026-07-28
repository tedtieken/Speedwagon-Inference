"""U-BACKEND (todo-2-15, test-plan §U) — GgmlCpuBackend contract conformance.

Real-artifact test (the T23 tier convention): the load/compute legs need the staged Q4
expert shards and the built libffkggml facade; they SKIP when either is absent. The
import-safety + fp32-assertion legs need neither and always run.
"""
from __future__ import annotations

import os

import pytest
import torch

from ff_backends import GgmlCpuBackend
from ff_backends.base import (
    BackendComputeError,
    BackendConfig,
    BackendLoadError,
    ModelMetadata,
)

SHARDS = os.environ.get("FF_T23_SHARDS", "/path/to/scratch/splits/gate21/shards")
LAYER = 10
N_EXPERTS = 16


def _shards_present() -> bool:
    return os.path.exists(os.path.join(SHARDS, f"model-layer-{LAYER}-expert-0.q4_k_m.gguf_ff"))


needs_shards = pytest.mark.skipif(
    not _shards_present(), reason=f"staged Q4 shards absent under {SHARDS} (real-artifact test)")


def _mm(dtype=torch.float32):
    return ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=512, activation_fn="silu",
        activation_dtype=dtype, quant_scheme="q4_k_m", n_experts_per_layer=256)


def _cfg(dtype=torch.float32, root=SHARDS, n=N_EXPERTS):
    return BackendConfig(
        expert_shard_root=root,
        expert_assignment=[(LAYER, e) for e in range(n)],
        model_metadata=_mm(dtype), resource_hints={"num_threads": 8})


def _soa(n_tokens, k=8, n=N_EXPERTS):
    tok = torch.repeat_interleave(torch.arange(n_tokens, dtype=torch.int32), k)
    eid = torch.tensor([(t + j) % n for t in range(n_tokens) for j in range(k)], dtype=torch.int32)
    w = torch.tensor([0.05 + 0.1 * j + 0.01 * t for t in range(n_tokens) for j in range(k)],
                     dtype=torch.float32)
    act = torch.rand((n_tokens, 2048), dtype=torch.float32) * 2 - 1
    return act, tok, eid, w


# --- import-safety + fp32 assertion (no shards / no .so needed) --------------

def test_import_does_not_dlopen():
    """Importing ff_backends and constructing GgmlCpuBackend must not dlopen libffkggml
    (mirrors the pytorch_cuda torch-only-at-import leg) — a box without the .so still imports.
    """
    import ff_backends.ggml_cpu as g
    b = GgmlCpuBackend(_cfg())          # construction only
    assert not b.ready()
    # constructing did not force the module-level CDLL cache to populate.
    # (If a prior test in this process loaded it, that is fine — we only assert construction
    #  itself does not require it: no exception was raised above without the lib.)
    assert b.describe().backend_kind == "ggml_cpu"


def test_fp32_lane_assertion():
    b = GgmlCpuBackend(_cfg(dtype=torch.bfloat16))
    with pytest.raises(BackendLoadError) as e:
        b.load()
    assert "fp32" in str(e.value)


# --- load / describe / compute (need shards + facade) -----------------------

@needs_shards
def test_load_and_describe():
    b = GgmlCpuBackend(_cfg())
    b.load()
    assert b.ready()
    d = b.describe()
    assert d.backend_kind == "ggml_cpu"
    assert d.supported_quant_schemes == ["none"]
    assert d.loaded_experts == sorted((LAYER, e) for e in range(N_EXPERTS))
    assert d.memory_footprint_bytes == N_EXPERTS * (589824 + 589824 + 860160)
    b.shutdown()
    assert not b.ready()


@needs_shards
def test_activation_crosscheck_mismatch_raises():
    """P-GGL-1 (todo-2-4): the gate21 shards are silu; a swarm ModelMetadata declaring
    gelu is a config error caught fail-fast at load (BackendLoadError naming both), the
    same pattern as the hidden cross-check. Uses ffkggml_activation_fn."""
    mm = ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=512, activation_fn="gelu",
        activation_dtype=torch.float32, quant_scheme="q4_k_m", n_experts_per_layer=256)
    cfg = BackendConfig(
        expert_shard_root=SHARDS, expert_assignment=[(LAYER, e) for e in range(N_EXPERTS)],
        model_metadata=mm, resource_hints={"num_threads": 8})
    b = GgmlCpuBackend(cfg)
    with pytest.raises(BackendLoadError) as e:
        b.load()
    msg = str(e.value)
    assert "activation_fn mismatch" in msg
    assert "gelu" in msg and "silu" in msg          # names both (swarm want + artifact got)
    assert not b.ready()


@needs_shards
def test_activation_crosscheck_silu_matches():
    """P-GGL-1 positive control: the silu swarm meta matches the silu artifact -> load OK
    (the cross-check does not spuriously reject the incumbent path)."""
    b = GgmlCpuBackend(_cfg())
    b.load()
    assert b.ready()
    b.shutdown()


DS2_SHARDS = "/path/to/scratch/splits/DS2/out"
needs_ds2 = pytest.mark.skipif(
    not os.path.exists(os.path.join(DS2_SHARDS, "model-layer-1-expert-0.q4_k_m.gguf_ff")),
    reason=f"staged DS2 split absent under {DS2_SHARDS} (real-artifact test)")


@needs_ds2
def test_ds2_loads_under_product_repack_default():
    """issue-4 pin (todo-2-4 gap-fix-1 par.2 / review-1 A-2): the product path (repack=1, the
    only shipped configuration) must NOT crash on DS2's Q8_0 down experts. Pre-fix, kggml's
    type-only repack allowlist forced Q8_0 into the repack buffer where x86 ggml has no kernel
    -> null-deref SEGFAULT. Post-fix the (type, ISA, ne1) probe leaves Q8_0 plain (matching the
    head) and the load succeeds. One layer x 8 experts keeps the leg fast (~50 MB)."""
    mm = ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=1408, activation_fn="silu",
        activation_dtype=torch.float32, quant_scheme="q4_k_m", n_experts_per_layer=64)
    cfg = BackendConfig(
        expert_shard_root=DS2_SHARDS, expert_assignment=[(1, e) for e in range(8)],
        model_metadata=mm, resource_hints={"num_threads": 4})
    b = GgmlCpuBackend(cfg)
    b.load()          # pre-fix: SIGSEGV here (repack=1 hardcoded in load())
    assert b.ready()
    d = b.describe()
    assert d.loaded_experts == [(1, e) for e in range(8)]
    # And a compute survives (fp32 out, 1 token x top-6 assignment shape).
    act = torch.rand((1, 2048), dtype=torch.float32) * 2 - 1
    tok = torch.zeros(6, dtype=torch.int32)
    eid = torch.arange(6, dtype=torch.int32)
    w = torch.full((6,), 1.0 / 6, dtype=torch.float32)
    out = torch.zeros((1, 2048), dtype=torch.float32)
    b.compute(act, tok, eid, w, 1, out)
    assert bool(torch.all(torch.isfinite(out))) and bool(torch.any(out != 0))
    b.shutdown()


@needs_shards
def test_compute_writes_into_caller_owned_out_no_alloc():
    b = GgmlCpuBackend(_cfg())
    b.load()
    act, tok, eid, w = _soa(3)
    out = torch.zeros((3, 2048), dtype=torch.float32)
    out_id = id(out)
    out_ptr = out.data_ptr()
    ret = b.compute(act, tok, eid, w, LAYER, out)
    assert ret is None                          # writes in place, returns nothing
    assert id(out) == out_id and out.data_ptr() == out_ptr   # same object, no realloc
    assert bool(torch.any(out != 0))            # something was written
    assert bool(torch.all(torch.isfinite(out)))
    b.shutdown()


@needs_shards
def test_compute_deterministic():
    b = GgmlCpuBackend(_cfg())
    b.load()
    act, tok, eid, w = _soa(2)
    o1 = torch.zeros((2, 2048), dtype=torch.float32)
    o2 = torch.zeros((2, 2048), dtype=torch.float32)
    b.compute(act, tok, eid, w, LAYER, o1)
    b.compute(act, tok, eid, w, LAYER, o2)
    assert torch.equal(o1, o2)                  # bit-identical run-to-run
    b.shutdown()


@needs_shards
def test_load_missing_shard_raises():
    b = GgmlCpuBackend(_cfg(root="/nonexistent/shard/root"))
    with pytest.raises(BackendLoadError):
        b.load()


@needs_shards
def test_compute_structural_violation_raises():
    b = GgmlCpuBackend(_cfg())
    b.load()
    # absent expert slot: id 999 not resident -> facade nonzero -> BackendComputeError.
    act = torch.rand((2, 2048), dtype=torch.float32)
    tok = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    eid = torch.tensor([0, 999, 2, 3], dtype=torch.int32)
    w = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    out = torch.zeros((2, 2048), dtype=torch.float32)
    with pytest.raises(BackendComputeError):
        b.compute(act, tok, eid, w, LAYER, out)
    b.shutdown()


@needs_shards
def test_compute_abi_boundary_guards():
    """codex-review-1 MATERIAL-2: wrong device/dtype/shape at the raw-pointer FFI boundary
    must be a CLEAN BackendComputeError, never a type-punned read/corruption or crash."""
    b = GgmlCpuBackend(_cfg())
    b.load()
    act, tok, eid, w = _soa(2)
    out = torch.zeros((2, 2048), dtype=torch.float32)

    # wrong activation dtype (fp64) -> clean rejection
    with pytest.raises(BackendComputeError, match="activation"):
        b.compute(act.to(torch.float64), tok, eid, w, LAYER, out)
    # wrong id dtype (int64 — what a naive caller produces) -> clean rejection
    with pytest.raises(BackendComputeError, match="token_idx"):
        b.compute(act, tok.to(torch.int64), eid, w, LAYER, out)
    with pytest.raises(BackendComputeError, match="expert_indices"):
        b.compute(act, tok, eid.to(torch.int64), w, LAYER, out)
    # wrong weights / out dtype
    with pytest.raises(BackendComputeError, match="expert_weights"):
        b.compute(act, tok, eid, w.to(torch.float16), LAYER, out)
    with pytest.raises(BackendComputeError, match="out"):
        b.compute(act, tok, eid, w, LAYER, out.to(torch.float16))
    # wrong activation shape (rows != n_tokens)
    with pytest.raises(BackendComputeError, match="activation shape"):
        b.compute(torch.rand((3, 2048), dtype=torch.float32), tok, eid, w, LAYER, out)
    # wrong out hidden width vs configured hidden
    with pytest.raises(BackendComputeError, match="hidden"):
        b.compute(torch.rand((2, 1024), dtype=torch.float32), tok, eid, w, LAYER,
                  torch.zeros((2, 1024), dtype=torch.float32))
    # SoA length mismatch
    with pytest.raises(BackendComputeError, match="length mismatch"):
        b.compute(act, tok, eid[:-1], w, LAYER, out)
    # non-contiguous input -> REJECTED, not copied (the zero-alloc contract)
    act_nc = torch.rand((2, 4096), dtype=torch.float32)[:, ::2]
    assert not act_nc.is_contiguous()
    with pytest.raises(BackendComputeError, match="contiguous"):
        b.compute(act_nc, tok, eid, w, LAYER, out)
    # wrong dimensionality
    with pytest.raises(BackendComputeError, match="2-D"):
        b.compute(act.flatten(), tok, eid, w, LAYER, out)

    # positive control: a well-formed call still succeeds (guards aren't overtight)
    b.compute(act, tok, eid, w, LAYER, out)
    assert bool(torch.any(out != 0))
    b.shutdown()


@needs_shards
def test_double_load_raises():
    """codex-review-1 MINOR-1 / D-148 (ggml_cpu handle lifecycle): load() on an already-
    loaded backend is a clean BackendLoadError (never a silent native-handle leak/replace);
    load-after-shutdown is legal."""
    b = GgmlCpuBackend(_cfg())
    b.load()
    with pytest.raises(BackendLoadError, match="double-load"):
        b.load()
    assert b.ready()          # first load intact after the rejected second load
    b.shutdown()
    assert not b.ready()
    b.load()                  # load-after-shutdown is legal
    assert b.ready()
    b.shutdown()
