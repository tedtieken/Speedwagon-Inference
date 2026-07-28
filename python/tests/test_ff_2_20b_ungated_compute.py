"""todo-2-20b: the deployed ggml_cpu worker executes UNGATED relu² — compute side.

The ff::kggml mirror (kggml.cpp compute_request) and the deployed ggml_cpu backend run
the ungated relu² path op-for-op with the fork's LLM_FFN_RELU_SQR branch
(llama-graph.cpp:2160-2166): up mul_mat_id -> relu -> sqr -> down mul_mat_id -> routing-
weight multiply. NO gate matmul, NO bias. This module proves the deployed worker:

  * LOADS ungated (2-tensor {ffn_up, ffn_down}) shards with activation_fn=relu_sqr and
    reports the shard-derived ffn_layout=ungated in describe();
  * COMPUTES relu² — the output matches a numpy relu² reference (the up projection is
    relu'd then SQUARED, no gate) and is finite + deterministic;
  * REJECTS a malformed ungated shard that smuggles a gate tensor (abort-if-gated);
  * REJECTS a layout↔activation contradiction (ungated shard declaring silu).

Real-artifact tier: needs the built libffkggml facade; SKIPs when absent.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from ff_backends import GgmlCpuBackend
from ff_backends.base import BackendConfig, BackendLoadError, ModelMetadata

from synthetic_shards import write_expert_shard, write_lane_shards

_LIB = os.environ.get("FF_KGGML_LIB",
                      "/path/to/speedwagon/cpp/ff_llama.cpp/build-ff-on/bin/libffkggml.so")
needs_lib = pytest.mark.skipif(not os.path.exists(_LIB),
                               reason=f"libffkggml facade absent ({_LIB})")

LAYER, HID, INT, NEXP = 5, 8, 16, 6


def _mm(activation="relu_sqr", dtype=torch.float32):
    return ModelMetadata(
        hidden_size=HID, ffn_intermediate_size=INT, activation_fn=activation,
        activation_dtype=dtype, quant_scheme="f16", n_experts_per_layer=NEXP)


def _cfg(root, activation="relu_sqr", experts=range(NEXP)):
    return BackendConfig(
        expert_shard_root=root, expert_assignment=[(LAYER, e) for e in experts],
        model_metadata=_mm(activation), resource_hints={"num_threads": 2},
        expert_backend_lib=_LIB) if "expert_backend_lib" in BackendConfig.__dataclass_fields__ \
        else BackendConfig(
        expert_shard_root=root, expert_assignment=[(LAYER, e) for e in experts],
        model_metadata=_mm(activation), resource_hints={"num_threads": 2})


def _ungated_shards(tmp_path, activation="relu_sqr"):
    return write_lane_shards(
        str(tmp_path), [(LAYER, e) for e in range(NEXP)], hidden=HID, inter=INT,
        quant="f16", ungated=True, activation_fn=activation, orientation="transposed")


@needs_lib
def test_ungated_loads_and_describes(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_KGGML_LIB", _LIB)
    _ungated_shards(tmp_path)
    b = GgmlCpuBackend(_cfg(str(tmp_path)))
    b.load()
    assert b.ready()
    d = b.describe()
    # shard-derived per-layer layout is ungated (D-214 (ungated relu² enabler)), not a config echo.
    assert d.ffn_layout_by_layer == {LAYER: "ungated"}
    b.shutdown()


@needs_lib
def test_ungated_compute_matches_relu_sqr_reference(tmp_path, monkeypatch):
    """The deployed worker computes relu(up·x)²·down (no gate). Compare to a numpy relu²
    reference built from the SAME F16-stored weights; assert it matches relu² AND is
    distinguishable from a silu-gate-free reference (proves the SQUARE, not a bare relu)."""
    monkeypatch.setenv("FF_KGGML_LIB", _LIB)
    shards = _ungated_shards(tmp_path)
    b = GgmlCpuBackend(_cfg(str(tmp_path)))
    b.load()

    n_tokens, k = 2, 3
    rng = np.random.default_rng(7)
    act = torch.tensor(rng.standard_normal((n_tokens, HID)).astype(np.float32))
    tok = torch.tensor([t for t in range(n_tokens) for _ in range(k)], dtype=torch.int32)
    eid = torch.tensor([(t + j) % NEXP for t in range(n_tokens) for j in range(k)],
                       dtype=torch.int32)
    wt = torch.tensor([0.2 + 0.1 * j + 0.05 * t for t in range(n_tokens) for j in range(k)],
                      dtype=torch.float32)
    out = torch.zeros((n_tokens, HID), dtype=torch.float32)
    b.compute(act, tok, eid, wt, LAYER, out)
    o = out.numpy()
    assert np.all(np.isfinite(o)) and np.any(o != 0)

    # numpy relu² reference from the F16-stored weights: up [hidden,inter], down [inter,hidden].
    a = act.numpy()
    ref = np.zeros((n_tokens, HID), dtype=np.float64)
    ref_silu = np.zeros((n_tokens, HID), dtype=np.float64)
    for i, (t, e, w) in enumerate(zip(tok.tolist(), eid.tolist(), wt.tolist())):
        up = shards[(LAYER, e)].up.astype(np.float64)      # [hidden, inter]
        dn = shards[(LAYER, e)].down.astype(np.float64)    # [inter, hidden]
        proj = a[t].astype(np.float64) @ up                # [inter]
        ref[t]      += w * ((np.maximum(proj, 0.0) ** 2) @ dn)
        # a WRONG reference (bare relu, no square) — the output must NOT match this.
        ref_silu[t] += w * (np.maximum(proj, 0.0) @ dn)

    # relu² match (F16 weights, f32 accumulation): tight relative agreement.
    assert np.allclose(o, ref, rtol=2e-3, atol=2e-3), \
        f"ungated output != relu² reference (max abs diff {np.max(np.abs(o - ref)):.3e})"
    # discrimination: the SQUARE matters — a bare-relu reference is materially different.
    assert not np.allclose(o, ref_silu, rtol=1e-2, atol=1e-2), \
        "output indistinguishable from a bare-relu (no-square) reference — square not applied"
    b.shutdown()


@needs_lib
def test_ungated_compute_deterministic(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_KGGML_LIB", _LIB)
    _ungated_shards(tmp_path)
    b = GgmlCpuBackend(_cfg(str(tmp_path)))
    b.load()
    act = torch.rand((2, HID), dtype=torch.float32) * 2 - 1
    tok = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    eid = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    w = torch.full((4,), 0.25, dtype=torch.float32)
    o1 = torch.zeros((2, HID), dtype=torch.float32)
    o2 = torch.zeros((2, HID), dtype=torch.float32)
    b.compute(act, tok, eid, w, LAYER, o1)
    b.compute(act, tok, eid, w, LAYER, o2)
    assert torch.equal(o1, o2)
    b.shutdown()


@needs_lib
def test_ungated_shard_with_gate_rejected(tmp_path, monkeypatch):
    """A malformed ungated shard smuggling a gate tensor is rejected at load (the exact-
    inventory guard for ungated is {ffn_up, ffn_down} only — abort-if-gated)."""
    monkeypatch.setenv("FF_KGGML_LIB", _LIB)
    for e in range(NEXP):
        write_expert_shard(str(tmp_path), layer=LAYER, expert=e, hidden=HID, inter=INT,
                           quant="f16", ungated=True, activation_fn="relu_sqr",
                           extra_weight_tensors=["ffn_gate"], seed=e)
    b = GgmlCpuBackend(_cfg(str(tmp_path)))
    with pytest.raises(BackendLoadError):
        b.load()


@needs_lib
def test_ungated_layout_activation_mismatch_rejected(tmp_path, monkeypatch):
    """An ungated shard declaring activation_fn=silu contradicts the layout (ungated ⟺
    relu²); the loader refuses it (abort-if-gated / layout↔activation agreement)."""
    monkeypatch.setenv("FF_KGGML_LIB", _LIB)
    for e in range(NEXP):
        write_expert_shard(str(tmp_path), layer=LAYER, expert=e, hidden=HID, inter=INT,
                           quant="f16", ungated=True, activation_fn="silu", seed=e)
    # the swarm meta must match the (lying) shard activation to reach the layout check.
    b = GgmlCpuBackend(_cfg(str(tmp_path), activation="silu"))
    with pytest.raises(BackendLoadError):
        b.load()
