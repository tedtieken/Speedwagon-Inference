"""todo-2-20-core: single-authority activation registry (expert_backend v0v5 §2) +
FFN-layout vocabulary representability (ff-split v0v9 §3.2).

Covers the pieces the classifier does NOT reach from a source in 2-20-core:
  * swarm.yaml activation_fn as a closed enum citing the registry (relu_sqr /
    swiglu_oai now accepted; a bogus token rejected).
  * relu2 -> relu_sqr explicit source-spelling mapping.
  * ffn_layout_by_layer swarm metadata validation (keys == moe_layers, values in
    the vocabulary, activation/layout combination matrix).
  * gated_fused / ungated shard REPRESENTABILITY: the writer emits the right tensor
    set + ffn_layout key and a reader recovers it — compute stays 2-20a/b/c.
"""

from __future__ import annotations


import numpy as np
import pytest
from types import SimpleNamespace

from gguf.constants import GGMLQuantizationType

import ff_swarm
from ff_swarm.activation import (ACTIVATION_REGISTRY, activation_layout_compatible,
                                 normalize_activation)
from ff.split import FFSplitError
from ff.split.classify import (Classification, RoutedGroup, LAYOUT_GATED_FUSED,
                               LAYOUT_UNGATED, logical_projection_count, weight_order)
from ff.split.gguf_io import read_kvs, read_tensor_infos
from ff.split.writers import WriteContext, write_shard

from _split_helpers import build_gguf, intercept_swarm, minimal_metadata


# -- activation registry (single-authority) -----------------------------------


def test_registry_tokens_exact():
    # situ (SI-059): K3/kimi-linear gate activation vocabulary token. Now serve-computable —
    # the fork's ff_build_moe_ffn composes SiTU via LLM_FFN_SITU (D-SI-059-1). Extends §2 by one.
    assert ACTIVATION_REGISTRY == ("silu", "gelu", "relu", "relu_sqr", "swiglu_oai", "situ")


def test_situ_combination_matrix_gated_separate_only():
    # SI-059: K3 experts are the SwiGLU MLP with SiTU as the gate — separate gate/up/down,
    # not fused-allowlisted => gated_separate only (like swiglu_oai).
    assert activation_layout_compatible("situ", "gated_separate")
    assert not activation_layout_compatible("situ", "gated_fused")
    assert not activation_layout_compatible("situ", "ungated")
    assert normalize_activation("situ") == "situ"


def test_relu2_maps_to_relu_sqr():
    assert normalize_activation("relu2") == "relu_sqr"
    assert normalize_activation("silu") == "silu"
    with pytest.raises(ValueError):
        normalize_activation("gaussian_moonbeam")


def test_combination_matrix():
    assert activation_layout_compatible("relu_sqr", "ungated")
    assert not activation_layout_compatible("relu_sqr", "gated_separate")
    assert activation_layout_compatible("swiglu_oai", "gated_separate")
    assert not activation_layout_compatible("swiglu_oai", "ungated")


def test_combination_matrix_gated_trio_admits_fused_FLIPPED():
    """FLIPPED in 2-20c (was: separate-only, SI-033 pin). The gated split family
    (silu/gelu/relu — swiglu/geglu/reglu, whose matmul output splits into gate/up views)
    now admits BOTH gated_separate AND gated_fused. This is the minimal honest workaround
    for the SI-033 spec conflict (expert_backend v0v5 §2 line 206 vs ff-split v9 §7's fused
    allowlist, which lists only gated silu/gelu archs) — 2-20c wires the fused compute so the
    matrix must admit it; the arch-level fused allowlist (classify.FUSED_ARCH_ALLOWLIST) is
    the orthogonal second gate. See SPEC_ISSUES.md SI-033 / D-218 (fused ffn_gate_up enabler).
    swiglu_oai stays separate-only (no swiglu_oai arch is fused-allowlisted); relu_sqr stays
    ungated-only."""
    for act in ("silu", "gelu", "relu"):
        assert activation_layout_compatible(act, "gated_separate"), act
        assert activation_layout_compatible(act, "gated_fused"), act
    # the two orthogonal restrictions still hold:
    assert not activation_layout_compatible("swiglu_oai", "gated_fused")
    assert not activation_layout_compatible("relu_sqr", "gated_fused")


# -- swarm.yaml activation_fn closed enum + ffn_layout_by_layer ----------------


def _base_swarm(tmp_path, *, activation="silu", flbl=None):
    src = build_gguf(tmp_path / "s.gguf", arch="qwen3moe", n_layers=3, n_experts=4)
    head = tmp_path / "h.gguf_ff"
    out = tmp_path / "o"; out.mkdir(exist_ok=True)
    meta = minimal_metadata(n_layers=3, n_experts=4, moe_layers=[0, 1, 2])
    meta["activation_fn"] = activation
    if flbl is not None:
        meta["ffn_layout_by_layer"] = flbl
    return intercept_swarm(src, head, out, meta=meta, intercept_layers=[0, 1, 2])


@pytest.mark.parametrize("act", ["silu", "gelu", "relu", "relu_sqr", "swiglu_oai"])
def test_swarm_accepts_registry_activation(act, tmp_path):
    d = _base_swarm(tmp_path, activation=act)
    ff_swarm.validate(d)   # no raise


def test_swarm_rejects_unknown_activation(tmp_path):
    d = _base_swarm(tmp_path, activation="bogus_fn")
    with pytest.raises(ff_swarm.SwarmValidationError) as ei:
        ff_swarm.validate(d)
    assert any("activation_fn" in i.path for i in ei.value.issues)


def test_swarm_ffn_layout_by_layer_valid(tmp_path):
    flbl = {0: "gated_separate", 1: "gated_separate", 2: "gated_separate"}
    ff_swarm.validate(_base_swarm(tmp_path, flbl=flbl))   # no raise


def test_swarm_ffn_layout_by_layer_wrong_keys(tmp_path):
    flbl = {0: "gated_separate", 1: "gated_separate"}      # missing layer 2
    with pytest.raises(ff_swarm.SwarmValidationError) as ei:
        ff_swarm.validate(_base_swarm(tmp_path, flbl=flbl))
    assert any("ffn_layout_by_layer" in i.path for i in ei.value.issues)


def test_swarm_ffn_layout_by_layer_bad_value(tmp_path):
    flbl = {0: "gated_separate", 1: "sideways", 2: "gated_separate"}
    with pytest.raises(ff_swarm.SwarmValidationError) as ei:
        ff_swarm.validate(_base_swarm(tmp_path, flbl=flbl))
    assert any("ffn_layout_by_layer" in i.path for i in ei.value.issues)


def test_swarm_ffn_layout_activation_incompatible(tmp_path):
    # silu + ungated is not an admitted combination (expert_backend combination matrix).
    flbl = {0: "ungated", 1: "gated_separate", 2: "gated_separate"}
    with pytest.raises(ff_swarm.SwarmValidationError) as ei:
        ff_swarm.validate(_base_swarm(tmp_path, activation="silu", flbl=flbl))
    assert any("combination matrix" in i.message for i in ei.value.issues)


# -- gated_fused / ungated shard representability (writer + reader) ------------


def _fake_group(comp, ne0, ne1, n_experts, seed):
    """A Pattern-A RoutedGroup of synthetic per-expert f16 tensors."""
    rng = np.random.default_rng(seed)
    per = {}
    for e in range(n_experts):
        arr = (rng.standard_normal((ne1, ne0)) * 0.02).astype(np.float16)
        per[e] = SimpleNamespace(data=arr, tensor_type=GGMLQuantizationType.F16)
    return RoutedGroup(comp, "A", per_expert=per)


def _synthetic_classification(layout, hidden=32, n_ff=32, n_experts=2):
    order = weight_order(layout)
    groups = {}
    for i, comp in enumerate(order):
        if comp == "gate_up":
            groups[comp] = _fake_group(comp, hidden, 2 * n_ff, n_experts, 10 + i)
        elif comp == "down":
            groups[comp] = _fake_group(comp, n_ff, hidden, n_experts, 10 + i)
        else:  # gate / up
            groups[comp] = _fake_group(comp, hidden, n_ff, n_experts, 10 + i)
    return Classification(
        arch="qwen35moe", n_layers=1, n_experts=n_experts, n_shared=0, pattern="A",
        moe_layers=[0], routed={0: groups}, routed_names={0: []}, head_tensors={},
        layout={0: layout})


def _ctx():
    return WriteContext(
        arch="qwen35moe", split_id="x", ff_split_version="0.1.0", gguf_py_version="0",
        source_model_identity="syn@f16", source_sha256="0" * 64, swarm_yaml_sha256="0" * 64,
        weight_dtype_or_quant="f16", hidden_size=32, ffn_intermediate_size=32,
        activation_fn="silu", source_alignment=None)


@pytest.mark.parametrize("layout,expected_tensors", [
    (LAYOUT_GATED_FUSED, {"ffn_gate_up", "ffn_down"}),
    (LAYOUT_UNGATED, {"ffn_up", "ffn_down"}),
])
def test_layout_representable_writer_reader_roundtrip(layout, expected_tensors, tmp_path):
    """A gated_fused / ungated shard is WRITABLE with the right physical tensor set
    and its ffn_layout key round-trips — representation exists for a/b/c even though
    the classifier never reaches these layouts and compute is not wired."""
    cls = _synthetic_classification(layout)
    shard = tmp_path / "model-layer-0-expert-0.f16.gguf_ff"
    write_shard(shard, cls, None, 0, 0, _ctx())
    kv = read_kvs(shard)
    infos = read_tensor_infos(shard)
    assert kv["speedwagon.ffn_layout"] == layout
    assert kv["speedwagon.shard_schema_version"] == 2
    assert set(infos) == expected_tensors
    assert len(expected_tensors) == len(weight_order(layout))     # physical count
    assert logical_projection_count(layout) in (2, 3)


# -- worker (torch) backend rejects not-yet-wired layouts / sidecars -----------


# -- F4: ffn_layout_by_layer is load-bearing (declared-vs-classified cross-check) --------


def _facts_meta_for_mismatch(tmp_path, declared_layout):
    """Build a real gated_separate qwen3moe source + its classification + a ModelMetadata
    whose ffn_layout_by_layer declares ``declared_layout`` for every MoE layer; all other
    §9 fields match so ONLY the layout can (mis)match."""
    from gguf import GGUFReader
    from ff.split.classify import classify_source
    from ff.split.source_check import read_source_facts
    from ff_swarm.model import ModelMetadata
    src = build_gguf(tmp_path / "f4.gguf", arch="qwen3moe", n_layers=3, n_experts=4)
    reader = GGUFReader(src)
    cls = classify_source(reader, "qwen3moe", 3, 4, 0)
    facts = read_source_facts(reader, "qwen3moe", cls)
    meta = ModelMetadata(
        hidden_size=32, ffn_intermediate_size=32, activation_fn="silu",
        activation_dtype="fp16", weight_dtype_or_quant="f16", n_layers=3,
        n_routed_experts_per_layer=4, n_shared_experts_per_layer=0, router_top_k=2,
        moe_layers=(0, 1, 2),
        ffn_layout_by_layer={L: declared_layout for L in (0, 1, 2)})
    return facts, cls, meta


def test_f4_all_fused_declared_vs_separate_source_fatal(tmp_path):
    """F4 forced-FAIL: the swarm declares ffn_layout_by_layer = all gated_fused but the
    source classifies as gated_separate — ff-split fails fast at split time naming BOTH
    values (declared-vs-classified is load-bearing, not syntax-checked-then-discarded)."""
    from ff.split.source_check import cross_check
    facts, cls, meta = _facts_meta_for_mismatch(tmp_path, "gated_fused")
    with pytest.raises(FFSplitError) as ei:
        cross_check(facts, cls, meta)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "metadata"
    assert "ffn_layout_by_layer" in exc.message
    assert "gated_fused" in exc.message and "gated_separate" in exc.message   # both named


def test_f4_matching_declared_layout_ok(tmp_path):
    """F4 positive control: declaring the layout the source actually classifies as
    (gated_separate) passes the cross-check."""
    from ff.split.source_check import cross_check
    facts, cls, meta = _facts_meta_for_mismatch(tmp_path, "gated_separate")
    cross_check(facts, cls, meta)   # no raise


def test_worker_rejects_fused_layout_shard(tmp_path):
    """The reference backend fails-fast on a representable-but-unwired fused shard
    (forced-FAIL negative for the layout guard)."""
    from ff_backends.shard_io import read_shard_metadata, validate_shard_against_model
    from ff_backends.base import BackendLoadError

    cls = _synthetic_classification(LAYOUT_GATED_FUSED)
    shard = tmp_path / "model-layer-0-expert-0.f16.gguf_ff"
    write_shard(shard, cls, None, 0, 0, _ctx())
    meta = read_shard_metadata(shard)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(meta, hidden_size=32, ffn_intermediate_size=32,
                                     quant_scheme="f16", expected_identity="syn@f16")
    assert "ffn_layout" in str(ei.value)


def test_worker_rejects_bias_sidecar_shard(tmp_path):
    """The reference backend fails-fast on a gated_separate shard carrying bias
    sidecars (compute not wired = 2-20a); forced-FAIL negative for the sidecar guard."""
    from ff_backends.shard_io import read_shard
    from ff_backends.base import BackendLoadError

    order = weight_order("gated_separate")
    groups = {c: _fake_group(c, 32, 32, 2, 5 + i) for i, c in enumerate(order)}
    bias = {c: RoutedGroup(c, "A", per_expert={
        e: SimpleNamespace(data=(np.random.default_rng(e).standard_normal(32) * 0.02).astype(np.float16),
                           tensor_type=GGMLQuantizationType.F16) for e in range(2)})
        for c in order}
    cls = Classification(
        arch="qwen3moe", n_layers=1, n_experts=2, n_shared=0, pattern="A",
        moe_layers=[0], routed={0: groups}, routed_names={0: []}, head_tensors={},
        routed_bias={0: bias}, layout={0: "gated_separate"})
    shard = tmp_path / "model-layer-0-expert-0.f16.gguf_ff"
    write_shard(shard, cls, None, 0, 0, _ctx())
    with pytest.raises(BackendLoadError) as ei:
        read_shard(shard)
    assert "sidecar" in str(ei.value).lower()
