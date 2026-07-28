"""todo-2-20b: the nemotron_h_moe enabler — split side (ungated relu²).

nemotron_h_moe is STRUCTURALLY UNGATED: build_moe_ffn at nemotron-h.cpp:220-235 with
gate_exps=nullptr and type_op=LLM_FFN_RELU_SQR (:228); the engine ABORTS a gated relu²
(llama-graph.cpp:2160-2166). So the routed-expert set is exactly {ffn_up, ffn_down} and
the activation token (`relu2` → `relu_sqr`) implies ffn_layout=ungated (expert_backend
v0v5 §2). This module pins the ff-split admission of that shape:

  * nemotron_h_moe enters the b9867 arch->activation table with `relu2` (source cite),
    normalized to the canonical `relu_sqr` through the single-authority registry.
  * an ungated source splits to `ungated` shards carrying ONLY ffn_up/ffn_down
    (physical_weight_tensor_count=2, logical_projection_count=2); no gate, no bias.
  * the router bias (exp_probs_b) + shared experts stay head-side (never sidecars).
  * forced-FAIL negatives: a gate tensor on an ungated relu² source is malformed
    (activation↔layout legality); a `moe_latent_size>0` source is fail-closed (SI-026);
    a swarm declaring the wrong activation_fn/layout is fatal.

Every guard has a positive (splits/loads) and a forced-FAIL negative.
"""

from __future__ import annotations

import pytest

from gguf import GGUFReader

from ff.meta_package import create_meta_package
from ff.split import FFSplitError, split, verify_manifest
from ff.split.classify import classify_source
from ff.split.gguf_io import read_kvs, read_tensor_infos
from ff.split.source_check import (ACTIVATION_TABLE, check_activation_layout,
                                   check_seam_width_contract, read_source_facts)
from _split_helpers import (build_gguf, intercept_swarm, minimal_metadata,
                            write_swarm_dict)

FF = "speedwagon."


def _nemotron_meta(**kw):
    m = minimal_metadata(**kw)
    m["activation_fn"] = "relu_sqr"       # canonical token (relu2 is the source spelling)
    m["activation_dtype"] = "fp32"        # ff::kggml is fp32-on-the-wire
    return m


def _nemotron_source(tmp_path, **kw):
    return build_gguf(tmp_path / "nemotron.gguf", arch="nemotron_h_moe",
                      ungated_all=True, exp_probs_b=True, **kw)


# -- arch admission -----------------------------------------------------------


def test_nemotron_in_activation_table_relu2():
    """nemotron_h_moe is admitted with the HF source spelling `relu2` (explicit map)."""
    assert ACTIVATION_TABLE["nemotron_h_moe"] == "relu2"


# -- POSITIVE: the ungated split ----------------------------------------------


def test_ungated_source_classifies_and_splits(tmp_path):
    """An ungated nemotron_h_moe source classifies every MoE layer as `ungated` and
    splits: shards carry ffn_layout=ungated, exactly {ffn_up, ffn_down}, no gate/bias;
    the router bias + shared experts are head-side; verify passes."""
    src = _nemotron_source(tmp_path, n_layers=3, n_experts=4)
    reader = GGUFReader(src)
    cls = classify_source(reader, "nemotron_h_moe", 3, 4, 0)
    assert [cls.layer_layout(L) for L in cls.moe_layers] == ["ungated"] * 3
    assert sorted(cls.routed[0].keys()) == ["down", "up"]
    # exp_probs_b is head-side (never routed)
    assert any("exp_probs_b" in n for n in cls.head_tensors)
    assert not cls.routed_bias  # no expert bias for relu²

    meta = _nemotron_meta(n_layers=3, n_experts=4, weight="f16")
    out = tmp_path / "out"
    head = out / "head.gguf_ff"
    sw = write_swarm_dict(
        intercept_swarm(src, head, out, meta=meta, intercept_layers=[0, 1, 2]),
        tmp_path / "swarm.yaml")
    res = split(source=src, out_dir=out)
    # every shard is ungated with the 2-weight physical/logical counts.
    for e in res.manifest["shards"]:
        assert e["ffn_layout"] == "ungated"
        assert e["tensors"] == ["ffn_up", "ffn_down"]
        assert "sidecars" not in e            # relu² is unbiased
    # shard tensor inventory is exactly {ffn_up, ffn_down}.
    sh0 = out / res.manifest["shards"][0]["file"]
    infos = read_tensor_infos(sh0)
    assert set(infos) == {"ffn_up", "ffn_down"}
    kv = read_kvs(sh0)
    assert kv[FF + "ffn_layout"] == "ungated"
    assert kv[FF + "activation_fn"] == "relu_sqr"
    assert verify_manifest(res.manifest_path).ok


# -- NEGATIVE: malformed gate on a relu² source -------------------------------


def test_gate_on_ungated_nemotron_rejected_stale_mapping(tmp_path):
    """A stray gate_exps on a relu² (nemotron_h_moe) source is caught LOUDLY at the
    earliest gate: gguf-py's TensorNameMap for nemotron_h_moe has NO gate mapping (the
    arch is structurally ungated), so ffn_gate_exps.weight fails to classify and trips the
    stale-mapping fatal — a gate tensor never silently reaches the split."""
    src = build_gguf(tmp_path / "bad.gguf", arch="nemotron_h_moe",
                     ungated_all=True, gate_on_ungated_layer=0, n_layers=3, n_experts=4)
    reader = GGUFReader(src)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "nemotron_h_moe", 3, 4, 0)
    assert ei.value.exit_code == 3 and ei.value.branch == "stale-mapping"
    assert "ffn_gate_exps.weight" in ei.value.message


def test_missing_gate_on_gated_arch_rejected_activation_layout(tmp_path):
    """The reverse malformation the activation↔layout legality check owns: a GATED arch
    (qwen3moe → silu) source that is MISSING its gate classifies STRUCTURALLY as ungated —
    but silu admits ONLY gated_separate, so the source-internal legality check REJECTS it
    (branch=activation-layout), never silently relabelling a broken gated source as
    ungated. classify_source itself is structural and does not raise."""
    src = build_gguf(tmp_path / "nogate.gguf", arch="qwen3moe",
                     ungated_all=True, n_layers=3, n_experts=4)
    reader = GGUFReader(src)
    cls = classify_source(reader, "qwen3moe", 3, 4, 0)
    assert cls.layer_layout(0) == "ungated"          # structurally, no gate present
    facts = read_source_facts(reader, "qwen3moe", cls)   # qwen3moe → silu
    with pytest.raises(FFSplitError) as ei:
        check_activation_layout(facts, cls)
    assert ei.value.exit_code == 3 and ei.value.branch == "activation-layout"
    assert "silu" in ei.value.message and "ungated" in ei.value.message


# -- NEGATIVE: latent-width fail-closed (SI-026) ------------------------------


def test_moe_latent_size_positive_fail_closed(tmp_path):
    """A source declaring moe_latent_size>0 runs the experts at a width != the seam width
    — SI-026 fail-closed (branch=latent-width). moe_latent_size absent/0 passes."""
    src = _nemotron_source(tmp_path, moe_latent_size=512, n_layers=3, n_experts=4)
    reader = GGUFReader(src)
    with pytest.raises(FFSplitError) as ei:
        check_seam_width_contract(reader, "nemotron_h_moe")
    assert ei.value.exit_code == 3 and ei.value.branch == "latent-width"
    assert "moe_latent_size" in ei.value.message


def test_moe_latent_size_absent_passes(tmp_path):
    """No moe_latent_size KV => no latent projection => experts run at the seam width."""
    src = _nemotron_source(tmp_path, n_layers=3, n_experts=4)
    check_seam_width_contract(GGUFReader(src), "nemotron_h_moe")   # no raise


# -- NEGATIVE: swarm declares the wrong activation ----------------------------


def test_swarm_wrong_activation_rejected(tmp_path):
    """A swarm that declares activation_fn=silu for a relu² source is a §9 metadata
    mismatch (the source-derived activation is relu_sqr)."""
    src = _nemotron_source(tmp_path, n_layers=3, n_experts=4)
    meta = _nemotron_meta(n_layers=3, n_experts=4, weight="f16")
    meta["activation_fn"] = "silu"        # LIE
    head = tmp_path / "head.gguf_ff"
    out = tmp_path / "out"
    sw = write_swarm_dict(
        intercept_swarm(src, head, out, meta=meta, intercept_layers=[0, 1, 2]),
        tmp_path / "swarm.yaml")
    result = split(source=src, out_dir=out)
    with pytest.raises(FFSplitError) as ei:
        create_meta_package(manifest_path=result.manifest_path, config_path=sw,
                            out_dir=tmp_path / "package")
    assert ei.value.exit_code == 2 and ei.value.branch == "metadata"
