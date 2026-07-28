"""Groups D (4.1.3 fused + classification negatives) and E (4.1.4 pattern
detection). Every negative asserts exit code + a branch-identifying fragment and
names the branch it must fail through (lesson-13). 2-20c (D-218 (fused ffn_gate_up enabler)) FLIPPED the fused
staging pin: the fused fixture (qwen35moe, a fused-allowlisted arch) now SPLITS as
gated_fused; a fused tensor on a NON-allowlisted arch that gguf-py maps fused
(mistral4) still hits the *fused* branch; a bogus ``_exps`` marker (qwen3moe) still
hits the *stale-mapping* branch, never the fused wording.
"""

from __future__ import annotations

import pytest

from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES

from ff.split import FFSplitError, split
from ff.split.classify import classify_source
from ff.split.gguf_io import read_tensor_infos
from _split_helpers import (build_gguf, do_split, render_swarm, swarm_dict,
                            write_swarm_dict)


# -- Group D: 4.1.3 fused rejection + classification negatives -----------------


def test_fused_source_staging_pin_FLIPPED_gated_fused_splits(fused, tmp_path):
    """STAGING PIN FLIPPED in 2-20c (was: rejected-via-fused-branch). A fused source
    (qwen35moe, on the v9 §7 fused allowlist) now SPLITS as ``gated_fused`` — the fused
    FFN_GATE_UP_EXP weight classifies as a routed expert under carry-fused Option A
    (ff-split v0v9 §6.1 item 5 / §7; SI-027). classify_source derives the layout purely
    from the routed-weight set: {gate_up, down} => gated_fused. Every MoE layer of the
    fixture is fused, so every layer's derived layout is gated_fused."""
    src, spec = fused
    cls = classify_source(GGUFReader(src), spec.arch, spec.n_layers, spec.n_experts, 0)
    assert cls.moe_layers                                  # the fixture is all-MoE
    for layer in cls.moe_layers:
        assert cls.layer_layout(layer) == "gated_fused"
        assert sorted(cls.routed[layer].keys()) == ["down", "gate_up"]
    # And the full split pipeline (classify -> activation↔layout -> write) succeeds, emitting
    # gated_fused shards for the intercepted layers with the EXACT fused inventory.
    res, _sw, _head, out = do_split(spec, src, tmp_path)
    shards = sorted(out.glob("model-layer-*-expert-*.f16.gguf_ff"))
    assert shards, "fused split produced no shards"
    for sp in shards:
        shard = read_tensor_infos(sp)
        assert set(shard.keys()) == {"ffn_gate_up", "ffn_down"}   # exact fused inventory
        # gate_up is [hidden, 2*inter]; down is [inter, hidden] (ne innermost-first).
        assert tuple(shard["ffn_gate_up"].shape) == (spec.hidden, 2 * spec.n_ff_exp)
        assert tuple(shard["ffn_down"].shape) == (spec.n_ff_exp, spec.hidden)
    # Every produced shard's manifest layout is gated_fused.
    for e in res.manifest["shards"]:
        assert e["ffn_layout"] == "gated_fused"
        assert e["tensors"] == ["ffn_gate_up", "ffn_down"]


def test_fused_source_on_non_allowlisted_arch_rejected_via_fused_branch(tmp_path):
    """PN-6 forced-FAIL: the fused flip is arch-GATED (v9 §7). ``mistral4`` DOES map
    FFN_GATE_UP_EXP in gguf-py at b9867 (so the tensor reaches the classifier's `_FUSED`
    branch, not the stale-mapping one) but is NOT on FUSED_ARCH_ALLOWLIST — so a fused
    mistral4 source still fails through the ``fused`` branch, naming the arch and the
    allowlist. Proves the flip did not become a blanket "any fused splits"."""
    path = build_gguf(tmp_path / "fused_bad_arch.gguf", arch="mistral4", fused_exps_layer=0)
    reader = GGUFReader(path)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "mistral4", 3, 4, 0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "fused"
    assert "ffn_gate_up_exps" in exc.message
    assert "allowlist" in exc.message.lower()
    assert "stale" not in exc.message.lower()           # NOT the unrecognized-MoE branch


def test_unrecognized_moe_marker_rejected_via_stale_mapping_branch(tmp_path):
    path = build_gguf(tmp_path / "bogus.gguf", arch="qwen3moe", bogus_exps_layer=0)
    reader = GGUFReader(path)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "qwen3moe", 3, 4, 0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "stale-mapping"
    assert "ffn_bogus_exps" in exc.message
    assert "gguf-py" in exc.message.lower()             # suggests updating gguf-py (§6.1 item 7)
    assert "fused" not in exc.message.lower()           # NOT the fused branch


def test_unknown_architecture_rejected(tmp_path):
    path = build_gguf(tmp_path / "unk.gguf", arch="ffnonexistent")
    reader = GGUFReader(path)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "ffnonexistent", 3, 4, 0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "unsupported-arch"
    assert "ffnonexistent" in exc.message               # names the arch string


def test_moe_count_mismatch_rejected(pattern_b, tmp_path):
    src, spec = pattern_b
    out = tmp_path / "out"; out.mkdir()
    head = tmp_path / "h.gguf_ff"
    d = swarm_dict(spec, src, head, out)
    # Declare 8 routed experts (source has 4) AND cover them in placement so the
    # swarm itself validates -> the mismatch surfaces at ff-split classification,
    # not ff_swarm (which would be exit 2).
    d["model"]["metadata"]["n_routed_experts_per_layer"] = 8
    d["placement"]["rules"][1]["experts"][0]["expert_range"] = [0, 7]
    sw = write_swarm_dict(d, tmp_path / "s.yaml")
    with pytest.raises(FFSplitError) as ei:
        classify_source(GGUFReader(src), spec.arch, spec.n_layers, 8, spec.n_shared)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "coverage"
    assert "n_experts" in exc.message                    # names the count field


# -- todo-2-4 deferred-axis pins (axis-5 scale sidecar, axis-2 ungated) --------
# "Deferred" must be ENFORCED, not assumed (test-plan §6): each deferred FFN
# topology axis has a negative test proving the split fails through a NAMED branch
# rather than silently producing a shard the mirror could not reproduce.


def test_scale_sidecar_tensor_rejected_via_stale_mapping(tmp_path):
    """P-CLS-1 (axis-5): a per-expert scale sidecar (blk.0.ffn_up_exps.scale) is an
    ``_exps`` MoE marker that does NOT classify (suffix is .scale, not .weight/.bias)
    -> the stale-mapping fatal, never a silent split."""
    path = build_gguf(tmp_path / "scale.gguf", arch="qwen3moe", scale_sidecar_layer=0)
    reader = GGUFReader(path)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "qwen3moe", 3, 4, 0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "stale-mapping"
    assert "ffn_up_exps.scale" in exc.message            # names the offending sidecar
    assert "fused" not in exc.message.lower()             # NOT the fused branch


def test_ungated_source_staging_pin_FLIPPED_ungated_classifies(tmp_path):
    """STAGING PIN FLIPPED in 2-20b (was: rejected-via-coverage). An ungated MoE layer
    (up/down experts, no gate_exps) now classifies STRUCTURALLY as the ``ungated`` layout
    — the "exactly 3 weights"/missing-gate coverage reject is gone (ff-split v0v9 §3.2).
    ``classify_source`` is purely structural (it does not know the arch's activation), so
    the {up,down} tensor set derives ``ungated`` regardless of arch; the activation↔layout
    LEGALITY (a gate-less silu source, or a gate-bearing relu² source) is bound to the arch
    in ``source_check.check_activation_layout`` and exercised in test_ff_split_2_20b."""
    path = build_gguf(tmp_path / "ungated.gguf", arch="qwen3moe", ungated_layer=0)
    reader = GGUFReader(path)
    cls = classify_source(reader, "qwen3moe", 3, 4, 0)
    # layer 0 is ungated (up/down); layers 1,2 are the default gated_separate.
    assert cls.layer_layout(0) == "ungated"
    assert sorted(cls.routed[0].keys()) == ["down", "up"]
    assert cls.layer_layout(1) == "gated_separate"


# -- Group E: 4.1.4 pattern detection ------------------------------------------


def test_pattern_b_detected_and_shard_shapes_drop_outer_dim(split_pattern_b):
    assert split_pattern_b["res"].manifest["source"]["facts"]["tensor_pattern"] == "B"
    src = {t.name: t for t in GGUFReader(split_pattern_b["source"]).tensors}
    out = split_pattern_b["out"]
    comps = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}
    for layer in (1, 2):
        for m in range(split_pattern_b["spec"].n_experts):
            shard = read_tensor_infos(out / f"model-layer-{layer}-expert-{m}.q8_0.gguf_ff")
            for comp, exps in comps.items():
                packed = src[f"blk.{layer}.{exps}.weight"]
                src_dims = tuple(int(x) for x in packed.shape)      # ne, innermost-first
                # outermost ne dim (== n_experts) is the LAST entry; drop it.
                assert tuple(shard[f"ffn_{comp}"].shape) == src_dims[:-1]
                assert shard[f"ffn_{comp}"].ggml_type == packed.tensor_type


def test_pattern_a_detected_and_shard_shapes_verbatim(pattern_a, tmp_path):
    src_path, spec = pattern_a
    res, _sw, _head, out = do_split(spec, src_path, tmp_path)
    assert res.manifest["source"]["facts"]["tensor_pattern"] == "A"
    src = {t.name: t for t in GGUFReader(src_path).tensors}
    for layer in (1, 2):
        for m in range(spec.n_experts):
            shard = read_tensor_infos(out / f"model-layer-{layer}-expert-{m}.f16.gguf_ff")
            for comp, exps in {"gate": "ffn_gate_exps", "up": "ffn_up_exps",
                               "down": "ffn_down_exps"}.items():
                pe = src[f"blk.{layer}.{exps}.{m}.weight"]
                assert tuple(shard[f"ffn_{comp}"].shape) == tuple(int(x) for x in pe.shape)


def test_mixed_or_incomplete_pattern_rejected(tmp_path):
    # experts 0..2 of 4 as per-expert (Pattern A) tensors -> incomplete set.
    path = build_gguf(tmp_path / "partial.gguf", arch="qwen3moe", partial_expert_count=3)
    reader = GGUFReader(path)
    with pytest.raises(FFSplitError) as ei:
        classify_source(reader, "qwen3moe", 3, 4, 0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "coverage"
    assert "component" in exc.message and "0" in exc.message   # names layer + component


def test_slab_alignment_exit_4_both_branches():
    """exit 4 (EXIT_ALIGN): the Pattern-B quant-block-alignment branch.

    This branch is UNREACHABLE from a well-formed numpy-written GGUF — numpy stores
    whole rows of the dtype, so a validly quantized packed expert tensor always has
    n_bytes divisible by both n_experts and the quant block size (defense in depth
    against a doctored/corrupt tensor-info). It is therefore exercised at unit level
    with synthetic packed objects that violate whole-block slabs — the honest way to
    observe exit 4, satisfying the test-plan's "exit codes 0-6 each observed by >=1
    test" (lesson-13: the branch fragment + offender are asserted)."""
    from types import SimpleNamespace
    from gguf.constants import GGMLQuantizationType
    from ff.split.classify import _check_slab_alignment

    block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType.Q8_0]

    # Branch 1: n_bytes not divisible by n_experts.
    packed = SimpleNamespace(n_bytes=type_size * 3 + 1, tensor_type=GGMLQuantizationType.Q8_0)
    with pytest.raises(FFSplitError) as ei:
        _check_slab_alignment(packed, 4, 7, "gate")
    exc = ei.value
    assert exc.exit_code == 4 and exc.branch == "alignment"
    assert "7" in exc.message and "gate" in exc.message           # names layer + component

    # Branch 2: divisible by n_experts, but the per-expert slab is not a whole
    # number of quant blocks (slab == type_size + 1, not a multiple of type_size).
    n_experts = 4
    packed2 = SimpleNamespace(n_bytes=n_experts * (type_size + 1),
                              tensor_type=GGMLQuantizationType.Q8_0)
    with pytest.raises(FFSplitError) as ei2:
        _check_slab_alignment(packed2, n_experts, 9, "down")
    exc2 = ei2.value
    assert exc2.exit_code == 4 and exc2.branch == "alignment"
    assert "9" in exc2.message and "down" in exc2.message         # names layer + component
    assert "block" in exc2.message.lower()
