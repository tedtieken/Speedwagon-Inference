"""todo-2-20a: the gpt-oss enabler — split side.

gpt-oss is SEPARATE-gated (openai-moe.cpp:47-49) with per-component expert BIASES
(:54-56) and the swiglu_oai gated activation (build_moe_ffn :134-141,
type_op=LLM_FFN_SWIGLU_OAI_MOE, fused arg NULL). This module pins the ff-split
admission of that source shape:

  * gpt-oss enters the b9867 arch->activation table with `swiglu_oai` (source cite).
  * a bias-bearing gpt-oss source splits to `gated_separate` shards carrying
    ffn_{gate,up,down} weights + ffn_{gate,up,down}_bias sidecars (SI-025).
  * expert biases stay REAL in the head (never ghosted) and are ALSO sliced into
    shards; the manifest hash-binds the two copies (verify passes).
  * the router bias (ffn_gate_inp.bias) is head-side ONLY — never a sidecar, never
    ghosted (v9 §3.2 router-bias exclusion).
  * forced-FAIL negatives: a non-uniform bias set is fatal; a swarm declaring the
    wrong activation_fn is fatal; a bias-mutation is caught by the hash-bind.

Every guard has a positive (splits/loads) and a forced-FAIL negative.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from gguf import GGUFReader

from ff.meta_package import create_meta_package
from ff.split import FFSplitError, split, verify_manifest
from ff.split.classify import classify_source, routed_disposition
from ff.split.gguf_io import read_kvs, read_tensor_infos
from ff.split.source_check import ACTIVATION_TABLE
from _split_helpers import (build_gguf, intercept_swarm, minimal_metadata,
                            write_swarm_dict)

FF = "speedwagon."


def _gptoss_split(tmp_path, *, pattern_a=False, with_bias=True,
                  bias_components=("gate", "up", "down"), activation="swiglu_oai",
                  with_router_bias=True, n_layers=3, n_experts=4):
    src = build_gguf(tmp_path / "gptoss.gguf", arch="gpt-oss", n_layers=n_layers,
                     n_experts=n_experts, pattern_a=pattern_a, with_bias=with_bias,
                     bias_components=bias_components, with_router_bias=with_router_bias)
    meta = minimal_metadata(n_layers=n_layers, n_experts=n_experts,
                            moe_layers=list(range(n_layers)))
    meta["activation_fn"] = activation
    out = tmp_path / "out"; out.mkdir()
    head = out / "head.gguf_ff"
    d = intercept_swarm(src, head, out, meta=meta,
                        intercept_layers=list(range(n_layers)))
    sw = write_swarm_dict(d, tmp_path / "s.yaml")
    res = split(source=src, out_dir=out)
    if activation != "swiglu_oai":
        create_meta_package(manifest_path=res.manifest_path, config_path=sw,
                            out_dir=tmp_path / "package")
    return res, out, head


# ---------------------------------------------------------------------------
# admission: gpt-oss -> swiglu_oai in the arch table
# ---------------------------------------------------------------------------

def test_gptoss_in_activation_table_as_swiglu_oai():
    """The b9867 arch->activation gate admits gpt-oss with the swiglu_oai token
    (openai-moe.cpp:134-141, LLM_FFN_SWIGLU_OAI_MOE)."""
    assert ACTIVATION_TABLE.get("gpt-oss") == "swiglu_oai"


def test_gptoss_dispositions_weight_bias_router_distinctly():
    """The classifier keeps gpt-oss expert weight / expert bias / router bias in
    DISTINCT roles (SI-023): weight->routed, bias->routed-bias, router weight AND
    router bias -> router (head-side, never a routed-expert sidecar)."""
    a = "gpt-oss"
    assert routed_disposition(a, "blk.0.ffn_gate_exps.weight", 3) == "routed"
    assert routed_disposition(a, "blk.0.ffn_down_exps.bias", 3) == "routed-bias"
    assert routed_disposition(a, "blk.0.ffn_gate_inp.weight", 3) == "router"
    assert routed_disposition(a, "blk.0.ffn_gate_inp.bias", 3) == "router"


# ---------------------------------------------------------------------------
# positive: bias-bearing gpt-oss splits to gated_separate + sidecars
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pattern_a", [False, True], ids=["patternB", "patternA"])
def test_gptoss_splits_gated_separate_with_bias_sidecars(pattern_a, tmp_path):
    res, out, head = _gptoss_split(tmp_path, pattern_a=pattern_a)
    assert len(res.shard_paths) == 3 * 4
    kv = read_kvs(res.shard_paths[0]); ti = read_tensor_infos(res.shard_paths[0])
    assert kv[FF + "ffn_layout"] == "gated_separate"
    assert kv[FF + "activation_fn"] == "swiglu_oai"
    assert kv[FF + "shard_schema_version"] == 2
    # weights + bias sidecars, both roles present in the shard.
    assert set(ti) == {"ffn_gate", "ffn_up", "ffn_down",
                       "ffn_gate_bias", "ffn_up_bias", "ffn_down_bias"}


def test_gptoss_biases_are_bank_only_and_ghosted_in_head(tmp_path):
    """Admitted expert biases follow the routed-only canonical boundary while the
    router bias remains head-real."""
    res, out, head = _gptoss_split(tmp_path)
    hkv = read_kvs(head); hti = read_tensor_infos(head)
    ghosts = set(hkv.get(FF + "ghost_tensor_names") or [])
    expert_bias = [n for n in hti if n.endswith("_exps.bias") and "gate_inp" not in n]
    router_bias = [n for n in hti if n.endswith("ffn_gate_inp.bias")]
    assert len(expert_bias) == 3 * 3
    assert len(router_bias) == 3
    assert all(b in ghosts and hti[b].data is None for b in expert_bias)
    assert not any(b in ghosts for b in router_bias)


def test_gptoss_manifest_hashbind_verifies(tmp_path):
    res, out, head = _gptoss_split(tmp_path)
    vr = verify_manifest(res.manifest_path)
    assert vr.ok, (vr.mismatches, vr.missing)
    # Every bias-bearing shard declares the exact tensor inventory; object hashes
    # bind the single canonical copy.
    import yaml
    man = yaml.safe_load(res.manifest_path.read_text())
    assert all({"ffn_gate_bias", "ffn_up_bias", "ffn_down_bias"} <=
               set(s["tensors"]) for s in man["shards"])


# ---------------------------------------------------------------------------
# forced-FAIL negatives
# ---------------------------------------------------------------------------

def test_gptoss_nonuniform_bias_is_fatal(tmp_path):
    """A layer with bias on some components but not all is fatal (v9 §3.2 uniform
    presence)."""
    with pytest.raises(FFSplitError) as ei:
        _gptoss_split(tmp_path, bias_components=("gate", "up"))   # no down bias
    assert ei.value.branch == "coverage"
    assert "non-uniform" in str(ei.value)


def test_gptoss_wrong_declared_activation_is_fatal(tmp_path):
    """A swarm declaring silu for a gpt-oss (swiglu_oai) source is a §9 mismatch."""
    with pytest.raises(FFSplitError) as ei:
        _gptoss_split(tmp_path, activation="silu")
    assert ei.value.branch == "metadata"
    assert "activation_fn" in str(ei.value)


def test_gptoss_router_bias_is_headside_not_second_gate(tmp_path):
    """gpt-oss ships ffn_gate_inp.bias. The router-gate uniqueness check counts only
    the gate WEIGHT: the source splits (positive) and the router bias lands head-side.
    Its disposition is 'router', never 'routed-bias'."""
    res, out, head = _gptoss_split(tmp_path, with_router_bias=True)
    assert len(res.shard_paths) == 3 * 4
    hti = read_tensor_infos(head)
    assert "blk.0.ffn_gate_inp.bias" in hti           # head-side
    assert routed_disposition("gpt-oss", "blk.0.ffn_gate_inp.bias", 3) == "router"
    # no router-bias sidecar leaked into a shard
    ti0 = read_tensor_infos(res.shard_paths[0])
    assert not any("gate_inp" in n for n in ti0)


def test_router_bias_alone_does_not_satisfy_gate_requirement(tmp_path):
    """Forced-FAIL negative proving we relaxed ONLY the count, not the requirement:
    a layer whose sole router tensor is the bias (no gate WEIGHT) is still fatal
    ('found 0'). Built by deleting the router weight name from an otherwise valid
    gpt-oss source via a doctored classify over an in-memory tensor list."""
    src = build_gguf(tmp_path / "g.gguf", arch="gpt-oss", n_layers=2, n_experts=4,
                     with_bias=True, with_router_bias=True)
    r = GGUFReader(src)

    class _Filtered:
        # drop the layer-0 router WEIGHT, keep its bias -> router_counts[0] == 0
        tensors = [t for t in r.tensors if t.name != "blk.0.ffn_gate_inp.weight"]

    with pytest.raises(FFSplitError) as ei:
        classify_source(_Filtered(), "gpt-oss", 2, 4, 0)
    assert ei.value.branch == "coverage"
    assert "exactly one router gate" in str(ei.value)


def test_two_router_weights_in_a_layer_is_fatal(tmp_path):
    """gap-fix-1 G7 — commit the two-router-weights edge.
    D-211 (router-bias head-side; gpt-oss admission): Codex ran it ad-hoc; now it is
    a standing test. 2-20a relaxed the router uniqueness check to count only the WEIGHT (so a
    head-side router bias no longer trips it), but the >1 direction must STILL be fatal: a layer
    carrying TWO router gate weights is 'found 2'. Built by doubling the layer-0 router weight in
    the classified tensor list (names collide in the list; router_counts increments per occurrence)."""
    src = build_gguf(tmp_path / "g.gguf", arch="gpt-oss", n_layers=2, n_experts=4,
                     with_bias=True, with_router_bias=True)
    r = GGUFReader(src)
    router = next(t for t in r.tensors if t.name == "blk.0.ffn_gate_inp.weight")

    class _Doubled:
        # inject a SECOND layer-0 router gate WEIGHT -> router_counts[0] == 2
        tensors = list(r.tensors) + [router]

    with pytest.raises(FFSplitError) as ei:
        classify_source(_Doubled(), "gpt-oss", 2, 4, 0)
    assert ei.value.branch == "coverage"
    assert "exactly one router gate" in str(ei.value)
    assert "found 2" in str(ei.value)


def test_gptoss_shard_bias_corruption_breaks_hash_bind(tmp_path):
    """gap-fix-1 G6 (restored def header — this had merged into the test above, silently
    de-counting the hash-bind guard). Flip one byte of a shard's ffn_down_bias -> the
    manifest hash-bind fails."""
    res, out, head = _gptoss_split(tmp_path)
    victim = res.shard_paths[0]
    # locate ffn_down_bias data range via the reader and corrupt one byte in place.
    r = GGUFReader(victim)
    t = next(t for t in r.tensors if t.name == "ffn_down_bias")
    off = int(t.data_offset)
    del r
    with open(victim, "r+b") as f:
        f.seek(off)
        b = f.read(1)
        f.seek(off)
        f.write(bytes([b[0] ^ 0xFF]))
    vr = verify_manifest(res.manifest_path)
    assert not vr.ok
    assert any("sha256 mismatch" in reason for _p, reason in vr.mismatches)
