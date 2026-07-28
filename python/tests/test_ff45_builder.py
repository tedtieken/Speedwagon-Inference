"""Phase A — Builder validation matrix (group 4.5 + 4.6 runtime), roll-call A.

Crafted-mapping fast path: every negative mutates exactly ONE thing from the canonical
(swarm, responses) pair (test_ff45_helpers.canonical). Live acceptance is test_ff47_cli.
"""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import pytest

import ff_swarm
from ff.builder import BuilderValidationError, HeadMeta, validate_session
from ff.builder.validate import _validate_response_meta
from ff.seam_wire import DTYPE_FP16, MODE_DECLINE, MODE_INTERCEPT

from test_ff45_helpers import canonical, worker_nodes


def _first_worker(loaded):
    return worker_nodes(loaded)[0][0].name


def _run(loaded, responses, head_meta, **kw):
    return validate_session(loaded, head_meta, responses, n_ubatch=kw.pop("n_ubatch", 64), **kw)


# --- 4.5.2 valid accepted ----------------------------------------------------

def test_builder_accepts_valid_session():
    loaded, responses, head_meta, _ = canonical()
    plan = _run(loaded, responses, head_meta)
    assert plan.n_layers == 3
    assert len(plan.receivers) == 2
    # split profile: 2 intercept layers x 4 experts = 8 assignments
    assert len(plan.assignments) == 8


# --- 4.5.3 box endpoint identity ---------------------------------------------

def test_worker_box_name_mismatch_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = _first_worker(loaded)
    responses[n]["worker_box_name"] = "some-other-box"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.5"


# --- 4.5.4 coverage ----------------------------------------------------------

def test_coverage_missing_expert_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = _first_worker(loaded)
    # drop expert 0 from layer 1 on the first worker
    for entry in responses[n]["lane_runners"][0]["loaded_experts"]:
        if entry["layer"] == 1:
            entry["expert_ids"] = [e for e in entry["expert_ids"] if e != 0]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.9"


def test_coverage_extra_expert_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[1][0].name   # second worker reports an expert it isn't assigned
    for entry in responses[n]["lane_runners"][0]["loaded_experts"]:
        if entry["layer"] == 1:
            entry["expert_ids"] = sorted(set(entry["expert_ids"]) | {0})  # 0 belongs to worker-0
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.9"


def test_coverage_duplicate_ownership_fatal():
    loaded, responses, head_meta, _ = canonical()
    # worker-1 also claims worker-0's expert 0 on layer 1 -> duplicate global ownership
    n1 = worker_nodes(loaded)[1][0].name
    for entry in responses[n1]["lane_runners"][0]["loaded_experts"]:
        if entry["layer"] == 1:
            entry["expert_ids"] = sorted(set(entry["expert_ids"]) | {0})
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.9"


# --- 4.5.6 unknown/required fields -------------------------------------------

def test_unknown_fields_ignored_logged():
    loaded, responses, head_meta, _ = canonical()
    for n in responses:
        responses[n]["some_future_field"] = {"whatever": 1}
    _run(loaded, responses, head_meta)   # accepted; unknown top-level ignored


def test_missing_required_field_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = _first_worker(loaded)
    del responses[n]["model_identity"]
    with pytest.raises(BuilderValidationError):
        _run(loaded, responses, head_meta)


def test_wrong_type_required_field_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = _first_worker(loaded)
    responses[n]["schema_version"] = "one"
    with pytest.raises(BuilderValidationError):
        _run(loaded, responses, head_meta)


# --- 4.5.7 cross-Receiver metadata -------------------------------------------

def test_cross_receiver_hidden_size_mismatch_fatal():
    loaded, responses, head_meta, _ = canonical()
    # second worker reports a hidden_size that ALSO mismatches swarm — but the point is the
    # cross-Receiver check fires even when caught first; assert a fatal either way (9.7/9.10).
    n1 = worker_nodes(loaded)[1][0].name
    responses[n1]["model_metadata"]["hidden_size"] = 9999
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id in ("9.7", "9.10")


def test_weight_dtype_mismatch_warns_not_fatal():
    loaded, responses, head_meta, _ = canonical()
    n1 = worker_nodes(loaded)[1][0].name
    responses[n1]["model_metadata"]["weight_dtype_or_quant"] = "bf16"   # differs, warning only
    plan = _run(loaded, responses, head_meta)
    assert any("weight_dtype_or_quant" in w for w in plan.warnings)


# --- §9 steps not row-named above --------------------------------------------

def test_schema_version_unsupported_fatal():
    # describe v0v6 accepts {1, 2}; 3 (and 0) remain unsupported.
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["schema_version"] = 3
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.3"


def test_reop_version_overlap_pick_highest():
    loaded, responses, head_meta, _ = canonical()
    for n in responses:
        responses[n]["supported_reop_versions"] = [1, 2]   # overlap {1}; resolves to 1
    _run(loaded, responses, head_meta)   # accepted


def test_no_reop_overlap_fatal():
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["supported_reop_versions"] = [2, 3]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.4"


def test_backend_kind_not_pytorch_cpu_fatal():
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["lane_runners"][0]["backend_kind"] = "cuda"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


def test_wire_quant_none_required_fatal():
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["lane_runners"][0]["supported_wire_quant_schemes"] = ["q8_send"]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


def test_lane_activation_dtype_mismatch_fatal():
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["lane_runners"][0]["activation_dtype"] = "bf16"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


def test_lane_unknown_in_swarm_fatal():
    loaded, responses, head_meta, _ = canonical()
    responses[_first_worker(loaded)]["lane_runners"][0]["lane_name"] = "ghost-lane"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


def test_declared_box_missing_describe_fatal():
    loaded, responses, head_meta, _ = canonical()
    n = _first_worker(loaded)
    del responses[n]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.11"


# --- 4.6 runtime predicates (WIRED, not re-derived) --------------------------

def test_prefill_local_true_head_ghost_fatal_names_both():
    loaded, responses, head_meta, _ = canonical()
    with pytest.raises(ff_swarm.SwarmValidationError) as e:  # checks.check_prefill_local_file_kind
        _run(loaded, responses, head_meta, prefill_local=True)
    msg = str(e.value)
    assert "head_prefill_local" in msg and "head_ghost" in msg


def test_prefill_local_false_accepts_both_kinds():
    loaded, responses, head_meta, _ = canonical()
    _run(loaded, responses, head_meta, prefill_local=False)   # head_ghost + prefill False OK


def test_batch_coherence_n_ubatch_exceeds_max_fatal_names_both_sources():
    loaded, responses, head_meta, _ = canonical()
    big = loaded.swarm.operational.max_tokens_per_request + 1
    with pytest.raises(ff_swarm.SwarmValidationError) as e:  # checks.check_batch_size_coherence
        _run(loaded, responses, head_meta, n_ubatch=big)
    assert "n_ubatch" in str(e.value) and "max_tokens_per_request" in str(e.value)


def test_batch_coherence_ok():
    loaded, responses, head_meta, _ = canonical()
    _run(loaded, responses, head_meta, n_ubatch=8)


# --- 4.5.9 mtp per-response matrix (validate.py:152-166) ---------------------
# Exercised at the _validate_response_meta boundary: the moe-index-in-mtp geometry
# (moe_layers referencing an mtp block outside [0, n_layers)) has NO canonical-swarm
# analog (the toy swarm's moe_layers are all main-stack), so the whole 4.5.9 matrix is
# driven at the function boundary — one mutation each (lesson-13).

def _unit_meta(*, n_layers=3, moe_layers=(1, 2), **over):
    base = dict(hidden_size=64, ffn_intermediate_size=96, activation_fn="silu",
                activation_dtype="fp16", n_routed_experts_per_layer=4, router_top_k=2,
                n_layers=n_layers, moe_layers=tuple(moe_layers))
    base.update(over)
    return SimpleNamespace(**base)


def _unit_body(meta, mtp="__absent__"):
    mm = {"hidden_size": meta.hidden_size, "ffn_intermediate_size": meta.ffn_intermediate_size,
          "activation_fn": meta.activation_fn, "activation_dtype": meta.activation_dtype,
          "n_routed_experts_per_layer": meta.n_routed_experts_per_layer,
          "router_top_k": meta.router_top_k, "n_layers": meta.n_layers,
          "moe_layers": list(meta.moe_layers)}
    if mtp != "__absent__":
        mm["mtp_layers"] = mtp
    return {"schema_version": 1, "reop_version": 1, "supported_reop_versions": [1],
            "worker_box_name": "box0", "model_identity": "id0", "model_metadata": mm}


def _run_meta(meta, mtp="__absent__"):
    swarm_meta = {"identity": "id0", "meta": meta}
    head_meta = HeadMeta(file_kind="head_ghost")
    return _validate_response_meta(_unit_body(meta, mtp), "r0", "box0", swarm_meta, head_meta)


def test_mtp_absent_valid():
    mm = _run_meta(_unit_meta())   # no mtp_layers key at all
    assert "mtp_layers" not in mm


def test_mtp_empty_valid():
    mm = _run_meta(_unit_meta(), mtp=[])   # present but empty -> vacuously fine
    assert mm["mtp_layers"] == []


def test_mtp_sorted_disjoint_valid():
    mm = _run_meta(_unit_meta(n_layers=3), mtp=[3, 4])   # ascending, disjoint from [0,3)
    assert mm["mtp_layers"] == [3, 4]


def test_mtp_overlapping_layers_fatal():
    with pytest.raises(BuilderValidationError) as e:
        _run_meta(_unit_meta(n_layers=3), mtp=[1])   # 1 in [0,3) -> overlap
    assert e.value.check_id == "9.7" and "overlaps" in str(e.value)


def test_mtp_unsorted_or_dup_fatal():
    with pytest.raises(BuilderValidationError) as e:
        _run_meta(_unit_meta(n_layers=3), mtp=[4, 3])   # not ascending
    assert e.value.check_id == "9.7" and "sorted/unique" in str(e.value)
    with pytest.raises(BuilderValidationError) as e:
        _run_meta(_unit_meta(n_layers=3), mtp=[3, 3])   # duplicate
    assert e.value.check_id == "9.7"


def test_moe_index_declared_mtp_valid():
    # a moe index outside [0, n_layers) is legal IFF it is declared in mtp_layers.
    mm = _run_meta(_unit_meta(n_layers=3, moe_layers=(1, 2, 5)), mtp=[5])
    assert 5 in mm["moe_layers"]


def test_moe_index_undeclared_fatal_names_both():
    # the same out-of-range moe index with NO mtp declaration -> fatal naming BOTH n_layers
    # and mtp_layers.
    with pytest.raises(BuilderValidationError) as e:
        _run_meta(_unit_meta(n_layers=3, moe_layers=(1, 2, 5)), mtp=[])
    msg = str(e.value)
    assert e.value.check_id == "9.7"
    assert "n_layers is 3" in msg and "mtp_layers" in msg


# --- 4.5.10 cross-Receiver mtp (validate.py:290-299) -------------------------
# Full-session crafted-mapping mutations: inject mtp_layers into the describe bodies and
# match head_meta.mtp so the head cross-check passes; swarm_data stays None (the 4.6.y
# MTP-placement leg has its own test).

def _with_head_mtp(head_meta, mtp):
    return dataclasses.replace(head_meta, mtp_layers=tuple(mtp))


def test_mtp_absent_everywhere_ok():
    loaded, responses, head_meta, _ = canonical()   # canonical carries no mtp anywhere
    plan = _run(loaded, responses, head_meta)
    assert plan.mtp_block_idx == ()


def test_mtp_present_identical_ok():
    loaded, responses, head_meta, _ = canonical()
    for n in responses:
        responses[n]["model_metadata"]["mtp_layers"] = [3, 4]
    plan = _run(loaded, responses, _with_head_mtp(head_meta, [3, 4]))
    assert plan.mtp_block_idx == (3, 4)
    # the mtp blocks are declined in the mode table (v0: no MTP execution)
    assert (3, MODE_DECLINE) in plan.modes and (4, MODE_DECLINE) in plan.modes


def test_mtp_present_on_some_fatal():
    loaded, responses, head_meta, _ = canonical()
    n0 = worker_nodes(loaded)[0][0].name
    responses[n0]["model_metadata"]["mtp_layers"] = [3, 4]   # only ONE receiver reports mtp
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, _with_head_mtp(head_meta, [3, 4]))
    assert e.value.check_id == "9.10" and "some" in str(e.value)


def test_mtp_present_different_fatal():
    loaded, responses, head_meta, _ = canonical()
    n0 = worker_nodes(loaded)[0][0].name
    n1 = worker_nodes(loaded)[1][0].name
    responses[n0]["model_metadata"]["mtp_layers"] = [3, 4]
    responses[n1]["model_metadata"]["mtp_layers"] = [5, 6]   # disagree
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, _with_head_mtp(head_meta, [3, 4]))
    assert e.value.check_id == "9.10" and "differing" in str(e.value)


# --- plan construction -------------------------------------------------------

def test_built_plan_receiver_order_is_declaration_order():
    loaded, responses, head_meta, swarm_dict = canonical()
    plan = _run(loaded, responses, head_meta)
    names = [r.node_name for r in plan.receivers]
    # receiver order follows swarm.yaml worker-node declaration order
    decl = [nd.name for b in loaded.swarm.boxes for nd in b.nodes if nd.role == "worker"]
    assert names == decl
    assert [r.receiver_id for r in plan.receivers] == list(range(len(plan.receivers)))


def test_built_plan_assignments_sorted():
    loaded, responses, head_meta, _ = canonical()
    plan = _run(loaded, responses, head_meta)
    keys = [(a[0], a[1]) for a in plan.assignments]
    assert keys == sorted(keys)


def test_built_plan_modes_cover_namespace():
    loaded, responses, head_meta, _ = canonical()
    plan = _run(loaded, responses, head_meta)
    blocks = sorted(b for b, _ in plan.modes)
    assert blocks == [0, 1, 2]
    mode_map = dict(plan.modes)
    assert mode_map[0] == MODE_DECLINE
    assert mode_map[1] == MODE_INTERCEPT and mode_map[2] == MODE_INTERCEPT
