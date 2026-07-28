"""upstream 4.6.5 (reserved dynamic) + §10 schema-level structural rules."""

from __future__ import annotations

import pytest

from ff_swarm import (
    SwarmValidationError,
    E_BACKEND_UNKNOWN,
    E_DYNAMIC_RESERVED,
    E_HEAD_COUNT,
    E_METADATA,
    E_MTP_PLACEMENT,
    E_NAME_DUP,
    E_OPERATIONAL,
    E_RESERVED,
    E_REQUIRED,
    E_SCHEMA_VERSION,
    E_WORKER_SHAPE,
    W_UNKNOWN_KEY,
    validate,
)

from _helpers import LANE, base, base_two_worker

WORKER = 1


def _codes(exc):
    return [i.code for i in exc.value.issues]


def _raises(d):
    with pytest.raises(SwarmValidationError) as ei:
        validate(d)
    return ei


def test_dynamic_mode_rejected():
    d = base()
    d["placement"]["rules"][1]["mode"] = "dynamic"
    ei = _raises(d)
    assert E_DYNAMIC_RESERVED in _codes(ei)
    assert any(i.code == E_DYNAMIC_RESERVED and "reserved" in i.message.lower()
               for i in ei.value.issues)


def test_dynamic_on_mtp_index_reports_reserved():
    # A dynamic rule targeting a DECLARED MTP index reports the reserved-mode
    # error, NOT the MTP scope error (check-order pin, hld §(c) phase 3).
    # layer 48 must be declared via mtp_layers so the two checks genuinely
    # compete; without the declaration E_MTP_PLACEMENT can never fire and the
    # ordering assertion below would be vacuous.
    d = base()
    d["placement"]["rules"].append({"layer": 48, "mode": "dynamic"})
    with pytest.raises(SwarmValidationError) as ei:
        validate(d, mtp_layers=[48])
    assert E_DYNAMIC_RESERVED in _codes(ei)
    assert E_MTP_PLACEMENT not in _codes(ei)


@pytest.mark.parametrize("field", ["device_id", "tier", "vram_budget_mb", "priority"])
def test_reserved_lane_fields_rejected(field):
    d = base()
    d["boxes"][0]["nodes"][WORKER]["lanes"][0][field] = 0 if field != "tier" else "ram"
    ei = _raises(d)
    assert E_RESERVED in _codes(ei)
    assert any(i.code == E_RESERVED and field in i.message for i in ei.value.issues)


def test_planner_hints_rejected():
    d = base()
    d["operational"]["planner_hints"] = {"rebalance_interval_ms": 100}
    ei = _raises(d)
    assert E_RESERVED in _codes(ei)


def test_wrong_typed_field_rejected():
    # swarm_version must be a positive integer, not a string -> E_TYPE.
    from ff_swarm import E_TYPE
    d = base()
    d["swarm_version"] = "one"
    ei = _raises(d)
    assert E_TYPE in _codes(ei)


def test_schema_version_nonzero_rejected():
    d = base()
    d["schema_version"] = 1
    ei = _raises(d)
    assert E_SCHEMA_VERSION in _codes(ei)


def test_unknown_toplevel_key_warns_not_rejects():
    d = base()
    d["future_thing"] = {"whatever": 1}
    res = validate(d)  # no raise
    assert any(w.code == W_UNKNOWN_KEY for w in res.warnings)


@pytest.mark.parametrize("key", ["model", "boxes", "placement", "swarm_version", "schema_version"])
def test_missing_required_toplevel_key_fails(key):
    d = base()
    del d[key]
    ei = _raises(d)
    assert E_REQUIRED in _codes(ei)


def test_two_head_nodes_rejected():
    d = base()
    d["boxes"][0]["nodes"].append({"name": "the-reference-workstation-head-2", "role": "head"})
    ei = _raises(d)
    assert E_HEAD_COUNT in _codes(ei)


def test_zero_head_nodes_rejected():
    d = base()
    # drop the head node; the box still has the worker
    d["boxes"][0]["nodes"] = [n for n in d["boxes"][0]["nodes"] if n["role"] != "head"]
    ei = _raises(d)
    assert E_HEAD_COUNT in _codes(ei)


def test_duplicate_node_names_across_boxes_rejected():
    d = base_two_worker()
    d["boxes"][1]["nodes"][0]["name"] = "the-reference-workstation-worker"  # collides with box 0's worker
    ei = _raises(d)
    assert E_NAME_DUP in _codes(ei)


def test_duplicate_lane_names_rejected():
    d = base_two_worker()
    d["boxes"][1]["nodes"][0]["lanes"][0]["name"] = LANE  # collides with the-reference-workstation lane
    ei = _raises(d)
    assert E_NAME_DUP in _codes(ei)


def test_duplicate_box_names_rejected():
    d = base_two_worker()
    d["boxes"][1]["name"] = "the-reference-workstation"
    ei = _raises(d)
    assert E_NAME_DUP in _codes(ei)


def test_two_lanes_on_worker_rejected_v0():
    d = base()
    d["boxes"][0]["nodes"][WORKER]["lanes"].append(
        {"name": "the-reference-workstation-worker-lane-1-cpu", "backend": "pytorch_cpu"})
    ei = _raises(d)
    assert E_WORKER_SHAPE in _codes(ei)


def test_lanes_on_head_rejected():
    d = base()
    d["boxes"][0]["nodes"][0]["lanes"] = [{"name": "head-lane-0", "backend": "pytorch_cpu"}]
    ei = _raises(d)
    assert E_WORKER_SHAPE in _codes(ei)


def test_unknown_backend_rejected():
    d = base()
    d["boxes"][0]["nodes"][WORKER]["lanes"][0]["backend"] = "cuda"
    ei = _raises(d)
    assert E_BACKEND_UNKNOWN in _codes(ei)


def test_bad_activation_fn_rejected():
    # todo-2-4: relu is now a VALID activation (smallthinker reglu MoE-FFN branch); the
    # enum is silu|gelu|relu. Use an out-of-set value to exercise the E_METADATA branch.
    d = base()
    d["model"]["metadata"]["activation_fn"] = "tanh"
    ei = _raises(d)
    assert E_METADATA in _codes(ei)


def test_relu_activation_fn_accepted():
    # P-SWM-1 (todo-2-4): relu accepted (was rejected pre-2-4); the widened swarm enum
    # (validate.py:241). An otherwise-valid swarm with activation_fn=relu validates cleanly
    # (validate() raises on ANY issue, so no raise == relu accepted).
    d = base()
    d["model"]["metadata"]["activation_fn"] = "relu"
    validate(d)   # must not raise


def test_bad_activation_dtype_rejected():
    d = base()
    d["model"]["metadata"]["activation_dtype"] = "int4"
    ei = _raises(d)
    assert E_METADATA in _codes(ei)


def test_moe_layers_dup_or_out_of_range_rejected():
    d = base()
    d["model"]["metadata"]["moe_layers"] = [1, 1, 2]  # duplicate
    assert E_METADATA in _codes(_raises(d))
    d2 = base()
    d2["model"]["metadata"]["moe_layers"] = [1, 2, 99]  # out of [0, n_layers)
    assert E_METADATA in _codes(_raises(d2))


def test_nonpositive_metadata_rejected():
    d = base()
    d["model"]["metadata"]["hidden_size"] = 0
    assert E_METADATA in _codes(_raises(d))
    d2 = base()
    d2["model"]["metadata"]["n_layers"] = -1
    assert E_METADATA in _codes(_raises(d2))


def test_negative_operational_rejected():
    d = base()
    d["operational"]["reop_timeout_ms"] = -1
    ei = _raises(d)
    assert E_OPERATIONAL in _codes(ei)


def test_prefill_local_nonbool_rejected():
    d = base()
    d["operational"]["prefill_local"] = "yes"
    ei = _raises(d)
    assert E_OPERATIONAL in _codes(ei)
