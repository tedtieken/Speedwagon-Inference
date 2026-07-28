"""upstream 4.6.3 (expert coverage) + layer coverage + moe cross-check + selectors."""

from __future__ import annotations

import pytest

import ff_swarm
from ff_swarm import (
    SwarmValidationError,
    E_EXPERT_COVERAGE,
    E_EXPERTS_BLOCK,
    E_LANE_UNKNOWN,
    E_LAYER_COVERAGE,
    E_LAYER_UNKNOWN,
    E_MOE_CROSSCHECK,
    E_SELECTOR,
    validate,
)

from _helpers import LANE, base, clone


def _codes(exc):
    return [i.code for i in exc.value.issues]


def _validate_raises(d):
    with pytest.raises(SwarmValidationError) as ei:
        validate(d)
    return ei


# --- expert coverage (4.6.3) -------------------------------------------------


def test_expert_gap_fails():
    d = base()
    d["placement"]["rules"][1]["experts"] = [
        {"expert_range": [0, 62], "lane": LANE},
        {"expert_range": [64, 127], "lane": LANE},
    ]
    ei = _validate_raises(d)
    assert E_EXPERT_COVERAGE in _codes(ei)
    assert any("63" in i.message and i.code == E_EXPERT_COVERAGE for i in ei.value.issues)


def test_expert_overlap_fails():
    d = base()
    d["placement"]["rules"][1]["experts"] = [
        {"expert_range": [0, 63], "lane": LANE},
        {"expert_range": [63, 127], "lane": LANE},
    ]
    ei = _validate_raises(d)
    assert E_EXPERT_COVERAGE in _codes(ei)


# --- layer coverage ----------------------------------------------------------


def test_layer_gap_fails():
    d = base()
    d["placement"]["rules"][1]["layer_range"] = [1, 46]  # 47 uncovered
    ei = _validate_raises(d)
    assert E_LAYER_COVERAGE in _codes(ei)


def test_layer_overlap_fails():
    d = base()
    d["placement"]["rules"].append(
        {"layer": 5, "mode": "intercept", "experts": [{"expert_range": [0, 127], "lane": LANE}]}
    )
    ei = _validate_raises(d)
    assert E_LAYER_COVERAGE in _codes(ei)


def test_layer_out_of_range_fails():
    d = base()
    d["placement"]["rules"].append(
        {"layer": 99, "mode": "intercept", "experts": [{"expert_range": [0, 127], "lane": LANE}]}
    )
    ei = _validate_raises(d)
    assert E_LAYER_UNKNOWN in _codes(ei)


# --- moe cross-check ---------------------------------------------------------


def test_dense_on_moe_layer_fails():
    d = base()
    # layer 1 is in moe_layers; place it dense
    d["placement"]["rules"] = [
        {"layer": 0, "mode": "dense"},
        {"layer": 1, "mode": "dense"},
        {"layer_range": [2, 47], "mode": "intercept",
         "experts": [{"expert_range": [0, 127], "lane": LANE}]},
    ]
    ei = _validate_raises(d)
    assert E_MOE_CROSSCHECK in _codes(ei)
    assert any("moe_layers" in i.message and "dense" in i.message for i in ei.value.issues)


def test_intercept_on_non_moe_layer_fails():
    d = base()
    # layer 0 is NOT in moe_layers; intercept it
    d["placement"]["rules"] = [
        {"layer_range": [0, 47], "mode": "intercept",
         "experts": [{"expert_range": [0, 127], "lane": LANE}]},
    ]
    ei = _validate_raises(d)
    assert E_MOE_CROSSCHECK in _codes(ei)


def test_decline_on_non_moe_layer_fails():
    d = base()
    d["placement"]["rules"] = [
        {"layer": 0, "mode": "decline"},
        {"layer_range": [1, 47], "mode": "intercept",
         "experts": [{"expert_range": [0, 127], "lane": LANE}]},
    ]
    ei = _validate_raises(d)
    assert E_MOE_CROSSCHECK in _codes(ei)


# --- experts block presence --------------------------------------------------


def test_experts_block_on_dense_fails():
    d = base()
    d["placement"]["rules"][0] = {"layer": 0, "mode": "dense",
                                  "experts": [{"expert_range": [0, 127], "lane": LANE}]}
    ei = _validate_raises(d)
    assert E_EXPERTS_BLOCK in _codes(ei)


def test_experts_block_on_decline_fails():
    d = base()
    d["placement"]["rules"] = [
        {"layer": 0, "mode": "dense"},
        {"layer": 1, "mode": "decline", "experts": [{"expert_range": [0, 127], "lane": LANE}]},
        {"layer_range": [2, 47], "mode": "intercept",
         "experts": [{"expert_range": [0, 127], "lane": LANE}]},
    ]
    ei = _validate_raises(d)
    assert E_EXPERTS_BLOCK in _codes(ei)


def test_intercept_without_experts_fails():
    d = base()
    del d["placement"]["rules"][1]["experts"]
    ei = _validate_raises(d)
    assert E_EXPERTS_BLOCK in _codes(ei)


# --- lane FK -----------------------------------------------------------------


def test_lane_fk_unresolved_fails():
    d = base()
    d["placement"]["rules"][1]["experts"] = [{"expert_range": [0, 127], "lane": "nonexistent-lane"}]
    ei = _validate_raises(d)
    assert E_LANE_UNKNOWN in _codes(ei)


# --- layer selector errors ---------------------------------------------------


def test_two_layer_selectors_fails():
    d = base()
    d["placement"]["rules"][0] = {"layer": 0, "layer_range": [0, 0], "mode": "dense"}
    ei = _validate_raises(d)
    assert E_SELECTOR in _codes(ei)


def test_no_layer_selector_fails():
    d = base()
    d["placement"]["rules"][0] = {"mode": "dense"}
    ei = _validate_raises(d)
    assert E_SELECTOR in _codes(ei)


def test_bad_layer_range_order_fails():
    d = base()
    d["placement"]["rules"][1]["layer_range"] = [47, 1]
    ei = _validate_raises(d)
    assert E_SELECTOR in _codes(ei)


def test_two_expert_selectors_fails():
    d = base()
    d["placement"]["rules"][1]["experts"] = [
        {"expert_range": [0, 127], "expert_ids": [0], "lane": LANE},
    ]
    ei = _validate_raises(d)
    assert E_SELECTOR in _codes(ei)
