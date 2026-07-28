"""upstream 4.6.2 (rule expansion) + H7/E4 (one code path, deterministic sort)."""

from __future__ import annotations

import pytest

import ff_swarm
from ff_swarm import SwarmValidationError, assignments_for_node, validate

from _helpers import LANE, MAC_LANE, base, base_two_worker, clone, fixture


def test_example4_expansion_matches_spec():
    res = ff_swarm.load_swarm(fixture("example4.yaml"))
    a = res.placement.assignments
    # layer 0 is dense; layers 1..47 intercept, experts 0..63 -> the-reference-workstation, 64..127 -> mac
    assert res.placement.layer_modes[0] == "dense"
    assert len(a) == 47 * 128
    for layer in range(1, 48):
        for e in range(0, 64):
            assert a[(layer, e)] == "the-reference-workstation-worker-lane-0-cpu"
        for e in range(64, 128):
            assert a[(layer, e)] == "mac-worker-lane-0-cpu"


def test_layer_ids_and_expert_ids_selectors():
    d = base()
    # cover layers with a non-contiguous list + mixed expert selectors
    d["placement"]["rules"] = [
        {"layer": 0, "mode": "dense"},
        {"layer_ids": list(range(1, 48)), "mode": "intercept",
         "experts": [
             {"expert_ids": [0, 2, 4], "lane": LANE},
             {"expert_range": [5, 127], "lane": LANE},
             {"expert_ids": [1, 3], "lane": LANE},
         ]},
    ]
    res = validate(d)
    assert len(res.placement.assignments) == 47 * 128


def test_single_layer_selector():
    d = base()
    d["model"]["metadata"]["n_layers"] = 2
    d["model"]["metadata"]["moe_layers"] = [1]
    d["placement"]["rules"] = [
        {"layer": 0, "mode": "dense"},
        {"layer": 1, "mode": "intercept", "experts": [{"expert_range": [0, 127], "lane": LANE}]},
    ]
    res = validate(d)
    assert res.placement.layer_modes == {0: "dense", 1: "intercept"}


def test_expansion_deterministic_sorted():
    res = ff_swarm.load_swarm(fixture("example4.yaml"))
    pairs = assignments_for_node(res, "the-reference-workstation-worker")
    assert pairs == sorted(pairs)


def test_worker_derivation_equals_builder_expansion():
    res = ff_swarm.load_swarm(fixture("example4.yaml"))
    derived = assignments_for_node(res, "the-reference-workstation-worker")
    from_map = sorted(k for k, lane in res.placement.assignments.items() if lane == LANE)
    assert derived == from_map
    # example 3: mac-worker owns all 47*128 pairs
    res3 = ff_swarm.load_swarm(fixture("example3.yaml"))
    assert len(assignments_for_node(res3, "mac-worker")) == 47 * 128


def test_assignments_for_head_node_raises():
    res = ff_swarm.load_swarm(fixture("example4.yaml"))
    with pytest.raises(SwarmValidationError):
        assignments_for_node(res, "the-reference-workstation-head")


def test_assignments_for_unknown_node_raises():
    res = ff_swarm.load_swarm(fixture("example4.yaml"))
    with pytest.raises(SwarmValidationError):
        assignments_for_node(res, "no-such-node")
