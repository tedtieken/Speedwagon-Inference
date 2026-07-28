"""upstream 4.6.1 (canonical examples validate) + safe-YAML."""

from __future__ import annotations

import pytest

import ff_swarm
from ff_swarm import SwarmValidationError, E_YAML

from _helpers import fixture


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_example_yaml_validates(n):
    res = ff_swarm.load_swarm(fixture(f"example{n}.yaml"))
    assert isinstance(res, ff_swarm.LoadResult)


def test_example5_operational_defaults_applied():
    # Example 5 has no operational section -> all defaults materialize.
    res = ff_swarm.load_swarm(fixture("example5.yaml"))
    assert res.swarm.operational.reop_timeout_ms == 1000
    assert res.swarm.operational.prefill_local is False
    assert res.swarm.operational.max_tokens_per_request == 8192


def test_example1_head_only_shape():
    res = ff_swarm.load_swarm(fixture("example1.yaml"))
    assert res.placement.assignments == {}
    assert set(res.placement.layer_modes.keys()) == set(range(48))
    # the single head node has no transport
    head = res.swarm.boxes[0].nodes[0]
    assert head.role == "head"
    assert head.transport is None


def test_example4_warnings_empty():
    for n in (1, 2, 3, 4, 5):
        res = ff_swarm.load_swarm(fixture(f"example{n}.yaml"))
        assert res.warnings == [], f"example{n} produced warnings: {res.warnings}"


def test_safe_yaml_hostile_tag_rejected():
    with pytest.raises(SwarmValidationError) as ei:
        ff_swarm.load_swarm(fixture("hostile.yaml"))
    assert any(i.code == E_YAML for i in ei.value.issues)


def test_load_accepts_str_and_path():
    p = fixture("example1.yaml")
    r_path = ff_swarm.load_swarm(p)
    r_str = ff_swarm.load_swarm(str(p))
    assert isinstance(r_path, ff_swarm.LoadResult)
    assert isinstance(r_str, ff_swarm.LoadResult)
