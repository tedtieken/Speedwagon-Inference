"""Worker-side assignment derivation (swarm_yaml §9 step 5, §13).

``assignments_for_node`` is a *filter* over the canonical
``LoadResult.placement.assignments`` map — never a re-derivation (hld H7). Because
the Builder and the worker read the same map, their expansions match by
construction; the equality is also tested (test_rule_expansion).
"""

from __future__ import annotations

from .errors import E_LANE_UNKNOWN, SwarmIssue, SwarmValidationError


def assignments_for_node(result, node_name: str) -> list:
    """Return the sorted ``(layer, expert_id)`` tuples the node's lanes own.

    ff-worker ``--from-swarm --as <node>`` derivation. Unknown node name or a
    head node (which owns no lanes — asking is a caller bug, hld §f) raises
    SwarmValidationError; a worker whose lanes received no assignments returns []
    (legal-but-odd).
    """
    node = None
    for box in result.swarm.boxes:
        for n in box.nodes:
            if n.name == node_name:
                node = n
                break
        if node is not None:
            break

    if node is None:
        raise SwarmValidationError([SwarmIssue(
            E_LANE_UNKNOWN, node_name, f"no node named {node_name!r} in this swarm")])
    if node.role == "head":
        raise SwarmValidationError([SwarmIssue(
            E_LANE_UNKNOWN, node_name,
            f"node {node_name!r} is a head node and owns no lanes/assignments")])

    lane_names = {lane.name for lane in node.lanes}
    pairs = [key for key, lane in result.placement.assignments.items() if lane in lane_names]
    return sorted(pairs)
