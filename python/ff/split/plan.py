"""Source-only canonical split plan (ff-split v0v10).

The plan has one boundary: every admitted routed expert role is ghosted in the
head and emitted in the complete expert bank.  Deployment placement is not an
input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BLK_RE = re.compile(r"^blk\.(\d+)\.")


@dataclass(frozen=True)
class ShardSpec:
    layer: int
    expert_id: int


@dataclass
class SplitPlan:
    file_kind: str
    routed_layers: list
    ghost_layers: list
    head_real_names: list
    ghost_names: list
    shards: list
    n_experts: int
    real_tensor_count: int = 0
    ghost_source_names: dict = field(default_factory=dict)

    # Compatibility aliases for callers that render a plan.  Canonical artifacts
    # have no deployment modes and no prefill/full-head branch.
    prefill_local: bool = False
    intercept_layers: list = field(default_factory=list)
    decline_layers: list = field(default_factory=list)
    dense_layers: list = field(default_factory=list)
    layer_modes: dict = field(default_factory=dict)


def _layer_of(name: str):
    m = _BLK_RE.match(name)
    return int(m.group(1)) if m else None


def build_plan(reader, classification, layer_modes=None, prefill_local=None) -> SplitPlan:
    """Build the canonical source-only plan.

    ``layer_modes`` and ``prefill_local`` are accepted only to produce a clear
    library-level migration error; canonical planning never consumes them.
    """
    if layer_modes not in (None, {}):
        raise ValueError("canonical split does not accept placement layer modes")
    if prefill_local not in (None, False):
        raise ValueError("canonical split has no prefill/full-head mode")

    routed_source = set()
    for names in classification.routed_names.values():
        routed_source.update(names)
    for names in classification.bias_names.values():
        routed_source.update(names)

    head_real_names = []
    ghost_names = []
    ghost_source_names = {}
    for tensor in reader.tensors:
        name = tensor.name
        if name in routed_source:
            layer = _layer_of(name)
            ghost_names.append(name)
            ghost_source_names[name] = layer
        else:
            head_real_names.append(name)

    routed_layers = sorted(classification.moe_layers)
    shards = [
        ShardSpec(layer, expert)
        for layer in routed_layers
        for expert in range(classification.n_experts)
    ]

    return SplitPlan(
        file_kind="head_ghost",
        routed_layers=routed_layers,
        ghost_layers=routed_layers,
        head_real_names=head_real_names,
        ghost_names=ghost_names,
        shards=shards,
        n_experts=classification.n_experts,
        real_tensor_count=len(head_real_names),
        ghost_source_names=ghost_source_names,
        intercept_layers=routed_layers,
    )
