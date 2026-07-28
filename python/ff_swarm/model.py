"""Typed model for a validated swarm.yaml (defaults applied).

Frozen dataclasses only. Endpoints normalize to ``EndpointPair(bind, connect)``
even when written in scalar form (swarm_yaml §5 "Endpoint forms"). ``num_threads``
is deliberately NOT materialized at parse time (edge E1): the §5 default is
``os.cpu_count()`` *on the worker machine*, which the head-side Builder cannot
know — ff-worker (T7) resolves ``None`` at startup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelMetadata:
    hidden_size: int
    ffn_intermediate_size: int
    activation_fn: str
    activation_dtype: str
    weight_dtype_or_quant: str
    n_layers: int
    n_routed_experts_per_layer: int
    n_shared_experts_per_layer: int
    router_top_k: int
    moe_layers: tuple[int, ...]
    # SI-029 / F4: per-layer declared FFN layout (layer_idx -> ffn_layout token), or None
    # when the swarm omits it. Load-bearing: ff-split cross-checks the DECLARED layout
    # against the CLASSIFIED-from-source layout and fails fast on disagreement (naming both
    # values) rather than syntax-checking it and discarding it.
    ffn_layout_by_layer: Optional[dict[int, str]] = None


@dataclass(frozen=True)
class ModelSection:
    identity: str
    head_path: str          # "" in load_mode=live when omitted (SI-018: not required live)
    shard_root: str         # "" in load_mode=live when omitted (workers that need shards still fail fast at bringup)
    metadata: ModelMetadata
    full_model_path: Optional[str] = None
    # todo-2-5 (SI-018): explicit load mode — "split" (default; the offline `ff split`
    # artifact path, byte-for-byte the prior behavior) or "live" (the head live-loads the
    # stock `.gguf` at model.full_model_path and synthesizes ghost/split decisions at load).
    # NEVER inferred from a file suffix — a typo must not silently select weaker validation.
    load_mode: str = "split"


@dataclass(frozen=True)
class EndpointPair:
    bind: str
    connect: str


@dataclass(frozen=True)
class Transport:
    management: EndpointPair
    reop: EndpointPair
    preload: EndpointPair


@dataclass(frozen=True)
class Lane:
    name: str
    backend: str
    num_threads: Optional[int] = None  # E1: None means "resolve on the worker"
    device_id: Optional[int] = None    # GPU-kind lanes only (T20 D-121 (device_id un-reserved lift)); None on CPU lanes


@dataclass(frozen=True)
class Node:
    name: str
    role: str  # "head" | "worker"
    transport: Optional[Transport] = None
    lanes: tuple[Lane, ...] = ()
    shard_root: Optional[str] = None  # overrides model.shard_root when present

    def effective_shard_root(self, model_shard_root: str) -> str:
        """Resolve the shard root for this Node (swarm_yaml §5): the Node's own
        ``shard_root`` if declared, else the global ``model.shard_root``."""
        return self.shard_root if self.shard_root is not None else model_shard_root


@dataclass(frozen=True)
class Box:
    name: str
    nodes: tuple[Node, ...]
    notes: Optional[str] = None


@dataclass(frozen=True)
class ExpertAssignment:
    lane: str
    expert_ids: tuple[int, ...]


@dataclass(frozen=True)
class PlacementRule:
    mode: str  # "dense" | "decline" | "intercept" (dynamic is rejected)
    layers: tuple[int, ...]  # expanded from the rule's layer selector
    experts: tuple[ExpertAssignment, ...] = ()


@dataclass(frozen=True)
class Operational:
    reop_timeout_ms: int = 1000
    max_tokens_per_request: int = 8192
    max_assignments_per_request: int = 65536
    max_preload_experts: int = 1024
    prefill_local: bool = False


@dataclass(frozen=True)
class Swarm:
    swarm_version: int
    schema_version: int
    model: ModelSection
    boxes: tuple[Box, ...]
    placement: tuple[PlacementRule, ...]
    operational: Operational
