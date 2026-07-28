"""ff_swarm — the shared swarm.yaml schema/validation library.

Consumed with identical expansion by ff-split (T4), the Builder (T9), and
ff-worker (T7). Imports nothing from ff/ff_worker/ff_backends: all dependency
arrows point inward to this package (arch.md — no circularity).

Public API (the compatibility surface later todos build against):

    load_swarm(source, *, mtp_layers=None) -> LoadResult
    validate(data, *, mtp_layers=None)     -> LoadResult
    assignments_for_node(result, node)     -> list[(layer, expert_id)]
    checks.check_prefill_local_file_kind / checks.check_batch_size_coherence
    LoadResult, PlacementView, Swarm (+ nested model types)
    SwarmValidationError, SwarmIssue, the E_* / W_* codes, MTP_SCOPE_PHRASE
"""

from __future__ import annotations

from . import checks
from . import coresidency
from .errors import (
    MTP_SCOPE_PHRASE,
    E_BACKEND_UNKNOWN,
    E_BATCH_COHERENCE,
    E_CONNECT_WILDCARD,
    E_DYNAMIC_RESERVED,
    E_ENDPOINT,
    E_EXPERT_COVERAGE,
    E_EXPERTS_BLOCK,
    E_HEAD_COUNT,
    E_LANE_UNKNOWN,
    E_LAYER_COVERAGE,
    E_LAYER_UNKNOWN,
    E_METADATA,
    E_MOE_CROSSCHECK,
    E_MTP_PLACEMENT,
    E_NAME_DUP,
    E_OPERATIONAL,
    E_PREFILL_FILEKIND,
    E_REQUIRED,
    E_RESERVED,
    E_SCHEMA_VERSION,
    E_SELECTOR,
    E_TYPE,
    E_WORKER_SHAPE,
    E_YAML,
    W_SCALAR_TCP,
    W_UNKNOWN_KEY,
    SwarmIssue,
    SwarmValidationError,
)
from .expand import assignments_for_node
from .model import (
    Box,
    EndpointPair,
    ExpertAssignment,
    Lane,
    ModelMetadata,
    ModelSection,
    Node,
    Operational,
    PlacementRule,
    Swarm,
    Transport,
)
from .validate import LoadResult, PlacementView, load_swarm, validate

__all__ = [
    "load_swarm",
    "validate",
    "assignments_for_node",
    "checks",
    "coresidency",
    "LoadResult",
    "PlacementView",
    "Swarm",
    "ModelSection",
    "ModelMetadata",
    "Box",
    "Node",
    "Lane",
    "EndpointPair",
    "Transport",
    "PlacementRule",
    "ExpertAssignment",
    "Operational",
    "SwarmValidationError",
    "SwarmIssue",
    "MTP_SCOPE_PHRASE",
    # issue codes
    "E_YAML",
    "E_SCHEMA_VERSION",
    "E_TYPE",
    "E_REQUIRED",
    "E_RESERVED",
    "E_DYNAMIC_RESERVED",
    "E_NAME_DUP",
    "E_HEAD_COUNT",
    "E_WORKER_SHAPE",
    "E_ENDPOINT",
    "E_CONNECT_WILDCARD",
    "E_BACKEND_UNKNOWN",
    "E_METADATA",
    "E_SELECTOR",
    "E_LAYER_COVERAGE",
    "E_LAYER_UNKNOWN",
    "E_MOE_CROSSCHECK",
    "E_EXPERTS_BLOCK",
    "E_EXPERT_COVERAGE",
    "E_LANE_UNKNOWN",
    "E_MTP_PLACEMENT",
    "E_OPERATIONAL",
    "E_PREFILL_FILEKIND",
    "E_BATCH_COHERENCE",
    "W_SCALAR_TCP",
    "W_UNKNOWN_KEY",
]
