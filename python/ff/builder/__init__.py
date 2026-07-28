"""ff.builder — head-side Builder (T9 half of todo-11).

Describes every Receiver, cross-validates coverage/identity/metadata per describe_v0_v5 §9,
wires todo-2's runtime predicates (4.6.6/4.6.x) and the 4.6.y describe-sourced-mtp leg, and
constructs the placement plan that IS plan_push's payload.

SI-003 (Ruling 2): consumes NO ``content_id`` semantics — head KVs + describe + swarm.yaml
only; the only wire hash is ``swarm_yaml_sha256`` recomputed over the given file's bytes.
"""

from __future__ import annotations

from .describe import (
    BuilderConfig,
    DescribeError,
    DescribeResult,
    describe_receiver,
    parse_describe_body,
)
from .validate import (
    BoxFootprint,
    BuilderValidationError,
    BuiltPlan,
    HeadMeta,
    ReceiverEntry,
    aggregate_footprints,
    compute_swarm_sha256,
    validate_session,
)

__all__ = [
    "BuilderConfig",
    "DescribeError",
    "DescribeResult",
    "describe_receiver",
    "parse_describe_body",
    "BoxFootprint",
    "BuilderValidationError",
    "BuiltPlan",
    "HeadMeta",
    "ReceiverEntry",
    "aggregate_footprints",
    "compute_swarm_sha256",
    "validate_session",
]
