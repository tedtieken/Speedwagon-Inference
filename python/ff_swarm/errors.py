"""Structured, stable error codes for swarm.yaml validation.

Every rule failure is a ``SwarmIssue(code, path, message)``. Tests assert the
``code`` plus key message fragments (never full literal messages — lesson-1
discipline applied to our own output). The codes here are the compatibility
surface T4/T7/T9 assert against; add new codes, never rename existing ones.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- The exact spec-normative scope phrase (swarm_yaml §6). Asserted as a
# --- substring by 4.6.y; it must appear verbatim in E_MTP_PLACEMENT messages.
MTP_SCOPE_PHRASE = "MTP execution is post-v0"

# --- Issue codes (hld.md §(b) table) ----------------------------------------
E_YAML = "E_YAML"                      # unparseable / non-mapping / unsafe-tag YAML
E_SCHEMA_VERSION = "E_SCHEMA_VERSION"  # §3: schema_version != 0
E_TYPE = "E_TYPE"                      # §10 schema-level: wrong type
E_REQUIRED = "E_REQUIRED"              # §10 schema-level: missing required field
E_RESERVED = "E_RESERVED"              # §10: reserved Lane/operational field
E_DYNAMIC_RESERVED = "E_DYNAMIC_RESERVED"  # §6/§10: mode: dynamic
E_NAME_DUP = "E_NAME_DUP"              # §10: duplicate box/node/lane name
E_HEAD_COUNT = "E_HEAD_COUNT"          # §10: not exactly one role: head node
E_WORKER_SHAPE = "E_WORKER_SHAPE"      # §10: worker transport/lane shape violations
E_ENDPOINT = "E_ENDPOINT"              # §5/§10: malformed endpoint
E_CONNECT_WILDCARD = "E_CONNECT_WILDCARD"  # §10 + 4.6.4: wildcard host in tcp connect
E_BACKEND_UNKNOWN = "E_BACKEND_UNKNOWN"    # §5: backend not in known list
E_METADATA = "E_METADATA"              # §10 Model: enum/positivity/moe_layers domain
E_SELECTOR = "E_SELECTOR"              # §6: layer/expert selector violations
E_LAYER_COVERAGE = "E_LAYER_COVERAGE"  # §6/§10: layer gap or overlap over [0,n_layers)
E_LAYER_UNKNOWN = "E_LAYER_UNKNOWN"    # §10: layer index outside domain, not declared MTP
E_MOE_CROSSCHECK = "E_MOE_CROSSCHECK"  # §10: dense-in-moe / intercept-decline-not-in-moe
E_EXPERTS_BLOCK = "E_EXPERTS_BLOCK"    # §6: experts on dense/decline; absent on intercept
E_EXPERT_COVERAGE = "E_EXPERT_COVERAGE"  # §6/§10: per-rule expert gap/overlap
E_LANE_UNKNOWN = "E_LANE_UNKNOWN"      # §10: lane FK does not resolve to a worker-node lane
E_MTP_PLACEMENT = "E_MTP_PLACEMENT"    # §6: intercept/decline on declared MTP index
E_OPERATIONAL = "E_OPERATIONAL"        # §10: bad operational values
W_SCALAR_TCP = "W_SCALAR_TCP"          # §10 warning: scalar tcp:// endpoint
W_UNKNOWN_KEY = "W_UNKNOWN_KEY"        # §10 warning: unknown top-level key

# --- Codes added by the writer (T9-bound pure predicates; hld allows adding) --
E_PREFILL_FILEKIND = "E_PREFILL_FILEKIND"    # 4.6.6 logic (checks.py)
E_BATCH_COHERENCE = "E_BATCH_COHERENCE"      # 4.6.x logic (checks.py)


@dataclass(frozen=True)
class SwarmIssue:
    """A single validation finding.

    ``code`` is a stable identifier (table above); ``path`` names the offending
    field (§10 preamble: "a message identifying the offending field path");
    ``message`` is human text.
    """

    code: str
    path: str
    message: str

    def is_warning(self) -> bool:
        return self.code.startswith("W_")


class SwarmValidationError(Exception):
    """Raised when a validation phase produces one or more fatal issues.

    Carries ``issues`` — every fatal issue from the failing phase (§10 collect-
    then-raise; later phases assume earlier structure).
    """

    def __init__(self, issues):
        self.issues = list(issues)
        summary = "; ".join(f"[{i.code}] {i.path}: {i.message}" for i in self.issues)
        super().__init__(summary or "swarm.yaml validation failed")
