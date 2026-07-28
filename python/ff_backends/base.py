"""Expert Backend contract (expert_backend_v0_v4 §2).

Abstract base + config/metadata/description dataclasses + the three error
types. The Backend stays Receiver-agnostic (expert_backend §1): nothing here
imports ``ff_worker``.

``compute()`` uses the SoA signature — D-020 (SoA signature) — it takes the three 1-D REOP wire
views plus an explicit ``token_idx`` view, not the rectangular
``[n_tokens, k_subset]`` shapes expert_backend §2 documents. reo-p_v0_v8 §5/§8
(the byte + dataflow authority) hands the Backend three 1-D SoA tensors and
provides no padding sentinel to build a rectangle; see SPEC_ISSUES SI-002.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


# --- config / metadata / description ----------------------------------------


@dataclass(frozen=True)
class ModelMetadata:
    """Shape + arch facts every Backend needs (expert_backend §2 field set).

    Sourced from swarm.yaml on the worker — D-023 (ModelMetadata from swarm.yaml) — worker Boxes hold no head
    file, and ff_split §3.2 permits swarm.yaml as the metadata channel. Shard
    hard keys cross-check it at load.
    """
    hidden_size: int
    ffn_intermediate_size: int
    activation_fn: str            # "silu" | "gelu" | "relu"
    activation_dtype: torch.dtype
    quant_scheme: str             # shard filename suffix, e.g. "q8_0", "f16"
    n_experts_per_layer: int


@dataclass(frozen=True)
class BackendConfig:
    expert_shard_root: str
    expert_assignment: list  # list[tuple[int, int]]  (layer_idx, expert_id)
    model_metadata: ModelMetadata
    resource_hints: dict = field(default_factory=dict)  # {"num_threads": int}
    # swarm.yaml model.identity, cross-checked against each shard's HARD
    # source_model_identity key (hld §7; D-023 (ModelMetadata from swarm.yaml)).
    # None → skip the swarm-identity
    # leg (cross-shard agreement still enforced).
    expected_identity: Optional[str] = None
    # Canonical meta-package/manifest binding. None selects the explicit legacy
    # source_model_identity branch; canonical startup supplies this ID.
    expected_expert_bank_id: Optional[str] = None


@dataclass(frozen=True)
class BackendDescription:
    backend_kind: str
    activation_dtype: str
    supported_quant_schemes: list          # wire schemes, v0 ["none"]
    loaded_experts: list                   # list[tuple[int, int]] resident
    memory_footprint_bytes: int
    # todo-2-3a (D-201 (kggml host-residency ABI), ADDITIVE): the CPU-residency witness JSON (requested/effective mode,
    # eligible/locked bytes, VmLck, errno, drop-after-load, elapsed) for the ggml host lanes; None
    # for backends without a residency policy (default -> byte-compatible for every other backend).
    residency: Optional[str] = None
    # gap-fix-1 G1 (describe v0v6 §258, ADDITIVE): the backend's SHARD-DERIVED FFN-layout
    # inventory — {layer_idx: ffn_layout} for the layers this backend actually LOADED, read
    # from the shards (not echoed from swarm/config). describe() emits the per-lane EFFECTIVE
    # ffn_layout from THIS, and refuses to emit if it contradicts the declared map. None for a
    # backend that does not track layout (a schema-2 session then rejects it, fail-fast).
    ffn_layout_by_layer: Optional[dict] = None
    # todo-2-20f gap-fix-1 (G3, ADDITIVE): the DISPATCH-WITNESS JSON (mirror-vs-reuse compute-path
    # counts + last request) for the ggml host lanes — which FFN builder served requests, never
    # silent, surfaced across the C ABI. None for a backend without a reuse fallback (default ->
    # byte-compatible for every other backend).
    dispatch_witness: Optional[str] = None


# --- error types (expert_backend §2) ----------------------------------------


class BackendError(Exception):
    """Base for Backend errors (not part of the §2 named set; convenience)."""


class BackendLoadError(BackendError):
    """load() failed. The Receiver propagates as a fatal startup error."""


class BackendComputeError(BackendError):
    """compute() failed on a request → REOP error frame (Dispatcher panics)."""


class BackendTimeoutError(BackendError):
    """compute() predicts budget overrun → REOP error frame."""


# --- abstract base ----------------------------------------------------------


class ExpertBackend:
    """Abstract base for expert FFN compute on a hardware target."""

    def __init__(self, config: BackendConfig) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def load(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def ready(self) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> BackendDescription:  # pragma: no cover - abstract
        raise NotImplementedError

    def compute(self, activation, token_idx, expert_indices, expert_weights,
                layer_idx: int, out) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def shutdown(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


def resolve_activation(kind: str):
    """Return the torch activation callable for a metadata ``activation_fn``.

    v0 ships silu + gelu + relu (expert_backend §2 + todo-2-4 relu extension: the
    smallthinker reglu MoE-FFN branch). Unknown names are a load-time error,
    surfaced by the caller as BackendLoadError.
    """
    if kind == "silu":
        return torch.nn.functional.silu
    if kind == "gelu":
        return torch.nn.functional.gelu
    if kind == "relu":
        return torch.nn.functional.relu
    raise BackendLoadError(f"unsupported activation_fn {kind!r} (v0 ships silu|gelu|relu)")


TORCH_DTYPE_FROM_NAME = {
    "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
}
