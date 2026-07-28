"""`pytorch_cpu` — the v0 reference Expert Backend (expert_backend_v0_v4 §3).

Loads expert weights as CPU ``torch.Tensor`` (dequantized-at-load to float32),
computes the weighted SwiGLU/GELU expert FFN into the Receiver-owned ``out``
buffer. SoA-adapted ``compute()`` — D-020 (SoA signature), SPEC_ISSUES SI-002.

Dtype policy: expert weights are held in float32 for the Lane Runner's lifetime.
That is a Backend-internal representation choice, authorized by
expert_backend_v0_v4 §"Tensor types" ("The Backend may *internally* convert these
to its native representation ... decode quantized weights into a working
buffer") — storage dtype is not wire-visible, so it is the Backend's to pick; see
D-035 (float32 weight storage). reo-p §4/§5's "store at activation_dtype"
sentences read as a summary of Backend internals that expert_backend owns; reo-p
§5's *encouraged* fp32 covers internal **matmul and accumulation**, which we also
honor: the gathered activation batch is promoted to float32 for the matmul, and
each expert contribution is cast to ``out.dtype`` (the request's activation
dtype) before being accumulated into ``out``. Determinism —
D-020 (SoA signature): experts iterate in ascending expert-id; ``index_add_`` on
CPU is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..base import (
    BackendConfig,
    BackendDescription,
    BackendLoadError,
    ExpertBackend,
    resolve_activation,
)
from ..shard_io import (
    layout_by_layer_from_metas,
    read_shard,
    read_shard_metadata,
    validate_cross_shard,
    validate_shard_against_model,
)


@dataclass
class ExpertWeights:
    gate: torch.Tensor  # [hidden, inter] float32
    up: torch.Tensor    # [hidden, inter] float32
    down: torch.Tensor  # [inter, hidden] float32

    def nbytes(self) -> int:
        return self.gate.nbytes + self.up.nbytes + self.down.nbytes


def _orient(name: str, arr: torch.Tensor, hidden: int, inter: int) -> torch.Tensor:
    """Orient a weight tensor by matching dims against (hidden, inter).

    D-027 (weight orientation by metadata).

    gate/up must satisfy ``act[N,hidden] @ W -> [N,inter]`` (shape [hidden,inter]);
    down must satisfy ``[N,inter] @ W -> [N,hidden]`` (shape [inter,hidden]).
    Square (hidden == inter, ambiguous) is a fatal load error.
    """
    if arr.dim() != 2:
        raise BackendLoadError(f"expert tensor {name!r} must be 2-D, got shape {tuple(arr.shape)}")
    if hidden == inter:
        raise BackendLoadError(
            f"expert tensor {name!r}: hidden_size == ffn_intermediate_size == {hidden} "
            f"makes weight orientation ambiguous (v0 rejects square expert shapes, D6)")
    a, b = int(arr.shape[0]), int(arr.shape[1])
    if name in ("gate", "up"):
        want = (hidden, inter)
    else:
        want = (inter, hidden)
    if (a, b) == want:
        return arr.contiguous()
    if (a, b) == (want[1], want[0]):
        return arr.t().contiguous()
    raise BackendLoadError(
        f"expert tensor {name!r} shape {(a, b)} matches neither {want} nor its transpose "
        f"for (hidden={hidden}, inter={inter})")


class PytorchCpuBackend(ExpertBackend):
    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.experts: dict[tuple[int, int], ExpertWeights] = {}
        self._ready = False
        self._footprint = 0
        n = config.resource_hints.get("num_threads")
        if n is not None:
            torch.set_num_threads(int(n))
        self._act_fn = resolve_activation(config.model_metadata.activation_fn)

    def load(self) -> None:
        mm = self.config.model_metadata
        expected_identity = getattr(self.config, "expected_identity", None)
        metas = []
        loaded: dict[tuple[int, int], ExpertWeights] = {}
        footprint = 0
        for (layer_idx, expert_id) in self.config.expert_assignment:
            shard_path = (
                f"{self.config.expert_shard_root}/"
                f"model-layer-{layer_idx}-expert-{expert_id}.{mm.quant_scheme}.gguf_ff")
            meta = read_shard_metadata(shard_path)
            validate_shard_against_model(
                meta, hidden_size=mm.hidden_size,
                ffn_intermediate_size=mm.ffn_intermediate_size,
                quant_scheme=mm.quant_scheme, expected_identity=expected_identity,
                expected_bank_id=getattr(self.config, "expected_expert_bank_id", None))
            metas.append(meta)
            tensors = read_shard(shard_path)
            ew = ExpertWeights(
                gate=_orient("gate", tensors["ffn_gate"], mm.hidden_size, mm.ffn_intermediate_size),
                up=_orient("up", tensors["ffn_up"], mm.hidden_size, mm.ffn_intermediate_size),
                down=_orient("down", tensors["ffn_down"], mm.hidden_size, mm.ffn_intermediate_size),
            )
            loaded[(layer_idx, expert_id)] = ew
            footprint += ew.nbytes()
        validate_cross_shard(metas)
        self.experts = loaded
        self._footprint = footprint
        # gap-fix-1 G1: the SHARD-DERIVED per-layer FFN-layout inventory (from the loaded
        # shard metadata, NOT swarm config) — describe emits this as the per-lane effective layout.
        self._layout_by_layer = layout_by_layer_from_metas(
            list(self.config.expert_assignment), metas)
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_kind="pytorch_cpu",
            activation_dtype=str(self.config.model_metadata.activation_dtype),
            supported_quant_schemes=["none"],
            loaded_experts=sorted(self.experts.keys()),
            memory_footprint_bytes=self._footprint,
            ffn_layout_by_layer=dict(getattr(self, "_layout_by_layer", {}) or {}),
        )

    def compute(self, activation, token_idx, expert_indices, expert_weights,
                layer_idx: int, out) -> None:
        out.zero_()  # clear the buffer; accumulate into it — D-026 (preallocated out buffer)
        with torch.inference_mode():
            tok64 = token_idx.to(torch.int64)
            present = sorted(eid for (l, eid) in self.experts if l == layer_idx)
            for eid in present:
                ew = self.experts[(layer_idx, eid)]
                mask = (expert_indices == eid)
                if not bool(mask.any()):
                    continue
                rows = tok64[mask]
                w = expert_weights[mask].to(torch.float32)          # routing weights, fp32
                batch = activation.index_select(0, rows).to(torch.float32)  # [N, hidden]
                gate_out = batch @ ew.gate                          # [N, inter]
                up_out = batch @ ew.up
                hidden = self._act_fn(gate_out) * up_out
                expert_out = hidden @ ew.down                       # [N, hidden]
                weighted = expert_out * w.unsqueeze(1)              # fp32
                out.index_add_(0, rows, weighted.to(out.dtype))

    def shutdown(self) -> None:
        self.experts.clear()
        self._footprint = 0
        self._ready = False
