"""`pytorch_cuda` — the naive GPU Expert Backend (todo-20 / T20 phase-1).

A drop-in sibling of ``pytorch_cpu`` behind the backend-agnostic ExpertBackend
contract (expert_backend_v0_v4 §6 — whose worked example IS a CUDA backend), for
the roadmap-v2 GPU tier. The seam / REOP wire / Dispatcher / Receiver are
UNCHANGED; this is a new backend, not a protocol change (D-116 (v0 no-GPU-backends line), the sanctioned
v0-line lift under the human T20 GO).

Design (hld D2, D-119 (pytorch_cuda backend resident VRAM)):
  * **Weights RESIDENT in VRAM, period.** Dequant-at-load to float32 (the same
    ``read_shard`` → CPU fp32 path as pytorch_cpu, D-035 (float32 weight storage)), then each expert is
    transferred to ``cuda:{device_id}`` inside the load loop (host peak stays ~one
    shard, not the whole set). 512 experts × 12.58 MB fp32 = 6.44 GB of 24. The
    OCuLink link is crossed ONCE at load; per-call PCIe traffic is the ~16.5 KB
    activation/out pair. Per-token weight streaming is FORBIDDEN by design
    (~25 ms/tok over OCuLink — worse than the CPU worker; the whole GPU case dies
    if weights don't reside).
  * **Dtype: fp32 in VRAM** (mirrors pytorch_cpu's D-035 (float32 weight storage) + the fp32 wire D-060 (fp32 wire)),
    so the NEW divergence source vs the CPU backend is device-arithmetic-ONLY
    (ADR-008's 4th source). fp16/quant-in-VRAM is a phase-2 knob, not naive.
  * **compute() byte-contract intact**: the Receiver-owned CPU ``out`` is written
    in place; the Backend allocates no per-call CPU tensors in steady state
    (persistent grow-only device buffers + pinned host staging — expert_backend §2
    "steady-state approach zero allocations").
  * **Determinism** (contract §4.2): experts iterate ascending expert-id; per-token
    top-k ids are distinct so ``index_add_`` rows are unique; cuBLAS GEMV/GEMM at
    fixed shapes on the default stream is run-to-run stable. U-4 proves 5× byte
    identity on-device; a failure there is a finding → escalate, NOT a tolerance
    bump.
  * default stream only, synchronous compute() (v0 contract is synchronous;
    Receiver serializes per lane). No batch-size branching (pass-blind).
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
from ..pytorch_cpu import _orient
from ..shard_io import (
    layout_by_layer_from_metas,
    read_shard,
    read_shard_metadata,
    validate_cross_shard,
    validate_shard_against_model,
)


@dataclass
class CudaExpertWeights:
    gate: torch.Tensor  # [hidden, inter] float32, on device
    up: torch.Tensor    # [hidden, inter] float32, on device
    down: torch.Tensor  # [inter, hidden] float32, on device

    def nbytes(self) -> int:
        return self.gate.nbytes + self.up.nbytes + self.down.nbytes


class PytorchCudaBackend(ExpertBackend):
    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        did = config.resource_hints.get("device_id", 0)
        self.device = torch.device(f"cuda:{int(did)}")
        # num_threads hint is NOT consumed (swarm spec: a CPU-only knob).
        self.experts: dict[tuple[int, int], CudaExpertWeights] = {}
        self._ready = False
        self._footprint = 0
        self._act_fn = resolve_activation(config.model_metadata.activation_fn)
        # persistent, grow-only staging (allocated lazily in compute()).
        self._act_dev = None      # [cap, hidden] fp32-ish on device (activation dtype)
        self._out_dev = None      # [cap, hidden] fp32 accumulator on device
        self._act_pin = None      # [cap, hidden] pinned host staging (activation dtype)
        self._out_pin = None      # [cap, hidden] pinned host staging (out dtype)

    # -- lifecycle -----------------------------------------------------------
    def load(self) -> None:
        # Guard FIRST: a CPU-only torch build must fail with a NAMED BackendLoadError,
        # never a bare torch RuntimeError deep in a .to(device) call.
        if not torch.cuda.is_available():
            raise BackendLoadError(
                f"torch.cuda.is_available() is False — this torch build "
                f"({torch.__version__}) has no usable CUDA runtime. Install a CUDA "
                f"wheel (e.g. torch==2.12.1+cu130) to run the pytorch_cuda backend.")
        did = int(self.config.resource_hints.get("device_id", 0))
        if did < 0 or did >= torch.cuda.device_count():
            raise BackendLoadError(
                f"device_id={did} out of range (torch sees {torch.cuda.device_count()} "
                f"CUDA device(s))")

        mm = self.config.model_metadata
        expected_identity = getattr(self.config, "expected_identity", None)
        metas = []
        loaded: dict[tuple[int, int], CudaExpertWeights] = {}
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
            tensors = read_shard(shard_path)  # CPU fp32 (dequant-at-load, D-035 (float32 weight storage))
            # orient on CPU (same call as pytorch_cpu → identical logical weights),
            # then transfer this expert to VRAM; the CPU fp32 temporaries free each
            # iteration so host peak stays ~one shard, not the whole 6.44 GB set.
            gate = _orient("gate", tensors["ffn_gate"], mm.hidden_size, mm.ffn_intermediate_size).to(self.device)
            up   = _orient("up",   tensors["ffn_up"],   mm.hidden_size, mm.ffn_intermediate_size).to(self.device)
            down = _orient("down", tensors["ffn_down"], mm.hidden_size, mm.ffn_intermediate_size).to(self.device)
            ew = CudaExpertWeights(gate=gate, up=up, down=down)
            loaded[(layer_idx, expert_id)] = ew
            footprint += ew.nbytes()  # DEVICE bytes
        validate_cross_shard(metas)
        torch.cuda.synchronize(self.device)
        self.experts = loaded
        self._footprint = footprint
        # gap-fix-1 G1: SHARD-DERIVED per-layer FFN-layout inventory (from shard metadata,
        # not swarm config) — describe emits this as the per-lane effective layout.
        self._layout_by_layer = layout_by_layer_from_metas(
            list(self.config.expert_assignment), metas)
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_kind="pytorch_cuda",
            activation_dtype=str(self.config.model_metadata.activation_dtype),
            supported_quant_schemes=["none"],
            loaded_experts=sorted(self.experts.keys()),
            memory_footprint_bytes=self._footprint,
            ffn_layout_by_layer=dict(getattr(self, "_layout_by_layer", {}) or {}),
        )

    # -- staging -------------------------------------------------------------
    def _ensure_buffers(self, n_tok: int, hidden: int, act_dtype, out_dtype) -> None:
        need = (self._act_dev is None or self._act_dev.shape[0] < n_tok
                or self._act_dev.shape[1] != hidden or self._act_dev.dtype != act_dtype)
        if need:
            self._act_dev = torch.empty((n_tok, hidden), dtype=act_dtype, device=self.device)
            self._act_pin = torch.empty((n_tok, hidden), dtype=act_dtype, pin_memory=True)
        need_out = (self._out_dev is None or self._out_dev.shape[0] < n_tok
                    or self._out_dev.shape[1] != hidden)
        if need_out:
            self._out_dev = torch.empty((n_tok, hidden), dtype=torch.float32, device=self.device)
        need_outpin = (self._out_pin is None or self._out_pin.shape[0] < n_tok
                       or self._out_pin.shape[1] != hidden or self._out_pin.dtype != out_dtype)
        if need_outpin:
            self._out_pin = torch.empty((n_tok, hidden), dtype=out_dtype, pin_memory=True)

    # -- compute -------------------------------------------------------------
    def compute(self, activation, token_idx, expert_indices, expert_weights,
                layer_idx: int, out) -> None:
        n_tok = out.shape[0]
        hidden = out.shape[1]
        with torch.inference_mode():
            self._ensure_buffers(n_tok, hidden, activation.dtype, out.dtype)
            # H2D activation via pinned staging (persistent, grow-only).
            self._act_pin[:n_tok].copy_(activation)
            d_act = self._act_dev[:n_tok]
            d_act.copy_(self._act_pin[:n_tok], non_blocking=True)
            # small SoA vectors to device.
            d_tok = token_idx.to(self.device, dtype=torch.int64, non_blocking=True)
            d_eidx = expert_indices.to(self.device, non_blocking=True)
            d_wts = expert_weights.to(self.device, dtype=torch.float32, non_blocking=True)
            d_out = self._out_dev[:n_tok]
            d_out.zero_()

            present = sorted(eid for (l, eid) in self.experts if l == layer_idx)
            for eid in present:
                ew = self.experts[(layer_idx, eid)]
                mask = (d_eidx == eid)
                if not bool(mask.any()):
                    continue
                rows = d_tok[mask]
                w = d_wts[mask]                                     # fp32 routing weights
                batch = d_act.index_select(0, rows).to(torch.float32)  # [N, hidden] fp32
                gate_out = batch @ ew.gate                          # [N, inter]
                up_out = batch @ ew.up
                hid = self._act_fn(gate_out) * up_out
                expert_out = hid @ ew.down                          # [N, hidden]
                weighted = expert_out * w.unsqueeze(1)              # fp32
                d_out.index_add_(0, rows, weighted)
            # D2H: cast device fp32 accumulator to out.dtype, stage pinned, write in place.
            self._out_pin[:n_tok].copy_(d_out.to(out.dtype))       # .copy_ syncs the stream
            out.copy_(self._out_pin[:n_tok])

    def shutdown(self) -> None:
        self.experts.clear()
        self._footprint = 0
        self._ready = False
        self._act_dev = self._out_dev = self._act_pin = self._out_pin = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
