"""REOP frame validation — the reo-p_v0_v8 §10 rejection matrix (hld §4).

Byte authority is reo-p_v0_v8. Every negative path raises ``ReopReject`` with a
stable machine-checkable ``reason`` token (the matrix's branch id) so tests can
assert the SPECIFIC branch (lesson-13), never "some error occurred". The sole
no-reply path is bad magic (H1), which sets ``reset=True``.

Order of evaluation is pinned (hld §4): header H1-H6 → compute semantics C1-C6 →
frame count/sizes F1-F7 → per-assignment SoA S1-S6. Overflow guards run on
Python ints (arbitrary precision) BEFORE any frombuffer/allocation (reo-p §5).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch

from .wire import (
    DTYPE_BF16,
    ELEMENT_SIZE,
    HEADER_SIZE,
    MAGIC,
    REOP_VERSION,
    TORCH_DTYPE,
    VERB_DESCRIBE,
    VERB_EXPERT_COMPUTE,
    VERB_PRELOAD,
    WIRE_QUANT_NONE,
    Header,
    unpack_header,
)

_U64_MAX = 0xFFFFFFFFFFFFFFFF


class ReopReject(Exception):
    def __init__(self, reason: str, message: str, *, reset: bool = False):
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message
        self.reset = reset


@dataclass
class ReceiverContext:
    """Facts the validator checks against (from swarm.yaml + backend describe)."""
    activation_dtype: int          # the dtype code this Receiver reports
    hidden_size: int
    max_tokens_per_request: int
    max_assignments_per_request: int
    max_preload_experts: int
    router_top_k: int
    n_routed_experts_per_layer: int
    loaded_experts: dict           # {layer_idx: frozenset(expert_ids)}


@dataclass
class ComputeRequest:
    header: Header
    activation: torch.Tensor       # [n_tokens, hidden_dim]
    token_idx: torch.Tensor        # int32 [n_assignments]
    expert_id: torch.Tensor        # int32 [n_assignments]
    weight: torch.Tensor           # fp32 [n_assignments]
    frames: list                   # kept referenced so buffers stay alive


# --- buffer helpers (accept zmq.Frame or bytes/bytearray) --------------------


def _buf(f):
    return f.buffer if hasattr(f, "buffer") else memoryview(f)


def _nbytes(f) -> int:
    return _buf(f).nbytes


def _frombuffer(f, dtype, count):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not writable.*")
        return torch.frombuffer(_buf(f), dtype=dtype, count=count, requires_grad=False)


def _checked_mul(*factors) -> int:
    """Multiply Python ints, rejecting a u64 overflow (reo-p §5). Arbitrary
    precision means we compute the true product then compare — no wraparound."""
    prod = 1
    for x in factors:
        prod *= int(x)
    if prod > _U64_MAX:
        raise ReopReject("size-overflow",
                         f"size product {prod} overflows u64 ({factors})")
    return prod


# --- common header (H1-H6) ---------------------------------------------------


def _common_header(frames) -> Header:
    if len(frames) == 0:
        raise ReopReject("bad-frame-count", "no frames in message")
    b0 = bytes(frames[0])
    # H1 — magic. Reset disposition (no reply).
    if b0[:4] != MAGIC:
        raise ReopReject("bad-magic",
                         f"frame 0 magic {b0[:4]!r} != {MAGIC!r}; connection corrupt",
                         reset=True)
    # H2 — frame-0 length AND header_size both exactly 40.
    if len(b0) != HEADER_SIZE:
        raise ReopReject("bad-header-size",
                         f"header frame is {len(b0)} bytes; v0 requires exactly {HEADER_SIZE}")
    h = unpack_header(b0)
    if h.header_size != HEADER_SIZE:
        raise ReopReject("bad-header-size",
                         f"header_size field is {h.header_size}; v0 requires exactly {HEADER_SIZE}")
    # H3 — version.
    if h.reop_version != REOP_VERSION:
        raise ReopReject("bad-version",
                         f"reop_version {h.reop_version} != {REOP_VERSION}; v0 speaks only version 1")
    # H4 — verb in the known set.
    if h.verb not in (VERB_DESCRIBE, VERB_EXPERT_COMPUTE, VERB_PRELOAD):
        raise ReopReject("bad-verb", f"unknown verb {h.verb} (known: 1,2,3)")
    # H5 — request flags all clear.
    if h.flags != 0:
        raise ReopReject("bad-flags",
                         f"request flags {h.flags:#06x} nonzero; v0 rejects any flag bit set")
    # H6 — wire_quant_scheme.
    if h.wire_quant_scheme != WIRE_QUANT_NONE:
        raise ReopReject("bad-quant-scheme",
                         f"wire_quant_scheme {h.wire_quant_scheme} != 0; v0 handles uncompressed only")
    return h


# --- expert_compute (verb 2) -------------------------------------------------


def validate_compute_request(frames, ctx: ReceiverContext) -> ComputeRequest:
    h = _common_header(frames)
    if h.verb != VERB_EXPERT_COMPUTE:
        raise ReopReject("bad-verb", f"verb {h.verb} is not expert_compute (2) on the reop socket")

    # C1 — activation_dtype valid AND matches this Receiver.
    if h.activation_dtype not in TORCH_DTYPE or h.activation_dtype != ctx.activation_dtype:
        raise ReopReject("dtype-mismatch",
                         f"activation_dtype {h.activation_dtype} does not match this Receiver's "
                         f"{ctx.activation_dtype}")
    # C2 — hidden_dim matches the model.
    if h.hidden_dim != ctx.hidden_size:
        raise ReopReject("hidden-dim-mismatch",
                         f"hidden_dim {h.hidden_dim} != model hidden_size {ctx.hidden_size}")
    # C3 — n_tokens range.
    if not (0 < h.n_tokens <= ctx.max_tokens_per_request):
        raise ReopReject("n-tokens-range",
                         f"n_tokens {h.n_tokens} not in (0, {ctx.max_tokens_per_request}]")
    # C4 — n_assignments range.
    if not (0 < h.n_assignments <= ctx.max_assignments_per_request):
        raise ReopReject("n-assignments-range",
                         f"n_assignments {h.n_assignments} not in (0, "
                         f"{ctx.max_assignments_per_request}]")
    # C5 — n_assignments <= n_tokens * router_top_k (u64 product, overflow-guarded).
    topk_bound = _checked_mul(h.n_tokens, ctx.router_top_k)
    if h.n_assignments > topk_bound:
        raise ReopReject("assignments-exceed-topk",
                         f"n_assignments {h.n_assignments} exceeds n_tokens*router_top_k "
                         f"= {topk_bound}")
    # C6 — layer known.
    if h.layer_idx not in ctx.loaded_experts:
        raise ReopReject("unknown-layer",
                         f"layer_idx {h.layer_idx} not in loaded_experts "
                         f"{sorted(ctx.loaded_experts)}")

    # F1 — frame count.
    if len(frames) != 5:
        raise ReopReject("bad-frame-count",
                         f"expert_compute needs exactly 5 frames, got {len(frames)}")
    element_size = ELEMENT_SIZE[h.activation_dtype]
    # F2/F3 — overflow guards BEFORE frombuffer.
    act_bytes = _checked_mul(h.n_tokens, h.hidden_dim, element_size)
    soa_bytes = _checked_mul(h.n_assignments, 4)
    # F4 — activation frame size.
    if _nbytes(frames[1]) != act_bytes:
        raise ReopReject("frame1-size",
                         f"frame 1 is {_nbytes(frames[1])} bytes, expected {act_bytes}")
    # F5/F6/F7 — SoA frame sizes.
    for idx, reason in ((2, "frame2-size"), (3, "frame3-size"), (4, "frame4-size")):
        if _nbytes(frames[idx]) != soa_bytes:
            raise ReopReject(reason,
                             f"frame {idx} is {_nbytes(frames[idx])} bytes, expected {soa_bytes}")

    # Build zero-copy views (reo-p §8). Held via ComputeRequest.frames.
    activation = _frombuffer(frames[1], TORCH_DTYPE[h.activation_dtype],
                             h.n_tokens * h.hidden_dim).reshape(h.n_tokens, h.hidden_dim)
    token_idx = _frombuffer(frames[2], torch.int32, h.n_assignments)
    expert_id = _frombuffer(frames[3], torch.int32, h.n_assignments)
    weight = _frombuffer(frames[4], torch.float32, h.n_assignments)

    # S1 — negative check FIRST (signed-int32 safety; reo-p §5, 4.4.7).
    if bool((token_idx < 0).any()) or bool((expert_id < 0).any()):
        raise ReopReject("negative-index",
                         "negative token_idx or expert_id (u32 wire value >= 2^31)")
    # S2 — token range (AFTER S1).
    if bool((token_idx >= h.n_tokens).any()):
        raise ReopReject("token-out-of-range",
                         f"a token_idx is >= n_tokens ({h.n_tokens})")
    # S2b — each token independently carries at most router_top_k assignments. The
    # global C5 bound alone permits one overfull row offset by a zero-owned row when
    # n_tokens > 1. For one token, C5 is already exactly this bound; avoid a redundant
    # torch.bincount on the uniform decode hot path.
    if h.n_tokens > 1:
        row_counts = torch.bincount(token_idx.to(torch.int64), minlength=h.n_tokens)
        if bool((row_counts > ctx.router_top_k).any()):
            raise ReopReject("assignments-exceed-topk-row",
                             f"a token carries more than router_top_k ({ctx.router_top_k}) assignments")
    # S3 — expert membership for this layer.
    allowed = ctx.loaded_experts[h.layer_idx]
    allowed_t = torch.tensor(sorted(allowed), dtype=torch.int32) if allowed \
        else torch.empty(0, dtype=torch.int32)
    if not bool(torch.isin(expert_id, allowed_t).all()):
        raise ReopReject("expert-not-loaded",
                         f"an expert_id is not in loaded_experts[{h.layer_idx}] "
                         f"({sorted(allowed)})")
    # S4 — weights finite.
    if not bool(torch.isfinite(weight).all()):
        raise ReopReject("weight-not-finite", "a routing weight is NaN or +/-Inf")
    # S5 — no duplicate (token_idx, expert_id) pair.
    key = token_idx.to(torch.int64) * ctx.n_routed_experts_per_layer + expert_id.to(torch.int64)
    if int(torch.unique(key).numel()) != h.n_assignments:
        raise ReopReject("duplicate-assignment", "duplicate (token_idx, expert_id) pair")
    # S6 — token_idx nondecreasing (repeats valid, top-k>1 normal case).
    if h.n_assignments > 1 and not bool((token_idx[1:] >= token_idx[:-1]).all()):
        raise ReopReject("token-order", "token_idx is not nondecreasing")

    return ComputeRequest(header=h, activation=activation, token_idx=token_idx,
                          expert_id=expert_id, weight=weight, frames=list(frames))


# --- describe (verb 1) -------------------------------------------------------

_DESCRIBE_ZERO_FIELDS = (
    ("n_tokens", "n_tokens"),
    ("n_assignments", "n_assignments"),
    ("layer_idx", "layer_idx"),
    ("hidden_dim", "hidden_dim"),
    ("activation_dtype", "activation_dtype"),
    ("wire_quant_scheme", "wire_quant_scheme"),
)


def validate_describe_request(frames) -> Header:
    h = _common_header(frames)
    if h.verb != VERB_DESCRIBE:
        raise ReopReject("bad-verb", f"verb {h.verb} is not describe (1) on the management socket")
    for field, label in _DESCRIBE_ZERO_FIELDS:
        if getattr(h, field) != 0:
            raise ReopReject("describe-nonzero-field",
                             f"describe request has nonzero {label}={getattr(h, field)}")
    if len(frames) != 1:
        raise ReopReject("bad-frame-count",
                         f"describe request needs exactly 1 frame, got {len(frames)}")
    return h


# --- preload (verb 3, PULL — log+discard on failure, no reply) ---------------


def validate_preload(frames, max_preload_experts: int) -> Header:
    h = _common_header(frames)
    if h.verb != VERB_PRELOAD:
        raise ReopReject("bad-verb", f"verb {h.verb} is not preload (3) on the preload socket")
    for field in ("n_tokens", "hidden_dim", "activation_dtype", "wire_quant_scheme"):
        if getattr(h, field) != 0:
            raise ReopReject("preload-nonzero-field",
                             f"preload has nonzero {field}={getattr(h, field)}")
    if h.n_assignments > max_preload_experts:
        raise ReopReject("preload-too-many",
                         f"preload n_assignments {h.n_assignments} > max_preload_experts "
                         f"{max_preload_experts}")
    if len(frames) != 2:
        raise ReopReject("bad-frame-count",
                         f"preload needs exactly 2 frames, got {len(frames)}")
    if _nbytes(frames[1]) != h.n_assignments * 4:
        raise ReopReject("frame1-size",
                         f"preload frame 1 is {_nbytes(frames[1])} bytes, expected "
                         f"{h.n_assignments * 4}")
    return h


def error_payload(reason: str, message: str) -> bytes:
    """Build the ≤1024-byte UTF-8 error frame body, truncated at a character
    boundary (reo-p §5 / describe §6)."""
    text = f"{reason}: {message}"
    data = text.encode("utf-8")
    if len(data) <= 1024:
        return data
    # Truncate at a UTF-8 character boundary <= 1024 bytes.
    cut = data[:1024]
    while cut:
        try:
            cut.decode("utf-8")
            break
        except UnicodeDecodeError:
            cut = cut[:-1]
    return cut
