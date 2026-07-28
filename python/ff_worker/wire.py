"""REOP wire codec — the 40-byte common header (reo-p_v0_v8 §3).

Byte authority is reo-p_v0_v8: "Implementations that disagree with this document
are wrong." The field table (hld §2, transcribed verbatim from §3) drives the
struct format below; ``struct.calcsize`` is asserted at import so any format
drift fails loudly rather than silently mis-framing.

This module is import-time torch-free EXCEPT for the dtype maps, which the
Receiver and tests share. Kept minimal so the mock Dispatcher client in tests
encodes with the exact same codec (test-plan §0).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import torch

# --- constants (reo-p §3) ---------------------------------------------------

MAGIC = b"REOP"  # 0x52 0x45 0x4F 0x50
REOP_VERSION = 1
HEADER_SIZE = 40

# magic(4s) version(H) header_size(H) verb(H) flags(H) wire_quant(H)
# activation_dtype(H) request_id(Q) layer_idx(I) n_tokens(I) hidden_dim(I)
# n_assignments(I)  — little-endian, packed, no padding (reo-p §2).
HEADER_FMT = "<4sHHHHHHQIIII"
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE, (
    f"REOP header format {HEADER_FMT!r} is {struct.calcsize(HEADER_FMT)} bytes, "
    f"must be {HEADER_SIZE} (reo-p §3)")

VERB_DESCRIBE = 1
VERB_EXPERT_COMPUTE = 2
VERB_PRELOAD = 3
KNOWN_VERBS = frozenset({VERB_DESCRIBE, VERB_EXPERT_COMPUTE, VERB_PRELOAD})

DTYPE_BF16, DTYPE_FP16, DTYPE_FP32 = 0, 1, 2
TORCH_DTYPE = {DTYPE_BF16: torch.bfloat16, DTYPE_FP16: torch.float16, DTYPE_FP32: torch.float32}
ELEMENT_SIZE = {DTYPE_BF16: 2, DTYPE_FP16: 2, DTYPE_FP32: 4}
DTYPE_NAME = {DTYPE_BF16: "bf16", DTYPE_FP16: "fp16", DTYPE_FP32: "fp32"}
DTYPE_FROM_NAME = {v: k for k, v in DTYPE_NAME.items()}

WIRE_QUANT_NONE = 0
FLAG_ERROR = 0x0001  # bit 0, response-only

_U16_MAX = 0xFFFF
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class Header:
    magic: bytes
    reop_version: int
    header_size: int
    verb: int
    flags: int
    wire_quant_scheme: int
    activation_dtype: int
    request_id: int
    layer_idx: int
    n_tokens: int
    hidden_dim: int
    n_assignments: int


def _u(v: int, hi: int, name: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > hi:
        raise ValueError(f"header field {name}={v!r} out of range [0, {hi}]")
    return v


def pack_header(h: Header) -> bytes:
    """Pack a Header into exactly 40 little-endian bytes.

    Field-range enforced so the codec cannot silently truncate; the test
    mock-client and the Receiver response path both use this.
    """
    if h.magic != MAGIC and len(h.magic) != 4:
        raise ValueError(f"magic must be 4 bytes, got {h.magic!r}")
    b = struct.pack(
        HEADER_FMT,
        h.magic,
        _u(h.reop_version, _U16_MAX, "reop_version"),
        _u(h.header_size, _U16_MAX, "header_size"),
        _u(h.verb, _U16_MAX, "verb"),
        _u(h.flags, _U16_MAX, "flags"),
        _u(h.wire_quant_scheme, _U16_MAX, "wire_quant_scheme"),
        _u(h.activation_dtype, _U16_MAX, "activation_dtype"),
        _u(h.request_id, _U64_MAX, "request_id"),
        _u(h.layer_idx, _U32_MAX, "layer_idx"),
        _u(h.n_tokens, _U32_MAX, "n_tokens"),
        _u(h.hidden_dim, _U32_MAX, "hidden_dim"),
        _u(h.n_assignments, _U32_MAX, "n_assignments"),
    )
    assert len(b) == HEADER_SIZE
    return b


def unpack_header(b: bytes) -> Header:
    """Unpack 40 bytes into a Header.

    Raises ReopReject(reason='bad-header-size') on any length != 40 — the
    codec never partial-reads (reo-p §10 H2). Magic and semantic checks are the
    validator's job, not the codec's.
    """
    from .validation import ReopReject

    b = bytes(b)
    if len(b) != HEADER_SIZE:
        raise ReopReject("bad-header-size",
                         f"header frame is {len(b)} bytes; v0 requires exactly {HEADER_SIZE}")
    (magic, ver, hsize, verb, flags, wq, adt,
     rid, layer, ntok, hid, nass) = struct.unpack(HEADER_FMT, b)
    return Header(
        magic=magic, reop_version=ver, header_size=hsize, verb=verb, flags=flags,
        wire_quant_scheme=wq, activation_dtype=adt, request_id=rid, layer_idx=layer,
        n_tokens=ntok, hidden_dim=hid, n_assignments=nass,
    )


def best_effort_response_header(frame0, default_verb: int, *, error: bool) -> bytes:
    """Build a response header even when the request header was malformed.

    reo-p §5 mandates a reply on every path except bad magic; if the request
    header is unparseable (wrong length) we cannot echo, so we emit a minimal
    header with ``default_verb`` (the socket's verb) and zeroed dimensions.
    """
    b0 = bytes(frame0)
    try:
        h = unpack_header(b0)
        if h.magic == MAGIC:
            return response_header(h, error=error)
    except Exception:
        pass
    return pack_header(Header(
        magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE, verb=default_verb,
        flags=FLAG_ERROR if error else 0, wire_quant_scheme=WIRE_QUANT_NONE,
        activation_dtype=0, request_id=0, layer_idx=0, n_tokens=0, hidden_dim=0,
        n_assignments=0,
    ))


def response_header(req: Header, *, error: bool, n_assignments: int = 0) -> bytes:
    """Build the echo response header (reo-p §5 response frames): echoes
    request_id/layer_idx/n_tokens/hidden_dim/activation_dtype; n_assignments=0;
    flags bit 0 set iff ``error``."""
    return pack_header(Header(
        magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE, verb=req.verb,
        flags=FLAG_ERROR if error else 0, wire_quant_scheme=WIRE_QUANT_NONE,
        activation_dtype=req.activation_dtype, request_id=req.request_id,
        layer_idx=req.layer_idx, n_tokens=req.n_tokens, hidden_dim=req.hidden_dim,
        n_assignments=n_assignments,
    ))
