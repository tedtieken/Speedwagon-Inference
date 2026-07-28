"""FFSW — the ff seam control-plane wire codec (Python side).

Byte authority: ``_sahltt/upstream/ff_seam_wire_v0_v1.md`` (the C++ side transcribes the
SAME tables into ``cpp/ff/include/ff/ffsw_wire.h`` — "implementations that disagree are
wrong"). Little-endian, packed, no implicit padding; magic ``"FFSW"``, version 1.

Strictness split (wire §2): plan-sync is strict (``unpack_plan_ack`` / ``unpack_plan_push``
raise ``FFSWError`` on any malformity); telemetry is best-effort (``unpack_telemetry``
NEVER raises — a malformed event returns a ``Drop`` sentinel the subscriber counts).

This module is a DUMB codec: it packs/unpacks bytes. Plan validity is the Builder's job
(construction) and the C++ side's job (defense-in-depth ``validate_plan``). Nothing here
re-derives placement.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Union

# --- constants (wire §2) -----------------------------------------------------

FFSW_MAGIC = b"FFSW"  # 0x46 0x46 0x53 0x57
FFSW_VERSION = 1
HEADER_SIZE = 8

VERB_PLAN_PUSH = 1
VERB_PLAN_ACK = 2
VERB_TELEMETRY_EVENT = 3
VERB_TELEMETRY_HELLO = 4

# Modes (wire §3.1 frame 2).
MODE_DENSE, MODE_DECLINE, MODE_INTERCEPT, MODE_DYNAMIC = 0, 1, 2, 3

# activation_dtype enum (reo-p v0v8: 0=bf16, 1=fp16, 2=fp32).
DTYPE_BF16, DTYPE_FP16, DTYPE_FP32 = 0, 1, 2

_MAX_STRING = 4096
_MAX_REASON = 65535
_U16_MAX = 0xFFFF
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF

# frame-0 fixed prefix of plan_push (offsets 8..84 in the spec table), packed little-endian:
#   plan_epoch Q, n_receivers H, reserved0 H, n_mode_entries I, n_assignments I,
#   n_layers I, n_mtp_layers H, reserved1 H, n_routed_experts I, router_top_k I,
#   hidden_size I, activation_dtype B, reserved2 3s, swarm_yaml_sha256 32s
_PLAN_F0_FMT = "<QHHIIIHHIIIB3s32s"
_PLAN_F0_FIXED = HEADER_SIZE + struct.calcsize(_PLAN_F0_FMT)  # == 84
assert _PLAN_F0_FIXED == 84, _PLAN_F0_FIXED

# plan_ack frame 0 body after the common header: status B, reserved 3s, plan_epoch Q
_ACK_FMT = "<B3sQ"
_ACK_SIZE = HEADER_SIZE + struct.calcsize(_ACK_FMT)  # == 20
assert _ACK_SIZE == 20, _ACK_SIZE

# telemetry_hello frame 0 body after the common header: seq Q, timestamp_ns Q
_HELLO_FMT = "<QQ"
_HELLO_SIZE = HEADER_SIZE + struct.calcsize(_HELLO_FMT)  # == 24
assert _HELLO_SIZE == 24, _HELLO_SIZE

# telemetry_event frame 0 fixed prefix after the common header:
#   seq Q, timestamp_ns Q, intercept_start_ns Q, intercept_end_ns Q,
#   dispatcher_request_id Q, layer_idx I, n_tokens I, n_assignments I,
#   retry_count H, success B, reserved B, n_expert_ids H, reserved H
_TEL_FMT = "<QQQQQIIIHBBHH"
_TEL_FIXED = HEADER_SIZE + struct.calcsize(_TEL_FMT)  # == 68
assert _TEL_FIXED == 68, _TEL_FIXED


class FFSWError(Exception):
    """A strict-channel decode failure (plan-sync). Telemetry never raises this."""


# --- dataclasses -------------------------------------------------------------


@dataclass(frozen=True)
class ReceiverWire:
    receiver_id: int
    management: str
    reop: str
    preload: str


@dataclass
class PlanWire:
    """1:1 with the plan_push payload. A dumb container; validity is not checked here."""

    plan_epoch: int = 0
    n_layers: int = 0
    n_routed_experts: int = 0
    router_top_k: int = 0
    hidden_size: int = 0
    activation_dtype: int = DTYPE_FP32
    swarm_yaml_sha256: bytes = b"\x00" * 32
    mtp_block_idx: tuple = ()  # ascending u32
    receivers: list = field(default_factory=list)      # list[ReceiverWire]
    modes: list = field(default_factory=list)          # list[(block_idx, mode)]
    assignments: list = field(default_factory=list)    # list[(layer_idx, expert_id, receiver_id)]


@dataclass(frozen=True)
class Ack:
    status: int          # 0 accepted, 1 rejected
    plan_epoch: int
    reason: Union[str, None]


@dataclass(frozen=True)
class Hello:
    seq: int
    timestamp_ns: int


@dataclass(frozen=True)
class TelemetryEvent:
    seq: int
    timestamp_ns: int
    intercept_start_ns: int
    intercept_end_ns: int
    dispatcher_request_id: int
    layer_idx: int
    n_tokens: int
    n_assignments: int
    retry_count: int
    success: int
    expert_ids: tuple
    failure_reason: Union[str, None]


@dataclass(frozen=True)
class Drop:
    """A telemetry event the lenient decoder dropped. ``kind`` names why (for counters)."""

    kind: str


# --- small helpers -----------------------------------------------------------


def _u(v, hi, name):
    if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > hi:
        raise FFSWError(f"{name}={v!r} out of range [0, {hi}]")
    return v


def _header(verb: int, flags: int = 0) -> bytes:
    return FFSW_MAGIC + struct.pack("<HBB", FFSW_VERSION, verb, flags)


def _pack_str(s: str) -> bytes:
    data = s.encode("utf-8")
    if len(data) > _MAX_STRING:
        raise FFSWError(f"string exceeds {_MAX_STRING} bytes ({len(data)})")
    return struct.pack("<H", len(data)) + data


# --- plan_push (verb 1) ------------------------------------------------------


def pack_plan_push(p: PlanWire) -> list:
    """Pack a PlanWire into exactly 4 FFSW frames. Range-checks scalars (a codec never
    silently truncates); it does NOT validate placement (that is validate_plan's job)."""
    if len(p.swarm_yaml_sha256) != 32:
        raise FFSWError(f"swarm_yaml_sha256 must be 32 bytes, got {len(p.swarm_yaml_sha256)}")
    n_mtp = len(p.mtp_block_idx)
    f0 = _header(VERB_PLAN_PUSH) + struct.pack(
        _PLAN_F0_FMT,
        _u(p.plan_epoch, _U64_MAX, "plan_epoch"),
        _u(len(p.receivers), _U16_MAX, "n_receivers"),
        0,
        _u(len(p.modes), _U32_MAX, "n_mode_entries"),
        _u(len(p.assignments), _U32_MAX, "n_assignments"),
        _u(p.n_layers, _U32_MAX, "n_layers"),
        _u(n_mtp, _U16_MAX, "n_mtp_layers"),
        0,
        _u(p.n_routed_experts, _U32_MAX, "n_routed_experts"),
        _u(p.router_top_k, _U32_MAX, "router_top_k"),
        _u(p.hidden_size, _U32_MAX, "hidden_size"),
        _u(p.activation_dtype, 0xFF, "activation_dtype"),
        b"\x00\x00\x00",
        bytes(p.swarm_yaml_sha256),
    )
    f0 += struct.pack(f"<{n_mtp}I", *[_u(x, _U32_MAX, "mtp_block_idx") for x in p.mtp_block_idx])

    f1 = bytearray()
    for r in p.receivers:
        f1 += struct.pack("<H", _u(r.receiver_id, _U16_MAX, "receiver_id"))
        f1 += _pack_str(r.management)
        f1 += _pack_str(r.reop)
        f1 += _pack_str(r.preload)

    n_mode = len(p.modes)
    f2 = struct.pack(f"<{n_mode}I", *[_u(b, _U32_MAX, "block_idx") for b, _ in p.modes])
    f2 += struct.pack(f"<{n_mode}B", *[_u(m, 0xFF, "mode") for _, m in p.modes])

    n_ass = len(p.assignments)
    f3 = struct.pack(f"<{n_ass}I", *[_u(l, _U32_MAX, "layer_idx") for l, _, _ in p.assignments])
    f3 += struct.pack(f"<{n_ass}I", *[_u(e, _U32_MAX, "expert_id") for _, e, _ in p.assignments])
    f3 += struct.pack(f"<{n_ass}H", *[_u(rid, _U16_MAX, "receiver_id") for _, _, rid in p.assignments])

    return [f0, bytes(f1), f2, f3]


def unpack_plan_push(frames: list) -> PlanWire:
    """STRICT unpack of a 4-frame plan_push (cross-impl: parse C++-produced bytes).

    Raises FFSWError on any structural malformity. Does NOT run the §3.2 consistency
    matrix (that is validate_plan / the Builder). Enough structure is checked to build a
    faithful PlanWire that re-packs byte-identically."""
    if len(frames) != 4:
        raise FFSWError(f"plan_push must be 4 frames, got {len(frames)}")
    f0, f1, f2, f3 = (bytes(f) for f in frames)
    if len(f0) < _PLAN_F0_FIXED:
        raise FFSWError(f"frame 0 too short ({len(f0)} < {_PLAN_F0_FIXED})")
    if f0[:4] != FFSW_MAGIC:
        raise FFSWError("frame 0 bad magic")
    ver, verb, flags = struct.unpack("<HBB", f0[4:8])
    if ver != FFSW_VERSION:
        raise FFSWError(f"bad ffsw_version {ver}")
    if verb != VERB_PLAN_PUSH:
        raise FFSWError(f"bad verb {verb} (expected plan_push)")
    (plan_epoch, n_receivers, _r0, n_mode, n_ass, n_layers, n_mtp, _r1,
     n_experts, top_k, hidden, adt, _r2, sha) = struct.unpack(
        _PLAN_F0_FMT, f0[8:_PLAN_F0_FIXED])
    if len(f0) != _PLAN_F0_FIXED + 4 * n_mtp:
        raise FFSWError(f"frame 0 length {len(f0)} != 84 + 4*n_mtp ({n_mtp})")
    mtp = struct.unpack(f"<{n_mtp}I", f0[_PLAN_F0_FIXED:]) if n_mtp else ()

    # frame 1: n_receivers records, no trailing bytes.
    receivers = []
    off = 0
    for _ in range(n_receivers):
        if off + 2 > len(f1):
            raise FFSWError("frame 1 truncated (receiver_id)")
        (rid,) = struct.unpack_from("<H", f1, off)
        off += 2
        addrs = []
        for _k in range(3):
            if off + 2 > len(f1):
                raise FFSWError("frame 1 truncated (str len)")
            (slen,) = struct.unpack_from("<H", f1, off)
            off += 2
            if off + slen > len(f1):
                raise FFSWError("frame 1 truncated (str body)")
            try:
                addrs.append(f1[off:off + slen].decode("utf-8"))
            except UnicodeDecodeError as e:
                raise FFSWError(f"frame 1 non-UTF-8 endpoint: {e}") from e
            off += slen
        receivers.append(ReceiverWire(rid, addrs[0], addrs[1], addrs[2]))
    if off != len(f1):
        raise FFSWError(f"frame 1 has {len(f1) - off} trailing bytes")

    # frame 2: 5 * n_mode_entries.
    if len(f2) != 5 * n_mode:
        raise FFSWError(f"frame 2 length {len(f2)} != 5*n_mode_entries ({n_mode})")
    block_idx = struct.unpack(f"<{n_mode}I", f2[:4 * n_mode]) if n_mode else ()
    mode_vals = struct.unpack(f"<{n_mode}B", f2[4 * n_mode:]) if n_mode else ()
    modes = list(zip(block_idx, mode_vals))

    # frame 3: 10 * n_assignments.
    if len(f3) != 10 * n_ass:
        raise FFSWError(f"frame 3 length {len(f3)} != 10*n_assignments ({n_ass})")
    li = struct.unpack(f"<{n_ass}I", f3[:4 * n_ass]) if n_ass else ()
    ei = struct.unpack(f"<{n_ass}I", f3[4 * n_ass:8 * n_ass]) if n_ass else ()
    ri = struct.unpack(f"<{n_ass}H", f3[8 * n_ass:]) if n_ass else ()
    assignments = list(zip(li, ei, ri))

    p = PlanWire(
        plan_epoch=plan_epoch, n_layers=n_layers, n_routed_experts=n_experts,
        router_top_k=top_k, hidden_size=hidden, activation_dtype=adt,
        swarm_yaml_sha256=sha, mtp_block_idx=tuple(mtp),
        receivers=receivers, modes=modes, assignments=assignments)
    return p


# --- plan_ack (verb 2) -------------------------------------------------------


def pack_plan_ack(ack: Ack) -> list:
    """Pack a plan_ack (for cross-impl vectors + tests). 1 frame accepted, 2 rejected."""
    f0 = _header(VERB_PLAN_ACK) + struct.pack(
        _ACK_FMT, _u(ack.status, 0xFF, "status"), b"\x00\x00\x00",
        _u(ack.plan_epoch, _U64_MAX, "plan_epoch"))
    if ack.status == 1:
        reason = (ack.reason or "").encode("utf-8")
        if len(reason) > _MAX_REASON:
            reason = reason[:_MAX_REASON]
        return [f0, reason]
    return [f0]


def unpack_plan_ack(frames: list) -> Ack:
    """STRICT unpack of a plan_ack; raises FFSWError on any malformity (wire §3.3)."""
    if not (1 <= len(frames) <= 2):
        raise FFSWError(f"plan_ack must be 1 or 2 frames, got {len(frames)}")
    f0 = bytes(frames[0])
    if len(f0) != _ACK_SIZE:
        raise FFSWError(f"plan_ack frame 0 must be {_ACK_SIZE} bytes, got {len(f0)}")
    if f0[:4] != FFSW_MAGIC:
        raise FFSWError("plan_ack bad magic")
    ver, verb, flags = struct.unpack("<HBB", f0[4:8])
    if ver != FFSW_VERSION:
        raise FFSWError(f"plan_ack bad version {ver}")
    if verb != VERB_PLAN_ACK:
        raise FFSWError(f"plan_ack bad verb {verb}")
    if flags != 0:
        raise FFSWError(f"plan_ack nonzero flags {flags} (strict channel)")
    status, reserved, plan_epoch = struct.unpack(_ACK_FMT, f0[8:])
    if reserved != b"\x00\x00\x00":
        raise FFSWError("plan_ack reserved nonzero")
    if status not in (0, 1):
        raise FFSWError(f"plan_ack bad status {status}")
    reason = None
    if status == 1:
        if len(frames) != 2:
            raise FFSWError("rejected plan_ack must carry a reason frame")
        reason = bytes(frames[1]).decode("utf-8", errors="replace")
    else:
        if len(frames) != 1:
            raise FFSWError("accepted plan_ack must be exactly 1 frame")
    return Ack(status=status, plan_epoch=plan_epoch, reason=reason)


# --- telemetry (verbs 3, 4) --------------------------------------------------


def pack_telemetry_hello(seq: int = 0, timestamp_ns: int = 0) -> list:
    return [_header(VERB_TELEMETRY_HELLO) + struct.pack(_HELLO_FMT,
            _u(seq, _U64_MAX, "seq"), _u(timestamp_ns, _U64_MAX, "timestamp_ns"))]


def pack_telemetry_event(ev: TelemetryEvent) -> list:
    n_ex = len(ev.expert_ids)
    f0 = _header(VERB_TELEMETRY_EVENT) + struct.pack(
        _TEL_FMT,
        _u(ev.seq, _U64_MAX, "seq"), _u(ev.timestamp_ns, _U64_MAX, "timestamp_ns"),
        _u(ev.intercept_start_ns, _U64_MAX, "intercept_start_ns"),
        _u(ev.intercept_end_ns, _U64_MAX, "intercept_end_ns"),
        _u(ev.dispatcher_request_id, _U64_MAX, "dispatcher_request_id"),
        _u(ev.layer_idx, _U32_MAX, "layer_idx"), _u(ev.n_tokens, _U32_MAX, "n_tokens"),
        _u(ev.n_assignments, _U32_MAX, "n_assignments"),
        _u(ev.retry_count, _U16_MAX, "retry_count"), _u(ev.success, 0xFF, "success"),
        0, _u(n_ex, _U16_MAX, "n_expert_ids"), 0)
    f0 += struct.pack(f"<{n_ex}I", *[_u(e, _U32_MAX, "expert_id") for e in ev.expert_ids])
    frames = [f0]
    if ev.success == 0:
        reason = (ev.failure_reason or "").encode("utf-8")
        if len(reason) > _MAX_STRING:
            reason = reason[:_MAX_STRING]
        frames.append(reason)
    return frames


def unpack_telemetry(frames):
    """LENIENT decode (wire §2/§4): NEVER raises. Returns Hello | TelemetryEvent | Drop.

    Any malformity — wrong magic, unknown version, unknown verb, nonzero flags, a frame
    length-equation failure — returns a ``Drop(kind)`` sentinel the subscriber counts."""
    try:
        if not frames:
            return Drop("empty")
        f0 = bytes(frames[0])
        if len(f0) < HEADER_SIZE or f0[:4] != FFSW_MAGIC:
            return Drop("bad_magic")
        ver, verb, flags = struct.unpack("<HBB", f0[4:8])
        if ver != FFSW_VERSION:
            return Drop("bad_version")
        if flags != 0:
            return Drop("nonzero_flags")
        if verb == VERB_TELEMETRY_HELLO:
            if len(f0) != _HELLO_SIZE or len(frames) != 1:
                return Drop("bad_hello_len")
            seq, ts = struct.unpack(_HELLO_FMT, f0[8:])
            return Hello(seq=seq, timestamp_ns=ts)
        if verb == VERB_TELEMETRY_EVENT:
            if len(f0) < _TEL_FIXED:
                return Drop("bad_event_len")
            fields = struct.unpack(_TEL_FMT, f0[8:_TEL_FIXED])
            (seq, ts, i_start, i_end, rid, layer, ntok, nass,
             retry, success, _rsv0, n_ex, _rsv1) = fields
            if len(f0) != _TEL_FIXED + 4 * n_ex:
                return Drop("bad_event_len")
            expert_ids = struct.unpack(f"<{n_ex}I", f0[_TEL_FIXED:]) if n_ex else ()
            failure_reason = None
            if success == 0:
                if len(frames) != 2:
                    return Drop("bad_failure_frames")
                failure_reason = bytes(frames[1]).decode("utf-8", errors="replace")
            else:
                if len(frames) != 1:
                    return Drop("bad_success_frames")
            return TelemetryEvent(
                seq=seq, timestamp_ns=ts, intercept_start_ns=i_start,
                intercept_end_ns=i_end, dispatcher_request_id=rid, layer_idx=layer,
                n_tokens=ntok, n_assignments=nass, retry_count=retry, success=success,
                expert_ids=tuple(expert_ids), failure_reason=failure_reason)
        return Drop("unknown_verb")
    except Exception:  # noqa: BLE001 — telemetry decode is total; never propagate
        return Drop("exception")
