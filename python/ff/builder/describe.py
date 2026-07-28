"""Builder-side describe client + safe-YAML parsing (todo-11 / T9 half; describe_v0_v5).

The Builder is the SOLE semantic consumer of describe bodies (Ruling 3 / SI-007): the C++
describe_probe checks only header + frame shape + UTF-8. Here we implement the full §9
matrix's parsing legs: a pyzmq REQ describe client (REOP verb 1) with bounded readiness
retry, and safe-YAML parsing with the §"Parsing safety and size limits" rules (≤ 1 MiB,
no anchors/aliases/custom tags, top-level mapping only).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping

import yaml
import zmq

from ff_worker.wire import (
    FLAG_ERROR, HEADER_SIZE, MAGIC, REOP_VERSION, VERB_DESCRIBE, Header, pack_header, unpack_header,
)

MAX_BODY_BYTES = 1 << 20  # 1 MiB (describe §parsing-safety)
BUILDER_SUPPORTED_REOP = frozenset({1})
# describe v0v6 (SI-029/SI-030): the active body validator accepts schema 1 (legacy) AND schema 2
# (per-layer FFN-layout map). Kept in sync with ff.builder.validate (NIT fix, todo-2-35).
BUILDER_SUPPORTED_SCHEMA = frozenset({1, 2})

# The only response flag bit v0 defines; any other bit set is a malformed response (todo-2-35 L5).
_KNOWN_FLAG_BITS = FLAG_ERROR


@dataclass
class BuilderConfig:
    describe_timeout_ms: int = 2000   # per-attempt REQ timeout
    ready_wait_ms: int = 10000        # total readiness budget (workers may still be importing torch)
    poll_ms: int = 250                # retry cadence


class DescribeError(Exception):
    """A describe transport / wire / parse failure (fatal to session start). Carries the
    contacted identity for diagnosability (§9 tail: name the Receiver)."""

    def __init__(self, message: str, *, identity: str | None = None):
        self.identity = identity
        super().__init__(f"{identity}: {message}" if identity else message)


@dataclass
class DescribeResult:
    reop_header_version: int   # the REOP header frame's reop_version (for the body cross-check)
    body: Mapping             # parsed, safe-YAML mapping


# --- safe-YAML parsing (describe §parsing-safety) ---------------------------


def parse_describe_body(raw: bytes, *, identity: str | None = None) -> Mapping:
    """Parse a describe body: ≤ 1 MiB, valid UTF-8, safe-YAML (no anchors/aliases/custom
    tags), top-level mapping. Raises DescribeError on any violation."""
    if len(raw) > MAX_BODY_BYTES:
        raise DescribeError(f"describe body {len(raw)} bytes exceeds 1 MiB", identity=identity)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise DescribeError(f"describe body is not valid UTF-8: {e}", identity=identity) from e
    # Reject anchors/aliases via the event stream (safe_load permits them; the schema
    # forbids them). A custom/executable tag is rejected by safe_load itself.
    try:
        for ev in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(ev, yaml.events.AliasEvent):
                raise DescribeError("YAML aliases are not permitted", identity=identity)
            if getattr(ev, "anchor", None) is not None:
                raise DescribeError("YAML anchors are not permitted", identity=identity)
    except yaml.YAMLError as e:
        raise DescribeError(f"describe body is not parseable YAML: {e}", identity=identity) from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise DescribeError(f"describe body has an unsafe or unparseable tag: {e}",
                            identity=identity) from e
    if not isinstance(data, Mapping):
        raise DescribeError("describe top-level document is not a mapping", identity=identity)
    return data


# --- REQ describe client ----------------------------------------------------


def _describe_request(request_id: int) -> list:
    hdr = Header(magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE,
                 verb=VERB_DESCRIBE, flags=0, wire_quant_scheme=0, activation_dtype=0,
                 request_id=request_id, layer_idx=0, n_tokens=0, hidden_dim=0, n_assignments=0)
    return [pack_header(hdr)]


def validate_describe_response(header, *, sent_request_id: int, identity: str | None = None) -> None:
    """Semantic validation of a describe response HEADER (todo-2-35 L5 — the checks the C++
    describe_probe deliberately skips, previously ALSO skipped here). Shared by `_one_describe`,
    `ff describe`, and `ff doctor` so no caller re-implements or under-checks the wire.

    Checks: magic, header_size, supported REOP version, verb == DESCRIBE, request-id correlation,
    and no unknown flag bits. Raises DescribeError on any violation. (Frame length + the
    error-flag branch stay in `_one_describe`, which owns the frames; body cross-checks stay in
    `parse_describe_body` + the Builder's `_validate_response_meta`.)"""
    if header.magic != MAGIC:
        raise DescribeError(f"describe response magic {header.magic!r} != {MAGIC!r}",
                            identity=identity)
    if header.header_size != HEADER_SIZE:
        raise DescribeError(
            f"describe response header_size {header.header_size} != {HEADER_SIZE}",
            identity=identity)
    if header.reop_version not in BUILDER_SUPPORTED_REOP:
        raise DescribeError(
            f"describe response REOP version {header.reop_version} unsupported "
            f"(builder supports {sorted(BUILDER_SUPPORTED_REOP)})", identity=identity)
    if header.verb != VERB_DESCRIBE:
        raise DescribeError(f"describe response verb {header.verb} != describe({VERB_DESCRIBE})",
                            identity=identity)
    if header.request_id != sent_request_id:
        raise DescribeError(
            f"describe response request_id {header.request_id} != sent {sent_request_id} "
            f"(correlation failure — stale or mismatched reply)", identity=identity)
    unknown = header.flags & ~_KNOWN_FLAG_BITS
    if unknown:
        raise DescribeError(
            f"describe response sets unknown flag bits 0x{unknown:04x}", identity=identity)


def _one_describe(ctx: zmq.Context, endpoint: str, timeout_ms: int, identity: str,
                  request_id: int = 1) -> DescribeResult:
    """One describe round-trip (fresh REQ socket). Raises DescribeError; a transport
    timeout raises with a 'not ready' message the retry loop recognises."""
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, timeout_ms)
    s.connect(endpoint)
    try:
        s.send_multipart(_describe_request(request_id))
        frames = s.recv_multipart()
    except zmq.Again as e:
        raise DescribeError("describe timed out (worker not ready?)", identity=identity) from e
    finally:
        s.close(linger=0)

    if len(frames) != 2:
        raise DescribeError(f"describe response has {len(frames)} frames, expected 2", identity=identity)
    try:
        hdr = unpack_header(frames[0])
    except Exception as e:  # noqa: BLE001
        raise DescribeError(f"describe response header malformed: {e}", identity=identity) from e
    # todo-2-35 L5: full header validation (magic/size/version/verb/request-id/flags) BEFORE the
    # error-flag branch and BEFORE parsing the body.
    validate_describe_response(hdr, sent_request_id=request_id, identity=identity)
    if hdr.flags & FLAG_ERROR:
        # Error frame: frame 1 is a UTF-8 string, NOT a YAML body (§6). Never parse it as
        # YAML; never raise a secondary exception on bad UTF-8 (4.5.8 -> errors='replace').
        text = frames[1].decode("utf-8", errors="replace")
        raise DescribeError(f"receiver returned an error response: {text}", identity=identity)
    body = parse_describe_body(frames[1], identity=identity)
    # Body/header REOP-version agreement (describe v0v6): the body's declared reop_version must
    # match the accepted header version — a divergence means an inconsistent responder.
    body_ver = body.get("reop_version")
    if body_ver is not None and body_ver != hdr.reop_version:
        raise DescribeError(
            f"describe body reop_version {body_ver} disagrees with header {hdr.reop_version}",
            identity=identity)
    return DescribeResult(reop_header_version=hdr.reop_version, body=body)


def describe_receiver(endpoint: str, cfg: BuilderConfig, *, identity: str = "",
                      ctx: zmq.Context | None = None) -> DescribeResult:
    """Describe one Receiver at ``endpoint`` (connect form), with bounded readiness retry
    (cfg.ready_wait_ms / cfg.poll_ms). A wire/parse error is fatal immediately; only a
    transport timeout is retried until the readiness budget elapses."""
    own_ctx = ctx is None
    ctx = ctx or zmq.Context.instance()
    deadline = time.monotonic() + cfg.ready_wait_ms / 1000.0
    last: DescribeError | None = None
    try:
        while True:
            try:
                return _one_describe(ctx, endpoint, cfg.describe_timeout_ms, identity or endpoint)
            except DescribeError as e:
                last = e
                if "not ready" not in str(e) and "timed out" not in str(e):
                    raise  # a real wire/parse error is not a readiness condition
                if time.monotonic() >= deadline:
                    raise DescribeError(
                        f"worker never became ready within {cfg.ready_wait_ms} ms "
                        f"(last: {e})", identity=identity or endpoint) from e
                time.sleep(cfg.poll_ms / 1000.0)
    finally:
        if own_ctx:
            ctx.term()
