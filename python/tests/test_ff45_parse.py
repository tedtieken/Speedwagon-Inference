"""Phase A — describe body safe-YAML parsing + error-frame robustness (4.5.1 / 4.5.5 / 4.5.8).

The body-parse legs (4.5.5) exercise ``parse_describe_body`` directly. The 4.5.8 error-frame
legs exercise the describe CLIENT's error path (describe.py FLAG_ERROR branch): an error frame
is a UTF-8 STRING surfaced as a DescribeError, NEVER parsed as YAML, and a malformed-UTF-8
error body must not raise a secondary exception. 4.5.1 is the encoder<->parser round-trip.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid

import pytest
import zmq

from ff.builder import BuilderConfig, DescribeError, describe_receiver, parse_describe_body
from ff_worker.wire import (
    FLAG_ERROR, HEADER_SIZE, REOP_VERSION, VERB_DESCRIBE, Header, pack_header,
)


def _yaml(text: str) -> bytes:
    return text.encode("utf-8")


# --- 4.5.8 error-frame path: a live REP that replies with a FLAG_ERROR frame ----------


def _short_ipc() -> str:
    d = os.path.join(tempfile.gettempdir(), f"fferr-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(d, exist_ok=True)
    return "ipc://" + os.path.join(d, "m.sock")


class _ErrorFrameServer:
    """Bind a REP, answer the first describe REQ with a describe-verb FLAG_ERROR frame whose
    frame 1 is ``body`` (raw bytes, possibly invalid UTF-8)."""

    def __init__(self, body: bytes):
        self.endpoint = _short_ipc()
        self.body = body
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        ctx = zmq.Context()
        s = ctx.socket(zmq.REP)
        s.bind(self.endpoint)
        self._ready.set()
        try:
            s.recv_multipart()
            hdr = Header(magic=b"REOP", reop_version=REOP_VERSION, header_size=HEADER_SIZE,
                         verb=VERB_DESCRIBE, flags=FLAG_ERROR, wire_quant_scheme=0,
                         activation_dtype=0, request_id=1, layer_idx=0, n_tokens=0,
                         hidden_dim=0, n_assignments=0)
            s.send_multipart([pack_header(hdr), self.body])
        finally:
            s.close(linger=300)
            ctx.term()

    def __enter__(self):
        self._thread.start()
        self._ready.wait(timeout=5)
        return self

    def __exit__(self, *exc):
        self._thread.join(timeout=5)


def _cfg() -> BuilderConfig:
    # Small budgets: an error frame is fatal immediately (not a readiness retry).
    return BuilderConfig(describe_timeout_ms=2000, ready_wait_ms=2000, poll_ms=100)


def test_describe_error_frame_surfaced_with_identity():
    with _ErrorFrameServer(b"lane load failed: disk full") as srv:
        with pytest.raises(DescribeError) as e:
            describe_receiver(srv.endpoint, _cfg(), identity="recv-7")
    assert e.value.identity == "recv-7"
    assert "lane load failed: disk full" in str(e.value)


def test_error_frame_not_parsed_as_yaml():
    # The error body is itself valid YAML that WOULD parse to a mapping. It must be surfaced
    # verbatim as an error string, never returned as a parsed describe body.
    yaml_looking = b"schema_version: 1\nworker_box_name: sneaky\n"
    with _ErrorFrameServer(yaml_looking) as srv:
        with pytest.raises(DescribeError) as e:
            describe_receiver(srv.endpoint, _cfg(), identity="recv-8")
    # The raw text is echoed in the error (proving it was treated as a string, not parsed).
    assert "schema_version: 1" in str(e.value)


def test_malformed_utf8_error_no_secondary_exception():
    # A truncated/invalid multibyte error body must decode with errors='replace' -> one clean
    # DescribeError, never a leaked UnicodeDecodeError.
    with _ErrorFrameServer(b"\xff\xfe corrupt \x80error") as srv:
        with pytest.raises(DescribeError) as e:
            describe_receiver(srv.endpoint, _cfg(), identity="recv-8b")
    assert not isinstance(e.value, UnicodeDecodeError)
    assert "error response" in str(e.value)


# --- 4.5.1 encoder<->parser round-trip (build_describe_body -> parse_describe_body) ---


def test_describe_roundtrip_field_equality():
    from _worker_helpers import WorkerHarness
    from ff_worker.describe import build_describe_body

    h = WorkerHarness().start()
    try:
        raw = build_describe_body(h.cfg, h.cfg.lanes)
        body = parse_describe_body(raw)
        assert body["schema_version"] == 1
        assert body["reop_version"] == 1
        assert body["supported_reop_versions"] == [1]
        assert body["worker_box_name"] == h.cfg.worker_box_name
        assert body["model_identity"] == h.cfg.model_identity
        mm = body["model_metadata"]
        assert mm["hidden_size"] == h.cfg.hidden_size
        assert mm["ffn_intermediate_size"] == h.cfg.ffn_intermediate_size
        assert mm["n_layers"] == h.cfg.n_layers
        assert mm["moe_layers"] == list(h.cfg.moe_layers)
        assert mm["router_top_k"] == h.cfg.router_top_k
        assert mm["n_routed_experts_per_layer"] == h.cfg.n_routed_experts_per_layer
        assert mm["activation_dtype"] == h.cfg.activation_dtype_name
        lane = body["lane_runners"][0]
        assert lane["lane_name"] == h.cfg.lanes[0].name
        assert lane["backend_kind"] == "pytorch_cpu"
        assert lane["supported_wire_quant_schemes"] == ["none"]
    finally:
        h.stop()


def test_valid_body_parses():
    body = parse_describe_body(_yaml("schema_version: 1\nworker_box_name: b\n"))
    assert body["schema_version"] == 1


def test_yaml_anchor_alias_rejected():
    doc = "a: &x\n  k: 1\nb: *x\n"
    with pytest.raises(DescribeError):
        parse_describe_body(_yaml(doc))


def test_yaml_custom_tag_rejected():
    with pytest.raises(DescribeError):
        parse_describe_body(_yaml("x: !!python/object/apply:os.system ['echo hi']\n"))


def test_body_over_1mib_rejected():
    big = b"k: " + b"a" * (1 << 20)
    with pytest.raises(DescribeError):
        parse_describe_body(big)


def test_top_level_scalar_rejected():
    with pytest.raises(DescribeError):
        parse_describe_body(_yaml("just a scalar\n"))


def test_top_level_list_rejected():
    with pytest.raises(DescribeError):
        parse_describe_body(_yaml("- a\n- b\n"))


def test_bad_utf8_body_no_secondary_exception():
    # A truncated multibyte sequence -> DescribeError, never a raw UnicodeDecodeError leak.
    with pytest.raises(DescribeError):
        parse_describe_body(b"\xff\xfe not utf8")
