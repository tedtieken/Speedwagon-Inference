"""Group 4.4 describe handler (test-plan §3.5 tests 43-46)."""

from __future__ import annotations

import yaml
import pytest

from _worker_helpers import WorkerHarness, describe_frames, make_header
from ff_worker.wire import FLAG_ERROR, VERB_DESCRIBE, pack_header, unpack_header

# hld §5 verbatim field lists (lesson-11: transcribed from describe_v0_v5 §10).
TOP_REQUIRED = ["schema_version", "reop_version", "supported_reop_versions",
                "worker_box_name", "model_identity", "model_metadata", "lane_runners"]
META_REQUIRED = ["hidden_size", "ffn_intermediate_size", "activation_fn", "activation_dtype",
                 "weight_dtype_or_quant", "n_routed_experts_per_layer", "router_top_k",
                 "n_layers", "moe_layers"]
LANE_REQUIRED = ["lane_name", "backend_kind", "activation_dtype",
                 "supported_wire_quant_schemes", "loaded_experts", "memory_footprint_bytes"]


@pytest.fixture()
def h():
    harness = WorkerHarness().start()
    yield harness
    harness.stop()


def test_describe_roundtrip(h):
    resp = h.request_management(describe_frames(request_id=99))
    rh = unpack_header(resp[0])
    assert rh.verb == VERB_DESCRIBE
    assert rh.request_id == 99
    assert rh.flags == 0
    assert len(resp[1]) <= (1 << 20)

    body = yaml.safe_load(resp[1].decode("utf-8"))
    for field in TOP_REQUIRED:
        assert field in body, f"missing top-level {field}"
    assert body["schema_version"] == 1
    assert body["reop_version"] == 1
    assert body["supported_reop_versions"] == [1]
    assert body["worker_box_name"] == h.cfg.worker_box_name
    assert body["model_identity"] == h.cfg.model_identity

    mm = body["model_metadata"]
    for field in META_REQUIRED:
        assert field in mm, f"missing model_metadata.{field}"
    assert mm["hidden_size"] == h.cfg.hidden_size
    assert mm["ffn_intermediate_size"] == h.cfg.ffn_intermediate_size
    assert mm["activation_fn"] == "silu"
    assert mm["activation_dtype"] == h.cfg.activation_dtype_name
    assert mm["weight_dtype_or_quant"] == h.cfg.weight_dtype_or_quant
    assert mm["n_routed_experts_per_layer"] == h.cfg.n_routed_experts_per_layer
    assert mm["router_top_k"] == h.cfg.router_top_k
    assert mm["n_layers"] == h.cfg.n_layers
    assert mm["moe_layers"] == list(h.cfg.moe_layers)

    assert len(body["lane_runners"]) == 1
    lane = body["lane_runners"][0]
    for field in LANE_REQUIRED:
        assert field in lane, f"missing lane_runner.{field}"
    assert lane["lane_name"] == "lane0"
    assert lane["backend_kind"] == "pytorch_cpu"
    assert lane["activation_dtype"] == mm["activation_dtype"]
    assert lane["supported_wire_quant_schemes"] == ["none"]
    assert lane["memory_footprint_bytes"] > 0
    le = lane["loaded_experts"]
    assert le == [{"layer": 1, "expert_ids": [0, 1, 2, 3]}]
    for entry in le:
        ids = entry["expert_ids"]
        assert ids == sorted(ids) and len(ids) == len(set(ids))  # sorted asc, no dups

    # Emitted YAML carries no tags/anchors: re-parse with the strict safe loader.
    yaml.load(resp[1].decode("utf-8"), Loader=yaml.SafeLoader)


@pytest.mark.parametrize("field,reason", [
    ("n_tokens", "describe-nonzero-field"),
    ("n_assignments", "describe-nonzero-field"),
    ("layer_idx", "describe-nonzero-field"),
    ("hidden_dim", "describe-nonzero-field"),
    ("activation_dtype", "describe-nonzero-field"),
    # wire_quant_scheme nonzero fires the common-header H6 branch FIRST
    # (bad-quant-scheme) — lesson-13: assert the branch that actually fires.
    ("wire_quant_scheme", "bad-quant-scheme"),
])
def test_describe_rejects_nonzero_dimensional_fields(h, field, reason):
    hdr = make_header(verb=VERB_DESCRIBE, **{field: 1})
    resp = h.request_management([pack_header(hdr)])
    rh = unpack_header(resp[0])
    assert rh.flags & FLAG_ERROR
    assert resp[1].decode("utf-8").split(":", 1)[0] == reason


def test_describe_rejects_frame_count_2(h):
    frames = describe_frames() + [b"\x00\x00\x00\x00"]
    resp = h.request_management(frames)
    assert unpack_header(resp[0]).flags & FLAG_ERROR
    assert resp[1].decode("utf-8").split(":", 1)[0] == "bad-frame-count"


def test_describe_worker_box_name_is_box_not_node():
    """worker_box_name names the enclosing Box, not the lane/node (S1-adjacent)."""
    harness = WorkerHarness(worker_box_name="the-reference-workstation-box").start()
    try:
        resp = harness.request_management(describe_frames())
        body = yaml.safe_load(resp[1].decode("utf-8"))
        assert body["worker_box_name"] == "the-reference-workstation-box"
        assert body["worker_box_name"] != body["lane_runners"][0]["lane_name"]
    finally:
        harness.stop()
