"""todo-2-35 — `ff describe` service + the hardened REOP response validation (L5)."""

from __future__ import annotations

import pytest
import yaml

from ff.builder import DescribeError
from ff.builder.describe import validate_describe_response
from ff.describe_svc import DescribeSvcError, describe_boxes
from ff_worker.wire import FLAG_ERROR, HEADER_SIZE, MAGIC, REOP_VERSION, VERB_DESCRIBE, Header


def _hdr(**kw):
    base = dict(magic=MAGIC, reop_version=REOP_VERSION, header_size=HEADER_SIZE,
                verb=VERB_DESCRIBE, flags=0, wire_quant_scheme=0, activation_dtype=0,
                request_id=1, layer_idx=0, n_tokens=0, hidden_dim=0, n_assignments=0)
    base.update(kw)
    return Header(**base)


# ── L5: header validation matrix ────────────────────────────────────────────────────────────
def test_validate_response_accepts_good_header():
    validate_describe_response(_hdr(), sent_request_id=1)   # no raise


def test_validate_response_rejects_bad_magic():
    with pytest.raises(DescribeError):
        validate_describe_response(_hdr(magic=b"XXXX"), sent_request_id=1)


def test_validate_response_rejects_bad_version():
    with pytest.raises(DescribeError):
        validate_describe_response(_hdr(reop_version=99), sent_request_id=1)


def test_validate_response_rejects_request_id_mismatch():
    with pytest.raises(DescribeError) as e:
        validate_describe_response(_hdr(request_id=7), sent_request_id=1)
    assert "correlation" in str(e.value)


def test_validate_response_rejects_wrong_verb():
    with pytest.raises(DescribeError):
        validate_describe_response(_hdr(verb=2), sent_request_id=1)


def test_validate_response_rejects_unknown_flag_bits():
    with pytest.raises(DescribeError):
        validate_describe_response(_hdr(flags=FLAG_ERROR | 0x8000), sent_request_id=1)


def test_validate_response_rejects_bad_header_size():
    with pytest.raises(DescribeError):
        validate_describe_response(_hdr(header_size=39), sent_request_id=1)


# ── the describe SERVICE (worker calls mocked) ──────────────────────────────────────────────
def _swarm(tmp_path):
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path="/x/head.gguf_ff", shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return str(p)


class _Res:
    def __init__(self, body):
        self.body = body


# A healthy describe body carries the fields the M5 standalone validator checks: a supported
# schema_version, a resolvable reop_version (supported_reop_versions must contain 1), and the
# contacted box name.
_BOX = "toy_moe_pattern_b-box"
_BODY = {"schema_version": 1, "reop_version": 1, "supported_reop_versions": [1],
         "worker_box_name": _BOX, "model_identity": "toy",
         "model_metadata": {"n_layers": 4},
         "lane_runners": [{"lane_name": "l0", "loaded_experts": [{"layer": 0, "expert_ids": [0, 1]}]}]}


def test_describe_all_boxes_ok(tmp_path, monkeypatch):
    import ff.describe_svc as svc
    monkeypatch.setattr(svc, "describe_receiver", lambda ep, cfg, identity, ctx: _Res(dict(_BODY)))
    report = describe_boxes(_swarm(tmp_path))
    assert report.ok and not report.selected
    assert all(b.ok and b.body["model_identity"] == "toy" for b in report.boxes)


def test_describe_rejects_empty_body(tmp_path, monkeypatch):
    # M5: a transport-successful but EMPTY describe body must not read as healthy.
    import ff.describe_svc as svc
    monkeypatch.setattr(svc, "describe_receiver", lambda ep, cfg, identity, ctx: _Res({}))
    report = describe_boxes(_swarm(tmp_path))
    assert not report.ok
    assert any("empty" in (b.error or "") for b in report.boxes)


def test_describe_node_selector(tmp_path, monkeypatch):
    # Decision 6: --node selects the exact worker process/role instance.
    import ff.describe_svc as svc
    monkeypatch.setattr(svc, "describe_receiver", lambda ep, cfg, identity, ctx: _Res(dict(_BODY)))
    report = describe_boxes(_swarm(tmp_path), nodes=["toy_moe_pattern_b-worker-0"])
    assert report.ok and report.selected
    assert all(b.node == "toy_moe_pattern_b-worker-0" for b in report.boxes)


def test_describe_failure_exits_nonzero(tmp_path, monkeypatch):
    import ff.describe_svc as svc

    def _boom(ep, cfg, identity, ctx):
        raise DescribeError("timed out", identity=identity)
    monkeypatch.setattr(svc, "describe_receiver", _boom)
    report = describe_boxes(_swarm(tmp_path))
    assert not report.ok
    assert all(not b.ok and "timed out" in b.error for b in report.boxes)


def test_describe_unknown_box_exit_3(tmp_path, monkeypatch):
    import ff.describe_svc as svc
    monkeypatch.setattr(svc, "describe_receiver", lambda *a, **k: _Res(dict(_BODY)))
    with pytest.raises(DescribeSvcError) as e:
        describe_boxes(_swarm(tmp_path), boxes=["no-such-box"])
    assert e.value.exit_code == 3


def test_describe_broken_swarm_exit_3(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("swarm_version: 1\nschema_version: 99\n", encoding="utf-8")
    with pytest.raises(DescribeSvcError) as e:
        describe_boxes(str(bad))
    assert e.value.exit_code == 3
