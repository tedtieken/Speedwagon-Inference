"""todo-2-35 — `ff doctor` read-only diagnostic composition."""

from __future__ import annotations

import yaml

from ff.describe_svc import BoxDescribe, DescribeReport
from ff.doctor import FAIL, PASS, SKIP, run_checks


def _swarm(tmp_path, head_path="/x/head.gguf_ff"):
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path=head_path, shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return str(p)


def _codes(report):
    return {c.code: c.status for c in report.checks}


def test_broken_swarm_config_fail_rest_skip(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("swarm_version: 1\nschema_version: 99\n", encoding="utf-8")
    report = run_checks(str(bad))
    codes = _codes(report)
    assert codes["config.schema"] == FAIL
    # every dependent check is SKIP (not a cascade of raw errors)
    for c in ("model.head", "c8.sha", "worker.describe", "plan.preflight", "split.integrity"):
        assert codes[c] == SKIP
    assert report.failed


def test_valid_config_unreachable_workers(tmp_path, monkeypatch):
    import ff.describe_svc as svc

    def _fake_describe(config, *, boxes=None, describe_timeout_ms=2000, ready_wait_ms=120000):
        rep = DescribeReport(selected=False)
        rep.boxes.append(BoxDescribe(box="b0", node="n0", endpoint="tcp://x:1",
                                     ok=False, error="timed out"))
        return rep
    monkeypatch.setattr(svc, "describe_boxes", _fake_describe)

    report = run_checks(_swarm(tmp_path))
    codes = _codes(report)
    assert codes["config.schema"] == PASS
    # missing head file -> model.source FAIL (path does not exist)
    assert codes["model.source"] == FAIL
    # worker described-fail -> a worker.* FAIL and plan.preflight SKIP (not every worker up)
    assert any(k.startswith("worker.") and v == FAIL for k, v in codes.items())
    assert codes["plan.preflight"] == SKIP
    # shard integrity is opt-in -> SKIP by default
    assert codes["split.integrity"] == SKIP
    assert report.failed


def test_doctor_is_read_only(tmp_path, monkeypatch):
    # doctor writes no files: snapshot the tmp tree before/after.
    import ff.describe_svc as svc
    monkeypatch.setattr(svc, "describe_boxes",
                        lambda *a, **k: DescribeReport(selected=False))
    cfg = _swarm(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    run_checks(cfg)
    after = sorted(p.name for p in tmp_path.iterdir())
    assert before == after


def test_doctor_json_render(tmp_path, monkeypatch, capsys):
    import ff.describe_svc as svc
    import ff.doctor as doctor
    monkeypatch.setattr(svc, "describe_boxes", lambda *a, **k: DescribeReport(selected=False))
    report = run_checks(_swarm(tmp_path))
    doctor.render_report(report, as_json=True)
    import json
    out = json.loads(capsys.readouterr().out)
    assert out["doctor_schema_version"] == 1
    assert "counts" in out and isinstance(out["checks"], list)
