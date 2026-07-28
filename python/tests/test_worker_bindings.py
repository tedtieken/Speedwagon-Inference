"""todo-2-33 — `ff worker diagnose-bindings` self-check (spec-v1 §3, AC-3/AC-4).

The seed mandate: a mis-bound worker fails LOUD at start with NO fallback. Probes are injected
so device-mismatch / missing-shard / unknown cases are deterministic without real hardware.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ff_worker.bindings import BindingReport, Probes, diagnose_bindings


@dataclass
class _Lane:
    name: str
    backend: str


@dataclass
class _Config:
    worker_box_name: str = "the-reference-workstation"
    node_name: str = "the-reference-workstation-worker"
    shard_root: str = "/definitely/not/here-xyz"
    management_endpoint: str = "ipc:///tmp/ff/none/mgmt.sock"
    reop_endpoint: str = "ipc:///tmp/ff/none/reop.sock"
    preload_endpoint: str = "ipc:///tmp/ff/none/preload.sock"
    lanes: list = field(default_factory=lambda: [_Lane("the-reference-workstation-lane-0-cpu", "pytorch_cpu")])


def _probes(**over):
    base = dict(
        backend_available=lambda b: True if b == "pytorch_cpu" else None,
        ram_total_bytes=lambda: 64 * 1024 ** 3,
        shard_root_readable=lambda root: True,
        shard_root_free_bytes=lambda root: 500 * 1024 ** 3,
    )
    base.update(over)
    return Probes(**base)


def test_valid_cpu_config_passes():
    rep = diagnose_bindings(_Config(), _probes())
    assert rep.overall == "pass"
    assert isinstance(rep, BindingReport)


def test_requested_gpu_not_realized_is_fatal_no_fallback():
    cfg = _Config(lanes=[_Lane("g", "pytorch_cuda")])
    rep = diagnose_bindings(cfg, _probes(backend_available=lambda b: b == "pytorch_cpu"))
    assert rep.overall == "fail"
    codes = {c.code for c in rep.checks}
    assert "backend_unavailable" in codes
    # NO fallback: nothing in the report silently downgrades cuda -> cpu
    assert all("fallback" not in (c.detail.lower()) or c.status == "fail" for c in rep.checks)


def test_unknown_backend_is_unknown_not_pass():
    cfg = _Config(lanes=[_Lane("g", "pytorch_cuda")])
    rep = diagnose_bindings(cfg, _probes(backend_available=lambda b: None))
    statuses = {c.name: c.status for c in rep.checks}
    assert statuses["backend[g]"] == "unknown"
    assert rep.overall == "pass"  # unknown alone is not a hard fail, but is never rewritten to pass
    assert not any(c.code == "backend_realized" for c in rep.checks if c.name == "backend[g]")


def test_unreadable_shard_root_is_fatal():
    rep = diagnose_bindings(_Config(), _probes(shard_root_readable=lambda root: False))
    assert rep.overall == "fail"
    assert any(c.code == "shard_root_unreadable" for c in rep.checks)


def test_json_report_is_versioned_and_deterministic():
    rep = diagnose_bindings(_Config(), _probes())
    doc = json.loads(rep.to_json())
    assert doc["report_version"] == 1
    assert doc["overall"] == "pass"
    assert doc["box_name"] == "the-reference-workstation"
    assert isinstance(doc["checks"], list) and doc["checks"]


def test_human_report_leads_with_pass_fail_line():
    rep = diagnose_bindings(_Config(), _probes(shard_root_readable=lambda root: False))
    text = rep.render_human()
    assert text.splitlines()[0] == "WORKER BINDING CHECK: FAIL"
