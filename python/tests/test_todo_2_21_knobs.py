"""todo-2-21 (H-1/H-2/H-3) — repack-parity harness knob unit checks.

All additive, default-byte-preserving passthroughs (D-153 (ff run passthrough) / D-154 (manifest verbatim) / D-155 (worker plain-buffer knob)). Each knob:
absent ⇒ the prior behavior byte-for-byte; present ⇒ the plain-kernel repack-parity path.
These are the V-H1..V-H3 unit checks composed into the PN-8 gate (test-plan §0).

H-3's PN-6-style defeat self-audit lives in test_h3_defeat_audit_witness: the knob wiring
is exercised in both the engage AND the defeated direction so the check has teeth.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]


# ============================ H-1: ff run --no-repack ============================

def test_h1_cli_no_repack_flag_parsed():
    """`--no-repack` parses to args.no_repack (default False)."""
    from ff.cli import build_parser
    p = build_parser()
    assert p.parse_args(["wip", "run-oneshot", "--config", "s.yaml", "--no-repack"]).no_repack is True
    assert p.parse_args(["wip", "run-oneshot", "--config", "s.yaml"]).no_repack is False


def _run_capturing_cmd(tmp_path, monkeypatch, **run_kw):
    """Drive runner.run() with the Builder/subprocess/MasterPlanner mocked; return the argv."""
    import yaml
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    import ff.runner as runner

    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path="/x/head.gguf_ff", shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")

    captured = {}

    class _FakeChild:
        def __init__(self, cmd):
            captured["cmd"] = cmd
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0

    class _FakeReport:
        events = []; dropped_count = 0; seq_gaps = []; hello_seen = False

    class _FakeMP:
        def __init__(self, *a, **k): pass
        def run_session(self, *a, **k): return _FakeReport()
        def close(self): pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)

    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512, n_predict=32,
                    prefill_local=True, **run_kw)
    assert rc == 0
    return captured["cmd"]


def test_h1_runner_appends_no_repack_when_set(tmp_path, monkeypatch):
    cmd = _run_capturing_cmd(tmp_path, monkeypatch, no_repack=True)
    assert "--no-repack" in cmd


def test_h1_runner_omits_no_repack_by_default(tmp_path, monkeypatch):
    """Absent ⇒ the ff-head cmd is byte-identical to the prior binary (additive-only)."""
    cmd = _run_capturing_cmd(tmp_path, monkeypatch)  # no_repack defaults False
    assert "--no-repack" not in cmd


# ============================ H-2: manifest records the knob =====================

def test_h2_emit_manifest_records_repack_knobs(tmp_path):
    """`run_gate.sh --no-repack` + the worker env land VERBATIM in the manifest (D-097 (measurement bundle)).
    The run_gate → ff run forwarding half is witnessed live in the B2/B3 gate evidence."""
    import json
    ev = tmp_path / "ev"
    (ev / "run" / "p1-basic").mkdir(parents=True)
    (ev / "run" / "p1-basic" / "tokens.txt").write_text("1\n2\n")
    r = subprocess.run(
        [sys.executable, str(REPO / "tests/integration/emit_manifest.py"),
         "--evidence", str(ev), "--leg", "g-decl", "--pass", "1",
         "--worker-locality", "same-cpu",
         "--no-repack", "true", "--ff-kggml-repack", "0"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    man = json.loads((ev / "manifest.yaml").read_text())
    assert man["knobs"]["head_no_repack"] is True
    assert man["knobs"]["ff_kggml_repack"] == "0"


def test_h2_emit_manifest_defaults_preserve_deployed_config(tmp_path):
    """No knobs ⇒ head_no_repack False, ff_kggml_repack None (deployed repack-ON default)."""
    import json
    ev = tmp_path / "ev"
    (ev / "run" / "p1-basic").mkdir(parents=True)
    (ev / "run" / "p1-basic" / "tokens.txt").write_text("1\n")
    r = subprocess.run(
        [sys.executable, str(REPO / "tests/integration/emit_manifest.py"),
         "--evidence", str(ev), "--leg", "g", "--pass", "1", "--worker-locality", "same-cpu"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    man = json.loads((ev / "manifest.yaml").read_text())
    assert man["knobs"]["head_no_repack"] is False
    assert man["knobs"]["ff_kggml_repack"] is None


# ============================ H-3: FF_KGGML_REPACK worker knob ===================

def _fake_lib(captured):
    """A minimal stand-in for the configured libffkggml CDLL sufficient to drive load()."""
    class _L:
        def ffkggml_load(self, root, quant, layers, experts, n, repack, errbuf, errlen):
            captured["repack"] = repack
            return 0xBEEF                     # truthy opaque handle
        def ffkggml_hidden(self, s): return 2048
        def ffkggml_activation_fn(self, s): return 0      # silu
        def ffkggml_ctx_new(self, t): return 0xCAFE
        def ffkggml_nbytes_resident(self, s): return 0
        def ffkggml_loaded_pairs(self, s, a, b, c): return 0
        def ffkggml_free(self, s): pass
        def ffkggml_ctx_free(self, c): pass
    return _L()


def _load_with_env(monkeypatch, env_value, captured):
    import ff_backends.ggml_cpu as g
    from ff_backends import GgmlCpuBackend
    from ff_backends.base import BackendConfig, ModelMetadata

    mm = ModelMetadata(hidden_size=2048, ffn_intermediate_size=512, activation_fn="silu",
                       activation_dtype=torch.float32, quant_scheme="q4_k_m",
                       n_experts_per_layer=256)
    cfg = BackendConfig(expert_shard_root="/x/shards",
                        expert_assignment=[(10, 0)], model_metadata=mm,
                        resource_hints={"num_threads": 8})
    monkeypatch.setattr(g, "_lib", lambda: _fake_lib(captured))
    if env_value is None:
        monkeypatch.delenv("FF_KGGML_REPACK", raising=False)
    else:
        monkeypatch.setenv("FF_KGGML_REPACK", env_value)
    b = GgmlCpuBackend(cfg)
    b.load()
    return b


def test_h3_default_is_repack_1(monkeypatch):
    """Unset ⇒ repack=1 threaded to ffkggml_load (the deployed default, byte-preserving)."""
    cap = {}
    b = _load_with_env(monkeypatch, None, cap)
    assert cap["repack"] == 1
    assert b._repack == 1


def test_h3_explicit_1_is_repack_1(monkeypatch):
    cap = {}
    _load_with_env(monkeypatch, "1", cap)
    assert cap["repack"] == 1


def test_h3_zero_threads_repack_0(monkeypatch):
    """FF_KGGML_REPACK=0 ⇒ repack=0 to ffkggml_load (plain q4_K kernels, repack-parity)."""
    cap = {}
    b = _load_with_env(monkeypatch, "0", cap)
    assert cap["repack"] == 0
    assert b._repack == 0


def test_h3_invalid_value_fails_fast(monkeypatch):
    from ff_backends.base import BackendLoadError
    cap = {}
    with pytest.raises(BackendLoadError) as e:
        _load_with_env(monkeypatch, "yes", cap)
    assert "FF_KGGML_REPACK" in str(e.value)


def test_h3_defeat_audit_witness(monkeypatch, capsys):
    """PN-6-style self-audit: the knob has teeth in BOTH directions. With FF_KGGML_REPACK=0
    the load-log witness reads repack=0 AND repack=0 is threaded to the facade; DEFEAT the
    knob (unset) and the SAME code path reverts to repack=1 — so a silent default could not
    masquerade as engagement. Both outputs are asserted (the recorded evidence)."""
    cap_engaged = {}
    _load_with_env(monkeypatch, "0", cap_engaged)
    engaged_log = capsys.readouterr().err
    assert "load_cfg repack=0" in engaged_log
    assert cap_engaged["repack"] == 0

    cap_defeated = {}
    _load_with_env(monkeypatch, None, cap_defeated)   # defeat: unset ⇒ default
    defeated_log = capsys.readouterr().err
    assert "load_cfg repack=1" in defeated_log
    assert cap_defeated["repack"] == 1
