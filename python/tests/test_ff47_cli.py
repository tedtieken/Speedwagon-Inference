"""Phase E/F — CLI wiring, fast failure paths, ack-timeout property, issue-2 umbrella.

The live self-provisioning happy path + gating + teardown + sha-mismatch abort are the
ctest E2E (scripts/run_ff47_e2e.sh); these are the fast, worker-free legs.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml
import zmq

from ff.cli import build_parser
from ff.control_plane import MasterPlanner, MasterPlannerError
from ff.runner import RunError, verify

REPO = Path(__file__).resolve().parents[2]


# --- parser plumbing (supersedes the run/verify stub-exit-2 tests) -----------

def test_run_verify_subcommands_registered():
    # todo-2-35 family tree: `ff run` takes an OPTIONAL --config (launcher preselect); the
    # byte-exact comparator is `ff wip compare-tokens` (--config + --reference-dir + --run-dir).
    parser = build_parser()
    run_args = parser.parse_args(["run", "--config", "x.yaml"])
    assert run_args.config == "x.yaml" and run_args._handler is not None
    assert parser.parse_args(["run"]).config is None    # optional now
    ver_args = parser.parse_args(
        ["wip", "compare-tokens", "--config", "x.yaml", "--reference-dir", "ref", "--run-dir", "run"])
    assert ver_args.config == "x.yaml" and ver_args.reference_dir == "ref"
    assert ver_args.run_dir == "run" and ver_args._handler is not None


def test_compare_tokens_requires_oracle_dirs():
    # todo-2-35: `ff wip compare-tokens` requires --config + --reference-dir + --run-dir.
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["wip", "compare-tokens", "--config", "x.yaml"])   # missing dirs


def test_run_has_no_interactive_flag():
    # CS-1: the one-shot/interactive flags are GONE from the stable `ff run` surface (moved to
    # `ff wip run-oneshot`). `--interactive` is now simply an unknown option (argparse exit 1).
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--interactive"])


def test_run_dispatches_to_launcher(monkeypatch):
    # `ff run` calls ff.launcher.launch(config=...) and returns its status; cli.py is TUI-agnostic.
    import ff.cli as cli
    import ff.launcher as launcher
    seen = {}
    def _fake_launch(*, config=None):
        seen["config"] = config
        return 0
    monkeypatch.setattr(launcher, "launch", _fake_launch)
    parser = build_parser()
    assert cli._handle_run(parser.parse_args(["run", "--config", "s.yaml"])) == 0
    assert seen["config"] == "s.yaml"


def test_run_one_shot_kwargs_still_accepted():
    # The one-shot ff-head harness is retired from the `ff run` SURFACE but survives as the
    # internal runner.run_one_shot service (used by verify/tests); its kwargs still exist.
    import inspect as _inspect
    import ff.runner as runner
    params = _inspect.signature(runner.run_one_shot).parameters
    for kw in ("steps", "prompt_tokens", "events_out", "intercept_timeout_ms",
               "co_residency_policy", "ack_timeout_ms"):
        assert kw in params
    assert runner.run is runner.run_one_shot   # back-compat alias (CS-9)


def test_run_surface_has_no_one_shot_flags(capsys):
    # CS-1: the one-shot flags are GONE from `ff run` entirely (moved to `ff wip run-oneshot`).
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--help"])
    out = capsys.readouterr().out
    for flag in ("--steps", "--prompt-tokens", "--tokens-out", "--events-out", "--ff-head"):
        assert flag not in out, f"{flag} should be absent from `ff run --help`"


def test_wip_run_oneshot_routes_to_harness(monkeypatch):
    # `ff wip run-oneshot --config x --n-predict N --tokens-out ...` routes to the run_one_shot
    # harness (the oracle/gate pipeline entry point).
    import ff.cli as cli
    import ff.runner as runner_mod
    captured = {}
    monkeypatch.setattr(runner_mod, "run_one_shot", lambda config, **kw: captured.update(kw) or 0)
    parser = build_parser()
    args = parser.parse_args(["wip", "run-oneshot", "--config", "s.yaml", "--ff-head", "/b/ff-head",
                              "--n-predict", "4", "--tokens-out", "/t/toks.txt"])
    assert cli._handle_run_oneshot(args) == 0
    assert captured["n_predict"] == 4 and captured["tokens_out"] == "/t/toks.txt"


def test_run_front_door_routes_to_launcher(monkeypatch):
    # bare `ff run` / `ff run --config x` (no one-shot flags) -> the launcher boundary.
    import ff.cli as cli
    import ff.launcher as launcher
    calls = {"n": 0}
    monkeypatch.setattr(launcher, "launch", lambda *, config=None: calls.__setitem__("n", calls["n"] + 1) or 0)
    parser = build_parser()
    assert cli._handle_run(parser.parse_args(["run"])) == 0
    assert cli._handle_run(parser.parse_args(["run", "--config", "s.yaml"])) == 0
    assert calls["n"] == 2


# --- ff verify fails cleanly (fast: bad head path, no live worker) -----------

def test_ff_verify_fails_cleanly(tmp_path):
    # A schema-valid swarm whose head_path does not exist -> RunError before any describe.
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/nope/src.gguf",
                         head_path="/nope/head.gguf_ff", shard_root="/nope/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    with pytest.raises(RunError):
        verify(str(p))


def test_ff_verify_bad_swarm_nonzero(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("swarm_version: 1\nschema_version: 99\n", encoding="utf-8")
    with pytest.raises(RunError):
        verify(str(p))


# --- ack-timeout property (test_ff_run_aborts_on_ack_timeout, unit level) ----

def test_master_planner_ack_timeout_fatal(tmp_path):
    """No REP bound -> plan_push ack times out -> MasterPlannerError (fatal). The full-CLI
    abort path from this is a single code path in ff.runner (raised as RunError)."""
    ep = f"ipc://{tmp_path}/ps.sock"
    tel = f"ipc://{tmp_path}/tel.sock"

    class _Plan:  # a minimal BuiltPlan-shaped stand-in (no-intercept, zero receivers)
        receivers = []
        modes = [(0, 1)]
        assignments = []
        n_layers = 1
        n_routed_experts = 2
        router_top_k = 1
        hidden_size = 32
        activation_dtype = 2
        mtp_block_idx = ()
        swarm_yaml_sha256 = b"\x00" * 32

    mp = MasterPlanner(_Plan(), ep, tel, ack_timeout_ms=300)
    mp.connect_sub()
    t0 = time.monotonic()
    with pytest.raises(MasterPlannerError) as ei:
        mp.push_plan()
    assert time.monotonic() - t0 < 3.0   # bounded by the ack timeout
    # todo-2-25 D-079 (ack-timeout knob): the fatal timeout is LOUD + load-aware — it names the cold-load
    # cause and the actionable knob so a real-model operator does not re-triage it from scratch
    # (2-20a/2-20b run histories: a 24 GB cold head re-read blew the default 10 s window).
    msg = str(ei.value)
    assert "plan_ack timeout after 300 ms" in msg          # still names the value
    assert "--ack-timeout-ms" in msg                        # names the knob
    assert "load" in msg.lower() and "D-079 (ack-timeout knob)" in msg   # names the cause + the decision
    mp.close()


# --- T12 (D-H1): ff-head prompt/parity passthrough flags on `ff run` ---------

# todo-2-35: the `ff run` PARSER-level one-shot-flag tests were retired with the flags (the
# surface moved to the launcher; see test_run_surface_has_no_one_shot_flags). The one-shot
# BEHAVIOR (argv construction, events-out, intercept-timeout, co-residency) is still proven by
# the runner-direct tests below, which call runner.run(...) == runner.run_one_shot directly.


def test_run_constructs_extended_argv(tmp_path, monkeypatch):
    """`ff run` forwards the prompt/parity flags to the ff-head argv verbatim (unit: the
    Builder pipeline + subprocess + MasterPlanner are all mocked — no model, no worker)."""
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
            return 0            # already exited -> run_session stops immediately
        def wait(self, timeout=None):
            return 0

    class _FakeReport:
        events = []
        dropped_count = 0
        seq_gaps = []
        hello_seen = False

    class _FakeMP:
        def __init__(self, *a, **k):
            pass
        def run_session(self, *a, **k):
            return _FakeReport()
        def close(self):
            pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)

    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512, n_predict=32,
                    prompt_tokens="11", expect_prompt_tokens=1, tokens_out="/t/toks.txt",
                    ctx_size=4096, n_batch=2048, threads=16, threads_batch=16,
                    prefill_local=True)
    assert rc == 0
    cmd = captured["cmd"]
    # each flag/value pair appears consecutively in the argv
    def _pair(flag, val):
        i = cmd.index(flag)
        assert cmd[i + 1] == str(val), f"{flag} -> {cmd[i+1]!r} != {val!r}"
    _pair("--n-predict", 32)
    _pair("--prompt-tokens", "11")
    _pair("--expect-prompt-tokens", 1)
    _pair("--tokens-out", "/t/toks.txt")
    _pair("--ctx-size", 4096)
    _pair("--n-batch", 2048)
    _pair("--threads", 16)
    _pair("--threads-batch", 16)
    assert "--prefill-local" in cmd
    # a flag NOT supplied must be absent (additive-only, no accidental defaults)
    assert "--prompt-file" not in cmd and "--top5-out" not in cmd


# --- T12 real-model finding (D-079 (ack-timeout knob)): --ack-timeout-ms CLI knob ---------------

def test_run_events_out_writes_decoded_events_jsonl(tmp_path, monkeypatch):
    """runner.run(events_out=...) persists every TelemetryEvent the session delivers as one
    JSON line (expert_ids as a list), composing with (not replacing) on_event. PN-6 both
    halves: events land on disk verbatim, and omitting events_out writes nothing."""
    import json as _json

    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    import ff.runner as runner
    from ff.seam_wire import TelemetryEvent

    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path="/x/head.gguf_ff", shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")

    fake_events = [
        TelemetryEvent(seq=1, timestamp_ns=10, intercept_start_ns=100, intercept_end_ns=250,
                       dispatcher_request_id=7, layer_idx=10, n_tokens=1, n_assignments=8,
                       retry_count=0, success=1, expert_ids=(3, 140, 200), failure_reason=None),
        TelemetryEvent(seq=2, timestamp_ns=20, intercept_start_ns=300, intercept_end_ns=460,
                       dispatcher_request_id=8, layer_idx=25, n_tokens=1, n_assignments=8,
                       retry_count=0, success=1, expert_ids=(0, 127), failure_reason=None),
    ]

    class _FakeChild:
        def __init__(self, cmd):
            pass
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0

    class _FakeReport:
        events = fake_events
        dropped_count = 0
        seq_gaps = []
        hello_seen = True

    class _FakeMP:
        def __init__(self, *a, **k):
            pass
        def run_session(self, *, on_event, stop_when=None, settle_ms=0, on_plan_ack=None):
            for ev in fake_events:
                on_event(ev)
            return _FakeReport()
        def close(self):
            pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)

    seen = []
    out = tmp_path / "events.jsonl"
    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512,
                    events_out=str(out), on_event=seen.append)
    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec0 = _json.loads(lines[0])
    assert rec0["layer_idx"] == 10 and rec0["expert_ids"] == [3, 140, 200]
    assert rec0["intercept_start_ns"] == 100 and rec0["intercept_end_ns"] == 250
    rec1 = _json.loads(lines[1])
    assert rec1["layer_idx"] == 25 and rec1["expert_ids"] == [0, 127]
    assert len(seen) == 2   # on_event composed, not replaced

    # defeat half: no events_out -> no file side effects
    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512)
    assert rc == 0
    assert len(list(tmp_path.glob("*.jsonl"))) == 1   # still only ours


# --- T13 D-084 (intercept-timeout knob): --intercept-timeout-ms per-intercept deadline knob ---------

def test_run_intercept_timeout_reaches_ff_head_argv(tmp_path, monkeypatch):
    """runner.run(intercept_timeout_ms=N) forwards --intercept-timeout-ms N to the ff-head
    argv; omitting it (None) leaves the flag out (default-absent — the toy/pass-1 argv is
    unchanged)."""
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
        events = []
        dropped_count = 0
        seq_gaps = []
        hello_seen = False

    class _FakeMP:
        def __init__(self, *a, **k):
            pass
        def run_session(self, *a, **k):
            return _FakeReport()
        def close(self):
            pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)

    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512, intercept_timeout_ms=60000)
    assert rc == 0
    cmd = captured["cmd"]
    i = cmd.index("--intercept-timeout-ms")
    assert cmd[i + 1] == "60000"

    # defeat: omitted -> flag absent
    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512)
    assert rc == 0
    assert "--intercept-timeout-ms" not in captured["cmd"]


# --- T13 rider 1 (G2/G5): control-phase transcript lines on `ff run` stdout ---

def test_run_transcript_lines(tmp_path, monkeypatch, capsys):
    """runner prints `plan ACCEPTED (ack_status=0 plan_epoch=…) — PROVISIONED` the instant the
    ack lands (via on_plan_ack) and `hello_seen=` on the session-complete line. PN-6 both
    halves: ENGAGE (both present on success) + DEFEAT (run_gate's grep of a doctored .out that
    omits them exits nonzero — fail-fast)."""
    from ff.seam_wire import Ack
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    import ff.runner as runner

    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path="/x/head.gguf_ff", shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")

    class _FakeChild:
        def __init__(self, cmd):
            pass
        def poll(self):
            return 0
        def wait(self, timeout=None):
            return 0

    class _FakeReport:
        events = []
        dropped_count = 0
        seq_gaps = []
        hello_seen = True

    class _FakeMP:
        def __init__(self, *a, **k):
            pass
        def run_session(self, *, on_event, stop_when=None, settle_ms=0, on_plan_ack=None):
            if on_plan_ack is not None:
                on_plan_ack(Ack(status=0, plan_epoch=3, reason=None))
            return _FakeReport()
        def close(self):
            pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)

    rc = runner.run(str(p), ff_head="/bin/ff-head", n_ubatch=512, n_predict=4,
                    prompt_tokens="1", tokens_out=str(tmp_path / "t.txt"))
    assert rc == 0
    out = capsys.readouterr().out
    # ENGAGE: exactly the strings run_gate greps for (the grep patterns below must match)
    accepted_line = "ff run: plan ACCEPTED (ack_status=0 plan_epoch=3) — PROVISIONED"
    assert accepted_line in out
    assert "hello_seen=True" in out

    # DEFEAT: the run_gate fail-fast greps must reject a transcript missing the lines.
    # (Substring test mirrors run_gate's `grep -q "plan ACCEPTED"` / `grep -q "hello_seen="`;
    # subprocess.run is unavailable here — Popen is monkeypatched module-wide.)
    doctored = "ff run: session complete — 0 telemetry events\n"
    assert "plan ACCEPTED" in out and "hello_seen=" in out            # engage
    assert "plan ACCEPTED" not in doctored and "hello_seen=" not in doctored  # defeat


# --- todo-2-11 (D-f): --co-residency-policy flag + off byte-identical argv --------------


def test_co_residency_policy_defaults_auto_at_runner():
    # --co-residency-policy retired from the `ff run` SURFACE; the runner default is still auto,
    # and its forwarding to the ff-head argv is proven by test_co_residency_*_argv below.
    import inspect as _inspect
    import ff.runner as runner
    assert _inspect.signature(runner.run_one_shot).parameters["co_residency_policy"].default == "auto"


def _fake_run_env(tmp_path, monkeypatch):
    """A co-resident (same-box, all-ipc) swarm + mocked Popen/MP; returns (path, captured)."""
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
        def __init__(self, cmd, **k):
            captured["cmd"] = cmd
            captured["env"] = k.get("env")
        def poll(self): return 0
        def wait(self, timeout=None): return 0

    class _FakeReport:
        events = []; dropped_count = 0; seq_gaps = []; hello_seen = False

    class _FakeMP:
        def __init__(self, *a, **k): pass
        def run_session(self, *a, **k): return _FakeReport()
        def close(self): pass

    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: object())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, *a, **k: _FakeChild(cmd, **k))
    monkeypatch.setattr(runner, "MasterPlanner", _FakeMP)
    return str(p), captured, runner


def test_co_residency_off_is_byte_identical_argv(tmp_path, monkeypatch):
    """policy=off ⇒ no taskset token, no injected --threads, env inherited (None) — the argv is
    byte-identical to the pre-todo head cmd (the honest naive baseline)."""
    path, captured, runner = _fake_run_env(tmp_path, monkeypatch)
    rc = runner.run(path, ff_head="/bin/ff-head", n_ubatch=64, co_residency_policy="off")
    assert rc == 0
    cmd = captured["cmd"]
    assert cmd[0] == "/bin/ff-head"        # NOT wrapped in taskset
    assert "taskset" not in cmd and "--threads" not in cmd
    assert captured["env"] is None         # inherited env (no OMP mutation)


def test_co_residency_auto_wraps_taskset_and_injects_threads(tmp_path, monkeypatch):
    """policy=floor on a co-resident swarm ⇒ ff-head argv is wrapped in `taskset -c <cores>`
    and --threads/--threads-batch are injected (caller passed neither). Head child env carries
    OMP_NUM_THREADS. This is the deployed mechanism the B.2 evidence run exercises."""
    path, captured, runner = _fake_run_env(tmp_path, monkeypatch)
    rc = runner.run(path, ff_head="/bin/ff-head", n_ubatch=64, co_residency_policy="floor")
    assert rc == 0
    cmd = captured["cmd"]
    assert cmd[0] == "taskset" and cmd[1] == "-c"
    i = cmd.index("--threads")
    assert int(cmd[i + 1]) >= 1
    assert "--threads-batch" in cmd
    assert captured["env"] is not None and "OMP_NUM_THREADS" in captured["env"]


def test_co_residency_explicit_threads_not_overridden(tmp_path, monkeypatch):
    """An explicit --threads is never overridden (A.4): the value the caller passed appears in
    the argv exactly once and the pin only adds the taskset prefix."""
    path, captured, runner = _fake_run_env(tmp_path, monkeypatch)
    rc = runner.run(path, ff_head="/bin/ff-head", n_ubatch=64, threads=7,
                    co_residency_policy="floor")
    assert rc == 0
    cmd = captured["cmd"]
    assert cmd.count("--threads") == 1
    i = cmd.index("--threads")
    assert cmd[i + 1] == "7"               # caller's explicit value preserved
    assert cmd[0] == "taskset"             # pin still applied (adds affinity only)


# --- issue-2: the ff-tests umbrella covers every ff-labeled ctest target -----

def test_ff_tests_umbrella_covers_all_ff_targets():
    cmake = (REPO / "cpp" / "ff" / "CMakeLists.txt").read_text()
    # every ctest COMMAND target that is an ff executable must be a dependency of ff-tests.
    # collect add_test COMMAND executables (test-ff-* + ff-head via harness), then check the
    # umbrella's DEPENDS block names each add_executable target.
    import re
    execs = set(re.findall(r"add_executable\((\S+)", cmake))
    # ff-* test executables (exclude fetched/3rd-party); ff-head + test-ff-* only.
    ff_execs = {e for e in execs if e.startswith("test-ff-") or e == "ff-head"}
    umbrella = cmake.split("add_custom_target(ff-tests", 1)[1].split(")", 1)[0]
    missing = [e for e in ff_execs if e not in umbrella]
    assert not missing, f"ff-tests umbrella missing: {missing}"
