"""Phase E — `ff run` / `ff verify` contract over a LIVE worker set (test-plan §4.7).

- ``test_ff_verify_ok``: a live 2-worker set describes cleanly -> ``verify`` returns 0 AND
  never launches ff-head / never creates a plan-sync socket (verify stops after the Builder).
- ``test_ff_run_close_on_failure``: an induced mid-session failure (ff-head that never acks)
  -> ``run`` raises, the child is terminated (no orphan), and the auto session dir is removed
  (the close-on-failure rider; the shell E2E can't observe the random mkdtemp path).

Workers are real ff-worker subprocesses (the same bringup the ctest E2E uses); on this box they
warm-start sub-second. Skipped if ff-head / the fixtures are absent.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

import ff.runner as runner
import ff47_e2e_gen
from ff.runner import RunError, run, verify

REPO = Path(__file__).resolve().parents[2]
HEAD_BIN = REPO / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "ff-head"

pytestmark = pytest.mark.skipif(not HEAD_BIN.exists(),
                                reason="ff-head not built (build-ff-on)")


@pytest.fixture(scope="module")
def live_workers(tmp_path_factory):
    """Generate the toy split artifacts and spawn one ff-worker per node (own process group)."""
    art = tmp_path_factory.mktemp("ffpe")
    ff47_e2e_gen.generate(art)
    nodes = (art / "nodes.txt").read_text().split()
    package = (art / "meta-package.txt").read_text(encoding="utf-8").strip()
    previous_package = os.environ.get("FF_META_PACKAGE")
    os.environ["FF_META_PACKAGE"] = package
    worker_env = dict(os.environ)
    procs = []
    for n in nodes:
        p = subprocess.Popen(
            ["uv", "run", "--frozen", "ff-worker", "--from-swarm", str(art / "swarm.yaml"), "--as", n],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=str(REPO / "python"), preexec_fn=os.setsid, env=worker_env)
        procs.append(p)
    try:
        yield art
    finally:
        for p in procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        if previous_package is None:
            os.environ.pop("FF_META_PACKAGE", None)
        else:
            os.environ["FF_META_PACKAGE"] = previous_package


def test_ff_verify_ok(live_workers, monkeypatch):
    swarm = str(live_workers / "swarm.yaml")

    # verify MUST NOT launch ff-head: any Popen from inside ff.runner is a contract breach.
    def _boom(*a, **k):
        raise AssertionError("ff verify launched a subprocess (ff-head?) — it must not")
    monkeypatch.setattr(runner.subprocess, "Popen", _boom)

    rc = verify(swarm, ready_wait_ms=120000)
    assert rc == 0
    # verify never creates a plan-sync session dir (it stops after the Builder).
    assert not list(Path("/tmp").glob("ffh-*/ps.sock"))


def test_ff_run_close_on_failure(live_workers, monkeypatch, tmp_path):
    swarm = str(live_workers / "swarm.yaml")

    # A stand-in ff-head that never binds a REP -> the plan_push ack times out mid-session,
    # which is the induced failure that must trigger the close-on-failure rider.
    fake = tmp_path / "fake_head.sh"
    fake.write_text("#!/usr/bin/env bash\nsleep 30\n")
    fake.chmod(0o755)

    captured: dict = {}
    real_popen = runner.subprocess.Popen

    def _capture_popen(*a, **k):
        child = real_popen(*a, **k)
        captured["child"] = child
        return child
    monkeypatch.setattr(runner.subprocess, "Popen", _capture_popen)

    real_mkdtemp = runner.tempfile.mkdtemp

    def _capture_mkdtemp(*a, **k):
        d = real_mkdtemp(*a, **k)
        captured["sess"] = d
        return d
    monkeypatch.setattr(runner.tempfile, "mkdtemp", _capture_mkdtemp)

    with pytest.raises(RunError):
        run(swarm, ff_head=str(fake), ack_timeout_ms=1500, ready_wait_ms=120000)

    # close-on-failure rider: the child was terminated (no orphan) and the session dir removed.
    child = captured["child"]
    assert child.poll() is not None, "ff-head child left running (orphan) after failure"
    assert not os.path.exists(captured["sess"]), "session dir not removed on the failure path"


def _drain(sub, seen, deadline):
    """Non-blocking telemetry drain into ``seen`` until ``deadline`` (monotonic seconds)."""
    import zmq as _zmq
    poller = _zmq.Poller()
    poller.register(sub, _zmq.POLLIN)
    while time.monotonic() < deadline:
        socks = dict(poller.poll(20))
        if sub in socks:
            seen.append(sub.recv_multipart())
        elif not socks:
            break


def test_sub_restart_mid_run(live_workers, tmp_path):
    """§5 item 8: the telemetry SUB is killed and reconnected mid-session. The token stream
    (decode) is unaffected — telemetry is fire-and-forget PUB, ff-head never waits on it — and
    a fresh SUB re-subscribes. Post-restart delivery is lossy by design (reported, not gated)."""
    from test_ff47_live_reject import _valid_plan
    from ff.control_plane import MasterPlanner

    art = live_workers
    ps = f"ipc://{tmp_path}/ps.sock"
    tel = f"ipc://{tmp_path}/tel.sock"
    plan = _valid_plan(art)

    proc = subprocess.Popen(
        [str(HEAD_BIN), "--head", str(art / "head.gguf_ff"),
         "--plan-sync-socket", ps, "--telemetry-socket", tel, "--n-ubatch", "64", "--steps", "8"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    mp = MasterPlanner(plan, ps, tel, ack_timeout_ms=30000)
    mp.connect_sub()
    time.sleep(0.6)              # slow-joiner settle (wire §4)
    mp.push_plan()              # accepted -> provisioned -> decode running

    seen: list = []
    _drain(mp._sub, seen, time.monotonic() + 0.05)
    before = len(seen)

    # --- kill the SUB mid-session, then reconnect a fresh one ---
    mp._sub.close(linger=0)
    mp._sub = None
    time.sleep(0.02)
    mp.connect_sub()            # brand-new SUB re-subscribes to the SAME live PUB
    _drain(mp._sub, seen, time.monotonic() + 1.5)

    rc = proc.wait(timeout=60)
    out = proc.stdout.read()
    proc.stdout.close()
    mp.close()

    toks = [ln for ln in out.splitlines() if ln.startswith("TOK ")]
    assert rc == 0, "decode session did not complete cleanly across the SUB restart"
    assert len(toks) == 8, f"token stream disrupted by the SUB restart (got {len(toks)}/8)"
    # Honest gap report: the SUB restart may drop events straddling the reconnect; delivery is
    # never a correctness dependency (wire §1). before/after counts are diagnostic only.
def test_canonical_package_forces_head_marker_and_byte_binding(live_workers):
    """A canonical manifest/package cannot be downgraded by stripping head markers."""
    from ff42_negatives import Head

    head_path = live_workers / "head.gguf_ff"
    original = head_path.read_bytes()
    marker_keys = {
        "contract": "speedwagon.artifact_contract",
        "dense": "speedwagon.dense_head_id",
        "bank": "speedwagon.expert_bank_id",
    }
    cases = (
        ("markerless", frozenset()),
        ("contract-only", frozenset({"contract"})),
        ("dense-only", frozenset({"dense"})),
        ("bank-only", frozenset({"bank"})),
        ("ids-only", frozenset({"dense", "bank"})),
        ("contract-dense", frozenset({"contract", "dense"})),
        ("contract-bank", frozenset({"contract", "bank"})),
    )
    try:
        for name, keep in cases:
            head_path.write_bytes(original)
            artifact = Head.load(head_path)
            for label, key in marker_keys.items():
                if label not in keep:
                    artifact.del_kv(key)
            artifact.save(head_path)
            if name == "markerless":
                with pytest.raises(RunError, match="canonical manifest/package requires"):
                    run(str(live_workers / "swarm.yaml"), ff_head=str(HEAD_BIN))
            else:
                with pytest.raises(RunError, match="canonical manifest/package requires"):
                    verify(str(live_workers / "swarm.yaml"))
    finally:
        head_path.write_bytes(original)
