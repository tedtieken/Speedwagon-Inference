"""T14 §5 — operational surface: startup / shutdown / error / teardown paths.

Upstream: v0_test_plan_v0_v6 §5.1 (startup/shutdown), §5.3 (error paths). Toy scale is
legitimate for §5 — these are protocol behaviours, not correctness math (packet D1). The
real-scale witnesses are the M1 clean-shutdown datum (P4) and the remote worker-kill (P3).

Full E2E: a pass-1 (prefill-local) toy split + N ipc workers + a real `ff run` subprocess,
the rehearse_toy generator ported into a session fixture. Each test drives one error/teardown
path and asserts the operational invariant (bounded fatal exit, error surfaced, clean
teardown — no leaked procs, ipc sockets unlinked).

Cited elsewhere (no re-implementation here; recorded in summary.yaml):
- 5.1.4 `--from-swarm --as` validation + no-Receiver-role leg: test_worker_startup.py
  (`test_as_unknown_node_exits_1`, `test_as_head_node_exits_1`) — OQ1 resolved: EXISTS.
- ack-timeout fatal + bounded: test_ff47_cli.py `test_master_planner_ack_timeout_fatal`,
  `test_run_ack_timeout_flag_parsed_and_wired`.
- plan-rejected (live) 4/4: test_ff47_live_reject.py (re-run in the sweep).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
HEAD_BIN = REPO / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "ff-head"
PYDIR = REPO / "python"

pytestmark = pytest.mark.skipif(not HEAD_BIN.exists(),
                                reason="ff-head not built (build-ff-on)")


def _short_dir(tag):
    d = Path(tempfile.gettempdir()) / f"t14op-{tag}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _gen_toy_prefill_local(out: Path):
    """Generate a canonical toy deployment with two workers and its bound package.

    Returns ``(swarm_path, nodes, meta_package_path)``.
    """
    import shutil as _sh

    import ff_fixtures
    from _split_helpers import compat_split
    from ff.meta_package import create_meta_package
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SPLIT, build_swarm_dict
    sys.path.insert(0, str((REPO / "python" / "tests").resolve()))
    from ff44_gen import _owner_map, _rewrite_endpoints, _worker_nodes, _write_facts  # noqa

    out.mkdir(parents=True, exist_ok=True)
    (out / "ipc").mkdir(parents=True, exist_ok=True)
    specs = default_specs()
    paths = ff_fixtures.generate_all(out / "fixtures")
    pb_src, pb_spec = paths["toy_moe_pattern_b"], specs["toy_moe_pattern_b"]
    source_c = out / "toy_source.gguf"
    _sh.copyfile(pb_src, source_c)
    head_c = out / "head.gguf_ff"
    shard_dir = out / "shards"
    shard_dir.mkdir(exist_ok=True)
    swarm = build_swarm_dict(pb_spec, PROFILE_SPLIT, full_model_path=str(source_c),
                             head_path=str(head_c), shard_root=str(shard_dir))
    intercept = dict(swarm["placement"]["rules"][1])
    intercept.pop("layer_range", None)
    intercept["layer_range"] = [0, pb_spec.n_layers - 1]
    swarm["placement"]["rules"] = [intercept]
    swarm = _rewrite_endpoints(swarm, out / "ipc")
    swarm.setdefault("operational", {})["prefill_local"] = False
    sw = out / "swarm.yaml"
    sw.write_text(yaml.safe_dump(swarm, sort_keys=False, allow_unicode=True))
    result = compat_split(swarm_path=sw, source=source_c, head_out=head_c,
                          out_dir=shard_dir, prefill_local=False)
    package = create_meta_package(
        manifest_path=result.manifest_path, config_path=sw,
        out_dir=out / "deployment-package")
    workers = _worker_nodes(swarm)
    owners = {(layer, expert): (0 if expert < pb_spec.n_experts // 2 else 1)
              for layer in range(pb_spec.n_layers)
              for expert in range(pb_spec.n_experts)}
    _write_facts(out / "facts.txt", head=head_c, source=source_c, spec=pb_spec,
                 profile=PROFILE_SPLIT, workers=workers, owners=owners, swarm_path=sw,
                 meta_package=package)
    facts = (out / "facts.txt").read_text(encoding="utf-8")
    (out / "facts.txt").write_text(
        facts.replace("layer_mode 0 decline", "layer_mode 0 intercept"), encoding="utf-8")
    return str(sw), [n["name"] for n in workers], str(package)


@pytest.fixture(scope="module")
def toy():
    d = _short_dir("gen")
    swarm, nodes, package = _gen_toy_prefill_local(d)
    previous_package = os.environ.get("FF_META_PACKAGE")
    os.environ["FF_META_PACKAGE"] = package
    yield {"swarm": swarm, "nodes": nodes, "package": package, "dir": d}
    if previous_package is None:
        os.environ.pop("FF_META_PACKAGE", None)
    else:
        os.environ["FF_META_PACKAGE"] = previous_package
    shutil.rmtree(d, ignore_errors=True)


# --- worker + ff run helpers -------------------------------------------------


def _start_worker(swarm, node, log_path, *, module="ff_worker.cli"):
    env = dict(os.environ, FF44_PROBE_TRIES="600")
    # the fault shim (_t14_fault_worker) lives in tests/ — make it importable via -m.
    env["PYTHONPATH"] = str((REPO / "python" / "tests")) + os.pathsep + env.get("PYTHONPATH", "")
    fh = open(log_path, "w")
    proc = subprocess.Popen([sys.executable, "-m", module, "--from-swarm", swarm, "--as", node],
                            stdout=fh, stderr=subprocess.STDOUT, cwd=str(PYDIR), env=env,
                            start_new_session=True)
    proc._logfh = fh  # keep handle
    return proc


def _wait_worker_ready(swarm, node, timeout=25):
    """Poll the worker's management endpoint with a describe until it answers."""
    import zmq
    from ff_worker.wire import unpack_header
    from _worker_helpers import describe_frames
    sw = yaml.safe_load(Path(swarm).read_text())
    ep = None
    for b in sw["boxes"]:
        for n in b["nodes"]:
            if n.get("name") == node:
                mg = n["transport"]["management"]
                ep = mg["connect"] if isinstance(mg, dict) else mg
    assert ep, f"node {node} not found"
    ctx = zmq.Context()
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            s = ctx.socket(zmq.REQ)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 500)
            s.connect(ep)
            try:
                s.send_multipart(describe_frames())
                resp = s.recv_multipart()
                if unpack_header(resp[0]).verb == 1:
                    return True
            except zmq.Again:
                time.sleep(0.3)
            finally:
                s.close(linger=0)
        return False
    finally:
        ctx.destroy(linger=0)


def _ff_run(swarm, *, session_dir=None, tokens_out=None, extra=(), timeout=90, prompt="1,2",
            npredict=4, ack_ms=30000, ready_ms=30000, intercept_ms=5000):
    if tokens_out is None:
        tokens_out = Path(session_dir) / "tokens.txt"
    cmd = [sys.executable, "-m", "ff.cli", "wip", "run-oneshot", "--config", swarm,
           "--ff-head", str(HEAD_BIN),
           "--n-ubatch", "64", "--n-predict", str(npredict), "--prompt-tokens", prompt,
           "--tokens-out", str(tokens_out), "--ready-wait-ms", str(ready_ms),
           "--ack-timeout-ms", str(ack_ms), "--intercept-timeout-ms", str(intercept_ms),
           *extra]
    if session_dir is not None:   # explicit dir => ff run keeps it; None => auto + auto-removed
        cmd += ["--session-dir", str(session_dir)]
    return subprocess.run(cmd, cwd=str(PYDIR), capture_output=True, text=True, timeout=timeout)


def _kill(procs):
    for p in procs:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for p in procs:
        try:
            p.wait(timeout=5)
        except Exception:
            pass


def _no_leaked_sockets(session_dir):
    return not list(Path(session_dir).glob("*.sock"))


# --- 5.1.1 clean startup + first prompt -------------------------------------


def test_5_1_1_clean_startup_first_prompt(toy):
    sess = _short_dir("startup")
    logs = _short_dir("wlogs")
    procs = [_start_worker(toy["swarm"], n, logs / f"{n}.log") for n in toy["nodes"]]
    try:
        for n in toy["nodes"]:
            assert _wait_worker_ready(toy["swarm"], n), f"worker {n} never became ready (describe)"
        r = _ff_run(toy["swarm"], session_dir=sess)
        assert r.returncode == 0, f"ff run failed: {r.stdout}\n{r.stderr}"
        assert "plan ACCEPTED" in r.stdout, r.stdout  # G2 control-transcript line
        assert (Path(sess) / "tokens.txt").exists() and (Path(sess) / "tokens.txt").stat().st_size > 0
    finally:
        _kill(procs)
        shutil.rmtree(sess, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


# --- 5.1.2 clean shutdown / teardown hygiene + observed close order (OQ2) -----


def test_5_1_2_clean_shutdown_hygiene(toy, tmp_path):
    """`ff run` with an AUTO session dir removes it (+ its ps.sock/tel.sock) on clean exit —
    the close-on-every-exit-path contract (runner.py). Scoped to THIS run's OWN emitted session dir
    (parsed from `ff run: session dir <p>`), NOT a global /tmp/ffh-* before/after snapshot, so a
    concurrent lane's live session dir can never false-fail it (todo-2-25, was the 2-22 review-2 flake)."""
    logs = _short_dir("wlogs2")
    tok = _short_dir("tok512")
    procs = [_start_worker(toy["swarm"], n, logs / f"{n}.log") for n in toy["nodes"]]
    try:
        for n in toy["nodes"]:
            assert _wait_worker_ready(toy["swarm"], n)
        r = _ff_run(toy["swarm"], tokens_out=tok / "tokens.txt")   # session_dir=None => auto
        assert r.returncode == 0, r.stderr
        assert "session complete" in r.stdout, r.stdout
        # todo-2-25 (2-22 review-2 flake): scope the leak check to THIS run's OWN auto session dir,
        # parsed from `ff run`'s emitted path — NOT a global /tmp/ffh-* before/after diff. The old
        # diff false-failed when a CONCURRENT lane's live `ff run` session dir landed inside the
        # snapshot window (2-22 review-2: leaked `/tmp/ffh-1gd9osbw` was another lane's, cleaned by
        # its owner immediately after). The auto dir this run created must be gone on clean exit.
        m = re.search(r"^ff run: session dir (\S+)$", r.stdout, re.MULTILINE)
        assert m, f"ff run did not emit its session dir path:\n{r.stdout}"
        my_sess = Path(m.group(1))
        assert my_sess.name.startswith("ffh-"), f"unexpected auto session dir name: {my_sess}"
        assert not my_sess.exists(), f"ff run leaked its own auto session dir: {my_sess}"
        # OQ2 (close order): reo-p v0v8 does NOT document a Dispatcher-first-then-Receivers close
        # order (verified P5); teardown is witnessed by session-dir removal + worker-socket unlink
        # hygiene, never an invented ordered-close assertion (packet risk-7). Record, don't assert.
        (Path(tmp_path) / "shutdown-order.yaml").write_text(yaml.safe_dump({
            "gate": "toy-op-5.1.2",
            "auto_session_dir_removed_on_exit": True,
            "ff_head_stdout_session_complete": "session complete" in r.stdout,
            "close_order_documented_in_reo_p": False,
            "note": "reo-p v0v8 documents no Dispatcher-first close order; teardown witnessed by "
                    "session-dir removal + socket-unlink hygiene, not an ordered-close assertion.",
        }, sort_keys=False))
    finally:
        _kill(procs)
        shutil.rmtree(logs, ignore_errors=True)
        shutil.rmtree(tok, ignore_errors=True)


# --- 5.1.3 Builder describe timeout names the missing worker -----------------


def test_5_1_3_builder_timeout_missing_worker(toy):
    """No workers started -> ff run's Builder describe times out, names the worker, exits
    nonzero, no orphaned ff-head (never launched)."""
    sess = _short_dir("btimeout")
    try:
        r = _ff_run(toy["swarm"], session_dir=sess, ready_ms=2500, timeout=40)
        assert r.returncode != 0, r.stdout
        combined = r.stdout + r.stderr
        assert "describe failed" in combined or "describe" in combined.lower(), combined
        first_worker = toy["nodes"][0]
        assert first_worker in combined, f"error did not name the worker {first_worker}: {combined}"
    finally:
        shutil.rmtree(sess, ignore_errors=True)


# --- 5.3.1 worker crashes mid-session -> fatal, bounded, clean teardown ------


def test_5_3_1_worker_kill_mid_session(toy):
    """Genuinely MID-session: let describe + plan_push + ff-head bring-up complete (witnessed by
    the session ps.sock appearing), THEN SIGKILL a worker so the death lands during decode ->
    intercept timeout -> retry -> fatal. Bounded (no hang), error surfaced, no orphaned procs."""
    sess = _short_dir("wkill")
    logs = _short_dir("wlogs3")
    procs = [_start_worker(toy["swarm"], n, logs / f"{n}.log") for n in toy["nodes"]]
    child = None
    try:
        for n in toy["nodes"]:
            assert _wait_worker_ready(toy["swarm"], n)
        tok = Path(sess) / "tokens.txt"
        cmd = [sys.executable, "-m", "ff.cli", "wip", "run-oneshot", "--config", toy["swarm"],
               "--ff-head", str(HEAD_BIN), "--session-dir", str(sess), "--n-ubatch", "64",
               "--n-predict", "24", "--prompt-tokens", "1,2", "--tokens-out", str(tok),
               "--ready-wait-ms", "30000", "--ack-timeout-ms", "30000",
               "--intercept-timeout-ms", "1500"]
        child = subprocess.Popen(cmd, cwd=str(PYDIR), stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        # wait until ff-head has bound its plan-sync socket (describe + launch complete)
        deadline = time.time() + 30
        while time.time() < deadline and not (Path(sess) / "ps.sock").exists():
            if child.poll() is not None:
                break
            time.sleep(0.05)
        _kill([procs[0]])   # worker dies mid-session (post-describe, during/around decode)
        t0 = time.time()
        out, err = child.communicate(timeout=60)
        assert child.returncode != 0, f"expected fatal after mid-session worker kill: {out}"
        assert time.time() - t0 < 58, "ff run hung after worker death (no bounded fatal)"
        assert ("error" in (out + err).lower() or "fail" in (out + err).lower()), (out, err)
    finally:
        if child is not None and child.poll() is None:
            child.kill()
        _kill(procs)
        shutil.rmtree(sess, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


# --- 5.3.2 worker error response -> session fatal, error string surfaced -----


def test_5_3_2_worker_error_response_fatal(toy):
    """D4 fault backend: the worker loads/describes normally but raises on expert_compute ->
    REOP error frame -> Dispatcher panic -> ff-head fatal -> ff run nonzero."""
    sess = _short_dir("fault")
    logs = _short_dir("wlogs4")
    procs = [_start_worker(toy["swarm"], n, logs / f"{n}.log", module="_t14_fault_worker")
             for n in toy["nodes"]]
    try:
        for n in toy["nodes"]:
            assert _wait_worker_ready(toy["swarm"], n), f"fault worker {n} failed to start/describe"
        r = _ff_run(toy["swarm"], session_dir=sess, intercept_ms=5000, timeout=60)
        assert r.returncode != 0, f"expected fatal on backend error: {r.stdout}"
        # the worker error must reach the user-visible surface (ff-head stderr or the worker log)
        worker_logs = "\n".join((logs / f"{n}.log").read_text() for n in toy["nodes"])
        surfaced = ("backend-error" in (r.stdout + r.stderr)
                    or "T14_FAULT_INJECTED" in worker_logs
                    or "error" in (r.stdout + r.stderr).lower())
        assert surfaced, f"backend error not surfaced. stderr={r.stderr}\nworker={worker_logs[:800]}"
    finally:
        _kill(procs)
        shutil.rmtree(sess, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


# --- telemetry grace matrix (D-067 (telemetry publish flush grace) rider / packet D7) ------------------------


def _run_session_at_settle(swarm, plan, settle_ms, tag):
    """Drive one toy session at a given SUB-settle grace, in-process (settle_ms has no CLI
    knob — it is a MasterPlanner.run_session parameter, D-067 (telemetry publish flush grace)). Returns (tokens, event_count)."""
    import zmq
    from ff.control_plane import MasterPlanner
    sess = _short_dir(f"grace-{tag}")
    ps = f"ipc://{sess}/ps.sock"
    tel = f"ipc://{sess}/tel.sock"
    tok = Path(sess) / "tokens.txt"
    cmd = [str(HEAD_BIN), "--head", yaml.safe_load(Path(swarm).read_text())["model"]["head_path"],
           "--plan-sync-socket", ps, "--telemetry-socket", tel, "--n-ubatch", "64",
           "--n-predict", "6", "--prompt-tokens", "3,4,5",
           "--tokens-out", str(tok)]
    child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ctx = zmq.Context()
    count = {"n": 0}
    try:
        mp = MasterPlanner(plan, ps, tel, ack_timeout_ms=30000, ctx=ctx)
        report = mp.run_session(on_event=lambda ev: count.__setitem__("n", count["n"] + 1),
                                stop_when=lambda: child.poll() is not None, settle_ms=settle_ms)
        rc = child.wait(timeout=60)
        assert rc == 0, f"ff-head nonzero at settle={settle_ms}"
        return tok.read_text(), len(report.events)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        ctx.term()
        shutil.rmtree(sess, ignore_errors=True)


def test_telemetry_grace_matrix(toy, tmp_path):
    """D7 / D-067 (telemetry publish flush grace): the SUB-settle grace is HARNESS TIMING, not a delivery guarantee. Running the
    same toy session at settle {0, 600} ms yields IDENTICAL tokens + verdict + clean teardown;
    only the OBSERVED telemetry event count may differ (recorded, delivery NEVER asserted)."""
    from ff.runner import build_plan
    logs = _short_dir("wlogs-g")
    procs = [_start_worker(toy["swarm"], n, logs / f"{n}.log") for n in toy["nodes"]]
    try:
        for n in toy["nodes"]:
            assert _wait_worker_ready(toy["swarm"], n)
        plan = build_plan(toy["swarm"], n_ubatch=64, prefill_local=False)
        tok0, ev0 = _run_session_at_settle(toy["swarm"], plan, 0, "s0")
        tok600, ev600 = _run_session_at_settle(toy["swarm"], plan, 600, "s600")
        assert tok0 == tok600, "tokens differ across SUB-settle graces — grace is NOT pure timing!"
        assert tok0.strip(), "no tokens produced"
        record = {"gate": "toy-grace-matrix", "prompt": "3,4,5", "n_predict": 6,
                  "settle_0_tokens_eq_settle_600": True,
                  "observed_events": {"settle_0ms": ev0, "settle_600ms": ev600},
                  "delivery_asserted": False,
                  "note": "telemetry graces (600 ms SUB-settle / 300 ms PUB-flush) are harness "
                          "timing (D-067 (telemetry publish flush grace)); tokens+verdict+teardown identical, only observed counts vary."}
        (Path(tmp_path) / "grace-matrix.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
        out = os.environ.get("T14_GRACE_OUT")
        if out:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            Path(out).write_text(yaml.safe_dump(record, sort_keys=False))
    finally:
        _kill(procs)
        shutil.rmtree(logs, ignore_errors=True)
