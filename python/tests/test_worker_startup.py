"""Group 4.4 startup / CLI (test-plan §3.9 tests 60-66).

Startup/CLI tests run ff-worker as a SUBPROCESS (console module), asserting exit
codes and stderr. The happy path renders a swarm.yaml + synthetic shards, waits
for a describe round-trip, then SIGTERMs and checks clean shutdown.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import yaml

import zmq

from synthetic_shards import write_expert_shard
from ff_worker.startup import worker_config_from_swarm
from ff_worker.wire import unpack_header
from _worker_helpers import describe_frames

HIDDEN, INTER, N_EXPERTS = 64, 96, 4
IDENTITY = "startup-model@f16"


def _short_dir():
    d = os.path.join(tempfile.gettempdir(), f"ffs-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(d, exist_ok=True)
    return d


def _metadata():
    return {
        "hidden_size": HIDDEN, "ffn_intermediate_size": INTER, "activation_fn": "silu",
        "activation_dtype": "fp16", "weight_dtype_or_quant": "f16", "n_layers": 3,
        "n_routed_experts_per_layer": N_EXPERTS, "n_shared_experts_per_layer": 0,
        "router_top_k": 2, "moe_layers": [0, 1, 2],
    }


def _swarm_dict(sockdir, shard_root, *, worker="mac-worker", head="head-node",
                num_threads=4, lane="lane0"):
    def ep(name):
        return f"ipc://{os.path.join(sockdir, name + '.sock')}"
    worker_node = {
        "name": worker, "role": "worker",
        "transport": {"management": ep("management"), "reop": ep("reop"),
                      "preload": ep("preload")},
        "lanes": [{"name": lane, "backend": "pytorch_cpu", "num_threads": num_threads}],
    }
    return {
        "swarm_version": 1, "schema_version": 0,
        "model": {"identity": IDENTITY, "full_model_path": "/x/full.gguf",
                  "head_path": "/x/head.gguf_ff", "shard_root": shard_root,
                  "metadata": _metadata()},
        "boxes": [{"name": "the-box", "nodes": [
            {"name": head, "role": "head"}, worker_node]}],
        "placement": {"rules": [
            {"layer": 0, "mode": "decline"},
            {"layer_range": [1, 2], "mode": "intercept",
             "experts": [{"expert_range": [0, N_EXPERTS - 1], "lane": lane}]},
        ]},
        "operational": {"prefill_local": False},
    }


def _write_swarm(tmp_path, data):
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(p)


def _write_all_shards(shard_root):
    os.makedirs(shard_root, exist_ok=True)
    for layer in (1, 2):
        for e in range(N_EXPERTS):
            write_expert_shard(shard_root, layer=layer, expert=e, hidden=HIDDEN,
                               inter=INTER, quant="f16", identity=IDENTITY,
                               seed=layer * 10 + e)


def _run_cli(args, timeout=30):
    return subprocess.run([sys.executable, "-m", "ff_worker.cli", *args],
                          capture_output=True, text=True, timeout=timeout)


# --- 60-62: E_LANE_UNKNOWN branches + invalid swarm --------------------------


def test_as_unknown_node_exits_1(tmp_path):
    sockdir = _short_dir()
    path = _write_swarm(tmp_path, _swarm_dict(sockdir, str(tmp_path / "shards")))
    r = _run_cli(["--from-swarm", path, "--as", "ghost-node"])
    assert r.returncode == 1
    assert "ghost-node" in r.stderr
    assert "mac-worker" in r.stderr  # lists valid worker node names


def test_as_head_node_exits_1(tmp_path):
    sockdir = _short_dir()
    path = _write_swarm(tmp_path, _swarm_dict(sockdir, str(tmp_path / "shards")))
    r = _run_cli(["--from-swarm", path, "--as", "head-node"])
    assert r.returncode == 1
    low = r.stderr.lower()
    assert "head node" in low or "no receiver" in low
    assert "head-node" in r.stderr


def test_invalid_swarm_exits_1_with_issue_codes(tmp_path):
    bad = _swarm_dict(_short_dir(), str(tmp_path / "shards"))
    del bad["model"]["metadata"]["hidden_size"]  # structurally invalid
    path = _write_swarm(tmp_path, bad)
    r = _run_cli(["--from-swarm", path, "--as", "mac-worker"])
    assert r.returncode == 1
    assert "E_" in r.stderr  # carries issue code(s)


# --- 63: happy path ----------------------------------------------------------


def test_happy_path_serves_describe_and_shuts_down(tmp_path):
    sockdir = _short_dir()
    shard_root = str(tmp_path / "shards")
    _write_all_shards(shard_root)
    path = _write_swarm(tmp_path, _swarm_dict(sockdir, shard_root))
    mgmt = f"ipc://{os.path.join(sockdir, 'management.sock')}"

    proc = subprocess.Popen([sys.executable, "-m", "ff_worker.cli",
                             "--from-swarm", path, "--as", "mac-worker"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ctx = zmq.Context()
        deadline = time.time() + 20
        body = None
        while time.time() < deadline:
            if proc.poll() is not None:
                _, err = proc.communicate()
                raise AssertionError(f"worker exited early ({proc.returncode}): {err}")
            s = ctx.socket(zmq.REQ)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 500)
            s.connect(mgmt)
            try:
                s.send_multipart(describe_frames())
                resp = s.recv_multipart()
                assert unpack_header(resp[0]).verb == 1
                body = yaml.safe_load(resp[1].decode())
                break
            except zmq.Again:
                time.sleep(0.3)
            finally:
                s.close(linger=0)
        assert body is not None, "no describe response before deadline"
        assert body["worker_box_name"] == "the-box"
        assert body["lane_runners"][0]["loaded_experts"] == [
            {"layer": 1, "expert_ids": [0, 1, 2, 3]},
            {"layer": 2, "expert_ids": [0, 1, 2, 3]}]
        ctx.destroy(linger=0)

        # Clean shutdown on SIGTERM: exit 0 and ipc socket paths removed.
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        assert proc.returncode == 0
        for name in ("management", "reop", "preload"):
            assert not os.path.exists(os.path.join(sockdir, name + ".sock")), \
                f"{name}.sock not unlinked on shutdown"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


# --- 64: num_threads resolution (unit-level) ---------------------------------


def test_num_threads_default_resolution(tmp_path, monkeypatch):
    # todo-2-11: isolate the pure swarm §5 default resolution by disabling the co-residency
    # self-pin (FF_CO_RESIDENCY_POLICY=off). Under `auto`, a co-resident worker with an UNSET
    # num_threads is instead clamped to the pinned core set (asserted separately below, D-d).
    monkeypatch.setenv("FF_CO_RESIDENCY_POLICY", "off")
    sockdir = _short_dir()
    # null → os.cpu_count()
    d_null = _swarm_dict(sockdir, str(tmp_path / "s1"), num_threads=None)
    (tmp_path / "a").mkdir()
    p_null = str((tmp_path / "a" / "swarm.yaml"))
    (tmp_path / "a" / "swarm.yaml").write_text(yaml.safe_dump(d_null))
    cfg = worker_config_from_swarm(p_null, "mac-worker")
    assert cfg.lanes[0].backend.config.resource_hints["num_threads"] == os.cpu_count()

    # explicit value passes through (holds under ANY policy — explicit wins, D-d)
    d_expl = _swarm_dict(sockdir, str(tmp_path / "s2"), num_threads=3)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "swarm.yaml").write_text(yaml.safe_dump(d_expl))
    cfg2 = worker_config_from_swarm(str(tmp_path / "b" / "swarm.yaml"), "mac-worker")
    assert cfg2.lanes[0].backend.config.resource_hints["num_threads"] == 3


def test_num_threads_coresident_pin_caps_at_core_budget(tmp_path, monkeypatch):
    """todo-2-11 D-179 (refined by the §B measurement): a co-resident pin CAPS the effective
    thread count at its pinned physical-core budget — running more threads than pinned cores
    never helps and measurably regresses. Unset ⇒ core budget; explicit ABOVE the budget ⇒
    capped to the budget (the incoherent excess is cut, never oversubscribing the pin)."""
    monkeypatch.setenv("FF_CO_RESIDENCY_POLICY", "floor")
    from ff_swarm import coresidency
    monkeypatch.setattr(coresidency.os, "sched_setaffinity", lambda *a, **k: None)
    sockdir = _short_dir()
    n_phys = len(coresidency.enumerate_physical_cores())

    # unset ⇒ capped to the worker's pinned core budget (< os.cpu_count())
    d_null = _swarm_dict(sockdir, str(tmp_path / "s1"), num_threads=None)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "swarm.yaml").write_text(yaml.safe_dump(d_null))
    cfg = worker_config_from_swarm(str(tmp_path / "a" / "swarm.yaml"), "mac-worker")
    resolved = cfg.lanes[0].backend.config.resource_hints["num_threads"]
    assert 1 <= resolved <= n_phys

    # explicit num_threads FAR above the pinned budget ⇒ capped to the budget (never pins
    # 999 threads onto a handful of cores — the gate21 16-threads-on-5-cores footgun)
    d_big = _swarm_dict(sockdir, str(tmp_path / "s2"), num_threads=999)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "swarm.yaml").write_text(yaml.safe_dump(d_big))
    cfg2 = worker_config_from_swarm(str(tmp_path / "b" / "swarm.yaml"), "mac-worker")
    capped = cfg2.lanes[0].backend.config.resource_hints["num_threads"]
    assert capped <= n_phys and capped == resolved   # both cap at the same core budget


# --- 65-66: flags-only / help / argparse pairing -----------------------------


def test_flags_only_invocation_still_exits_2():
    r = _run_cli(["--expert-shard-root", "/tmp/x", "--experts", "0,1"])
    assert r.returncode == 2


def test_help_exits_zero():
    r = _run_cli(["--help"])
    assert r.returncode == 0


def test_missing_as_with_from_swarm_exits_2(tmp_path):
    path = _write_swarm(tmp_path, _swarm_dict(_short_dir(), str(tmp_path / "shards")))
    r = _run_cli(["--from-swarm", path])  # no --as
    assert r.returncode == 2


# --- todo-2-3 (D-198 (kcache CLI config surface)): --kcache-* flags -> FF_KCACHE_* env ------
import pytest  # noqa: E402
from ff_worker.cli import _apply_kcache_env, build_parser  # noqa: E402


def _kc_args(argv):
    return build_parser().parse_args(argv)


def test_kcache_flags_populate_env(monkeypatch):
    """The CLI is a first-class surface feeding the SAME D-169 (cache MODE via env)/D-197 (pinned static-residency mode) env knobs the backend reads."""
    for k in ("FF_KCACHE_LAYER_BYTES", "FF_KCACHE_ROSTER", "FF_KCACHE_PINNED"):
        monkeypatch.delenv(k, raising=False)
    _apply_kcache_env(_kc_args(
        ["--from-swarm", "s.yaml", "--as", "n1",
         "--kcache-layer-bytes", "1073741824", "--kcache-roster", "/r.json", "--kcache-pinned"]))
    assert os.environ["FF_KCACHE_LAYER_BYTES"] == "1073741824"
    assert os.environ["FF_KCACHE_ROSTER"] == "/r.json"
    assert os.environ["FF_KCACHE_PINNED"] == "1"


def test_kcache_flags_absent_do_not_clobber_env(monkeypatch):
    """Env-only operators keep working: unset flags never overwrite a pre-set FF_KCACHE_* (D-169 (cache MODE via env))."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "42")
    monkeypatch.setenv("FF_KCACHE_PINNED", "1")
    monkeypatch.delenv("FF_KCACHE_ROSTER", raising=False)
    _apply_kcache_env(_kc_args(["--from-swarm", "s.yaml", "--as", "n1"]))
    assert os.environ["FF_KCACHE_LAYER_BYTES"] == "42"
    assert os.environ["FF_KCACHE_PINNED"] == "1"
    assert "FF_KCACHE_ROSTER" not in os.environ


def test_kcache_flag_conflicting_with_env_fails(monkeypatch):
    """A flag and a DIFFERING pre-set env is a fail-fast conflict, never a silent override."""
    monkeypatch.setenv("FF_KCACHE_ROSTER", "/already.json")
    with pytest.raises(SystemExit):
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1", "--kcache-roster", "/other.json"]))


def test_kcache_tier_flags_populate_env(monkeypatch):
    """todo-2-28 (D-237 (tier model)): --kcache-ram-budget-bytes/--kcache-o-direct feed FF_KCACHE_RAM_BUDGET_BYTES/
    FF_KCACHE_O_DIRECT (the D-198 (kcache CLI config surface) CLI->env pattern; backend is the single validation point)."""
    keys = ("FF_KCACHE_RAM_BUDGET_BYTES", "FF_KCACHE_O_DIRECT")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    try:
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1",
             "--kcache-ram-budget-bytes", "536870912", "--kcache-o-direct"]))
        assert os.environ["FF_KCACHE_RAM_BUDGET_BYTES"] == "536870912"
        assert os.environ["FF_KCACHE_O_DIRECT"] == "1"
    finally:
        for k in keys:
            os.environ.pop(k, None)


def test_kcache_tier_flags_absent_do_not_clobber_env(monkeypatch):
    """Env-only operators keep working: unset --kcache-ram-budget-bytes/--kcache-o-direct never
    overwrite a pre-set FF_KCACHE_RAM_BUDGET_BYTES/FF_KCACHE_O_DIRECT."""
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", "123")
    monkeypatch.delenv("FF_KCACHE_O_DIRECT", raising=False)
    _apply_kcache_env(_kc_args(["--from-swarm", "s.yaml", "--as", "n1"]))
    assert os.environ["FF_KCACHE_RAM_BUDGET_BYTES"] == "123"
    assert "FF_KCACHE_O_DIRECT" not in os.environ


def test_kcache_ram_budget_flag_conflicting_with_env_fails(monkeypatch):
    """A --kcache-ram-budget-bytes flag differing from a pre-set env is a fail-fast conflict."""
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", "999")
    with pytest.raises(SystemExit):
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1", "--kcache-ram-budget-bytes", "111"]))


def test_kcache_heatmap_flags_populate_env(monkeypatch):
    """todo-2-29 (D-239 (heatmap persistence)): --kcache-heatmap/--kcache-profile-tokens feed FF_KCACHE_HEATMAP/
    FF_KCACHE_PROFILE_TOKENS (the D-198 (kcache CLI config surface)/SI-036 CLI->env pattern; the C++ policy reads them via getenv)."""
    keys = ("FF_KCACHE_HEATMAP", "FF_KCACHE_PROFILE_TOKENS")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    try:
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1",
             "--kcache-heatmap", "/hm.json", "--kcache-profile-tokens", "256"]))
        assert os.environ["FF_KCACHE_HEATMAP"] == "/hm.json"
        assert os.environ["FF_KCACHE_PROFILE_TOKENS"] == "256"
    finally:
        for k in keys:
            os.environ.pop(k, None)


def test_kcache_heatmap_flags_absent_do_not_clobber_env(monkeypatch):
    """Env-only operators keep working: unset heatmap flags never overwrite a pre-set env."""
    monkeypatch.setenv("FF_KCACHE_HEATMAP", "/pre.json")
    monkeypatch.delenv("FF_KCACHE_PROFILE_TOKENS", raising=False)
    _apply_kcache_env(_kc_args(["--from-swarm", "s.yaml", "--as", "n1"]))
    assert os.environ["FF_KCACHE_HEATMAP"] == "/pre.json"
    assert "FF_KCACHE_PROFILE_TOKENS" not in os.environ


def test_kcache_heatmap_flag_conflicting_with_env_fails(monkeypatch):
    """A --kcache-heatmap differing from a pre-set env is a fail-fast conflict."""
    monkeypatch.setenv("FF_KCACHE_HEATMAP", "/already.json")
    with pytest.raises(SystemExit):
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1", "--kcache-heatmap", "/other.json"]))


def test_kcache_prefetch_flags_populate_env(monkeypatch):
    """todo-2-30 (D-248 (config surface)): the predictive-prefetch flags feed FF_KCACHE_PREFETCH/TARGET_ROSTER/
    PREFETCH_K/PREFETCH_QUEUE/REPIN_STEPS/BATCH_AWARE_ADMIT (the D-198 (kcache CLI config surface)/SI-036 CLI->env pattern; the
    C++ executor reads them via getenv at init)."""
    keys = ("FF_KCACHE_PREFETCH", "FF_KCACHE_TARGET_ROSTER", "FF_KCACHE_PREFETCH_K",
            "FF_KCACHE_PREFETCH_QUEUE", "FF_KCACHE_REPIN_STEPS", "FF_KCACHE_BATCH_AWARE_ADMIT")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    try:
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1",
             "--kcache-prefetch", "chain", "--kcache-target-roster", "/tr.json",
             "--kcache-prefetch-k", "3", "--kcache-prefetch-queue", "16",
             "--kcache-repin-steps", "32", "--kcache-batch-aware-admit"]))
        assert os.environ["FF_KCACHE_PREFETCH"] == "chain"
        assert os.environ["FF_KCACHE_TARGET_ROSTER"] == "/tr.json"
        assert os.environ["FF_KCACHE_PREFETCH_K"] == "3"
        assert os.environ["FF_KCACHE_PREFETCH_QUEUE"] == "16"
        assert os.environ["FF_KCACHE_REPIN_STEPS"] == "32"
        assert os.environ["FF_KCACHE_BATCH_AWARE_ADMIT"] == "1"
    finally:
        for k in keys:
            os.environ.pop(k, None)


def test_kcache_prefetch_flags_absent_do_not_clobber_env(monkeypatch):
    """The inertness law at the CLI edge: unset prefetch flags never overwrite a pre-set env (and the
    DEFAULT is nothing pushed at all — so a bare invocation leaves FF_KCACHE_PREFETCH unset => OFF)."""
    monkeypatch.setenv("FF_KCACHE_PREFETCH", "couple")
    for k in ("FF_KCACHE_TARGET_ROSTER", "FF_KCACHE_PREFETCH_K", "FF_KCACHE_REPIN_STEPS"):
        monkeypatch.delenv(k, raising=False)
    _apply_kcache_env(_kc_args(["--from-swarm", "s.yaml", "--as", "n1"]))
    assert os.environ["FF_KCACHE_PREFETCH"] == "couple"
    assert "FF_KCACHE_TARGET_ROSTER" not in os.environ
    assert "FF_KCACHE_PREFETCH_K" not in os.environ
    assert "FF_KCACHE_REPIN_STEPS" not in os.environ


def test_kcache_prefetch_flag_conflicting_with_env_fails(monkeypatch):
    """A --kcache-prefetch differing from a pre-set FF_KCACHE_PREFETCH is a fail-fast conflict."""
    monkeypatch.setenv("FF_KCACHE_PREFETCH", "heatmap")
    with pytest.raises(SystemExit):
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1", "--kcache-prefetch", "couple"]))


def test_kcache_heatmap_owned_fingerprint_golden():
    """todo-2-29 (D-239 (heatmap persistence)) F3: the Python _owned_fingerprint must byte-match the C++ owned_fp_of on the
    SAME set (test-ff-roster-policy pins the same golden) — the dual-parser agreement, so a
    Python-derived placement and a C++-loaded warm-start key on the identical fingerprint."""
    from ff_backends.ggml_cpu import GgmlCpuBackend
    fp = GgmlCpuBackend._owned_fingerprint([(0, 0), (0, 1), (1, 0)])
    assert fp == "b88437289da53ba3", f"fingerprint drift vs the C++ golden: {fp}"
    # order-independent (sorted internally).
    assert GgmlCpuBackend._owned_fingerprint([(1, 0), (0, 1), (0, 0)]) == fp


def test_kcache_heatmap_derive_prewarm(tmp_path):
    """todo-2-29 (D-239 (heatmap persistence)) precedence #2: a valid disk heatmap derives a hottest-first prewarm; a
    stale/foreign-key file is a SOFT miss (None -> burst); a malformed file fail-fasts (F3)."""
    import json
    import types
    from ff_backends import BackendLoadError
    from ff_backends.ggml_cpu import GgmlCpuBackend

    owned = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    # a stub backend with just the attrs _derive_prewarm_from_heatmap reads.
    stub = types.SimpleNamespace(
        KIND="ggml_cuda",
        _owned_fingerprint=GgmlCpuBackend._owned_fingerprint,
        config=types.SimpleNamespace(
            expert_shard_root="/models/modelX",
            model_metadata=types.SimpleNamespace(quant_scheme="q4_k")))
    derive = GgmlCpuBackend._derive_prewarm_from_heatmap.__get__(stub, GgmlCpuBackend)

    nexp = max(e for _, e in owned) + 1
    fp = GgmlCpuBackend._owned_fingerprint(owned)
    good = {
        "version": 1,
        "key": {"model_id": "modelX", "quant_tag": "q4_k", "n_experts_total": nexp,
                "owned_fingerprint": fp},
        "system_info": {"device": "cuda:0"},
        "counts": {"0": {"2": 50, "0": 9, "1": 30}, "1": {"1": 7, "0": 3}},
    }
    p = tmp_path / "hm.json"
    p.write_text(json.dumps(good))
    pl, pe = derive(str(p), owned)
    # layer 0 hottest-first: 2 (50) > 1 (30) > 0 (9); layer 1: 1 (7) > 0 (3).
    got = list(zip(pl, pe))
    assert got == [(0, 2), (0, 1), (0, 0), (1, 1), (1, 0)], got

    # stale key (wrong model) -> soft miss (None), never fatal.
    stale = dict(good, key=dict(good["key"], model_id="other"))
    (tmp_path / "stale.json").write_text(json.dumps(stale))
    assert derive(str(tmp_path / "stale.json"), owned) is None

    # G4 (review-1): a DIRECTORY path is RESOLVED to the §4.2 default-named file inside it (byte-
    # identical to the C++ set_path default), so a default-named disk heatmap WINS the precedence.
    # An EMPTY directory (no default-named file) -> None (cold start, the burst governs).
    empty_dir = tmp_path / "hmdir_empty"
    empty_dir.mkdir()
    assert derive(str(empty_dir), owned) is None, "empty directory -> None (no default-named heatmap)"
    # a directory CONTAINING the default-named file -> derives from it (the file wins).
    default_dir = tmp_path / "hmdir_full"
    default_dir.mkdir()
    default_name = ".ff_heatmap.%s.%s.json" % ("q4_k", fp[:12])
    (default_dir / default_name).write_text(json.dumps(good))
    pl2, pe2 = derive(str(default_dir), owned)
    assert list(zip(pl2, pe2)) == [(0, 2), (0, 1), (0, 0), (1, 1), (1, 0)], "directory-resolved default heatmap derives placement (G4)"

    # malformed JSON the operator pointed at -> fail-fast.
    (tmp_path / "bad.json").write_text("{ not json")
    with pytest.raises(BackendLoadError):
        derive(str(tmp_path / "bad.json"), owned)
    # wrong version -> fail-fast.
    (tmp_path / "v2.json").write_text(json.dumps(dict(good, version=2)))
    with pytest.raises(BackendLoadError):
        derive(str(tmp_path / "v2.json"), owned)


def test_kggml_residency_flags_populate_env(monkeypatch):
    """todo-2-3a (D-201 (kggml host-residency ABI)): --kggml-residency/--kggml-drop-after-load feed the FF_KGGML_* env axis
    (own namespace, disjoint from FF_KCACHE_*). The backend stays the single validation point."""
    keys = ("FF_KGGML_RESIDENCY", "FF_KGGML_DROP_AFTER_LOAD")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    try:
        _apply_kcache_env(_kc_args(
            ["--from-swarm", "s.yaml", "--as", "n1",
             "--kggml-residency", "mlock-required", "--kggml-drop-after-load"]))
        assert os.environ["FF_KGGML_RESIDENCY"] == "mlock-required"
        assert os.environ["FF_KGGML_DROP_AFTER_LOAD"] == "1"
    finally:
        # gap-fix-1 fold-in: _apply_kcache_env writes os.environ DIRECTLY; monkeypatch.delenv on an
        # ALREADY-ABSENT key records no undo, so those raw writes would survive teardown and
        # contaminate sibling tests. Clean up explicitly (finally: also survives an assert failure).
        for k in keys:
            os.environ.pop(k, None)


def test_kggml_residency_flags_absent_do_not_clobber_env(monkeypatch):
    """Env-only operators keep working: unset --kggml-* flags never overwrite a pre-set FF_KGGML_*."""
    monkeypatch.setenv("FF_KGGML_RESIDENCY", "prefault")
    monkeypatch.delenv("FF_KGGML_DROP_AFTER_LOAD", raising=False)
    _apply_kcache_env(_kc_args(["--from-swarm", "s.yaml", "--as", "n1"]))
    assert os.environ["FF_KGGML_RESIDENCY"] == "prefault"
    assert "FF_KGGML_DROP_AFTER_LOAD" not in os.environ
