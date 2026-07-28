"""todo-2-11 — co-residency pinning unit layer (test-plan B.1). Pure logic: no model, no
21 GB artifact, no live worker. Rides ci.sh stage-6 automatically.

Covers: detection (classify/detect, D-b strict rule), partition determinism + disjointness
invariants (the property that lets head + worker agree with no IPC), never-constrain-remote
(zero mutation for tcp/mixed/other-Box), physical-core enumeration (SMT dedup + fallback),
and the assigned⊆allowed fail-open guard.
"""

from __future__ import annotations

import os

import pytest

import ff_swarm
from ff_swarm import coresidency as cr
from ff_swarm.coresidency import (
    LOCAL_IPC,
    REMOTE_OR_AMBIGUOUS,
    CoResidencyView,
)

# --------------------------------------------------------------------------------------
# swarm dict factory (valid under ff_swarm.validate; every layer is a MoE layer)
# --------------------------------------------------------------------------------------

_IPC = {
    "management": "ipc:///tmp/ff/w/management.sock",
    "reop": "ipc:///tmp/ff/w/reop.sock",
    "preload": "ipc:///tmp/ff/w/preload.sock",
}
_TCP = {
    "management": "tcp://10.0.0.7:5001",
    "reop": "tcp://10.0.0.7:5002",
    "preload": "tcp://10.0.0.7:5003",
}
_TCP_LOOPBACK = {
    "management": "tcp://127.0.0.1:5001",
    "reop": "tcp://127.0.0.1:5002",
    "preload": "tcp://127.0.0.1:5003",
}


def _metadata(n_layers, n_experts=4):
    return {
        "hidden_size": 64, "ffn_intermediate_size": 96, "activation_fn": "silu",
        "activation_dtype": "fp32", "weight_dtype_or_quant": "q4_k_m",
        "n_layers": n_layers, "n_routed_experts_per_layer": n_experts,
        "n_shared_experts_per_layer": 0, "router_top_k": 2,
        "moe_layers": list(range(n_layers)),
    }


def _rules(n_layers, intercept_layers, lane, n_experts=4):
    rules = []
    for L in range(n_layers):
        if L in intercept_layers:
            rules.append({"layer": L, "mode": "intercept",
                          "experts": [{"expert_range": [0, n_experts - 1], "lane": lane}]})
        else:
            rules.append({"layer": L, "mode": "decline"})
    return rules


def make_swarm(*, n_layers=3, intercept_layers=(1,), workers=None):
    """workers: list of (node_name, box_name, transport_dict, lane_name). The head is always
    in box 'boxA'. Returns a validated LoadResult."""
    if workers is None:
        workers = [("w0", "boxA", _IPC, "lane0")]
    n_experts = 4
    # group workers by box
    boxes: dict[str, list] = {}
    for name, box, transport, lane in workers:
        boxes.setdefault(box, []).append((name, transport, lane))
    box_dicts = []
    # head lives in boxA (create boxA first, with the head node prepended)
    all_box_names = ["boxA"] + [b for b in boxes if b != "boxA"]
    for box in all_box_names:
        nodes = []
        if box == "boxA":
            nodes.append({"name": "head", "role": "head"})
        for name, transport, lane in boxes.get(box, []):
            nodes.append({
                "name": name, "role": "worker", "transport": dict(transport),
                "lanes": [{"name": lane, "backend": "pytorch_cpu"}],
            })
        box_dicts.append({"name": box, "nodes": nodes})
    # every intercept layer must fully cover experts; use the FIRST worker's lane for all
    lane0 = workers[0][3]
    data = {
        "swarm_version": 1, "schema_version": 0,
        "model": {
            "identity": "toy@q4_k_m",
            "full_model_path": "/x/src.gguf", "head_path": "/x/head.gguf_ff",
            "shard_root": "/x/shards", "metadata": _metadata(n_layers, n_experts),
        },
        "boxes": box_dicts,
        "placement": {"rules": _rules(n_layers, intercept_layers, lane0, n_experts)},
        "operational": {"prefill_local": False},
    }
    return ff_swarm.validate(data)


# --------------------------------------------------------------------------------------
# B.1.1 — detection
# --------------------------------------------------------------------------------------


def test_classify_all_ipc_is_local():
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    node = next(n for b in loaded.swarm.boxes for n in b.nodes if n.role == "worker")
    assert cr.classify_worker(node) == LOCAL_IPC


@pytest.mark.parametrize("transport", [_TCP, _TCP_LOOPBACK])
def test_classify_any_tcp_is_remote_no_loopback_exception(transport):
    loaded = make_swarm(workers=[("w0", "boxA", transport, "lane0")])
    node = next(n for b in loaded.swarm.boxes for n in b.nodes if n.role == "worker")
    # D-b: tcp://127.0.0.1 is NOT a special case — any tcp ⇒ remote/ambiguous.
    assert cr.classify_worker(node) == REMOTE_OR_AMBIGUOUS


def test_classify_mixed_scheme_is_remote():
    mixed = {"management": _IPC["management"], "reop": _TCP["reop"],
             "preload": _IPC["preload"]}
    loaded = make_swarm(workers=[("w0", "boxA", mixed, "lane0")])
    node = next(n for b in loaded.swarm.boxes for n in b.nodes if n.role == "worker")
    assert cr.classify_worker(node) == REMOTE_OR_AMBIGUOUS


def test_detect_same_box_all_ipc_is_coresident():
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    view = cr.detect_coresidency(loaded)
    assert view.head_node == "head" and view.head_box == "boxA"
    assert view.coresident_workers == ("w0",)


def test_detect_same_box_tcp_is_not_coresident():
    loaded = make_swarm(workers=[("w0", "boxA", _TCP, "lane0")])
    view = cr.detect_coresidency(loaded)
    assert view.coresident_workers == ()   # tcp ⇒ never co-resident (safe no-op)


def test_detect_different_box_all_ipc_is_not_coresident():
    loaded = make_swarm(workers=[("w0", "boxB", _IPC, "lane0")])
    view = cr.detect_coresidency(loaded)
    # topology anchor wins: an ipc worker the author placed in another Box is treated remote.
    assert view.coresident_workers == ()


def test_detect_multi_worker_only_coresident_selected():
    loaded = make_swarm(intercept_layers=(1, 2), workers=[
        ("w_local", "boxA", _IPC, "lane0"),
        ("w_remote", "boxB", _TCP, "lane1"),
    ])
    view = cr.detect_coresidency(loaded)
    assert view.coresident_workers == ("w_local",)


# --------------------------------------------------------------------------------------
# B.1.2 — partition determinism + disjointness invariants
# --------------------------------------------------------------------------------------


def _view(head="head", workers=("w0",)):
    return CoResidencyView(head_node=head, head_box="boxA",
                           coresident_workers=tuple(workers), classifications={}, reason="")


@pytest.mark.parametrize("C", [2, 4, 8, 16, 20])
@pytest.mark.parametrize("tier", [1, 2])
def test_partition_disjoint_and_no_oversubscribe(C, tier):
    cores = list(range(C))
    part = cr.partition(_view(), cores, tier=tier, intercept_ratio=0.05)
    head = set(part.assignments["head"].cores)
    worker = set(part.assignments["w0"].cores)
    assert head.isdisjoint(worker)                 # disjoint
    assert len(head) + len(worker) <= C            # never oversubscribe
    assert head and worker                         # both non-empty


def test_partition_is_a_pure_function():
    cores = list(range(20))
    a = cr.partition(_view(), cores, tier=1, intercept_ratio=0.05)
    b = cr.partition(_view(), cores, tier=1, intercept_ratio=0.05)
    assert a.assignments["head"].cores == b.assignments["head"].cores
    assert a.assignments["w0"].cores == b.assignments["w0"].cores
    # this is the property that lets the head + worker agree with no IPC (A.1)


@pytest.mark.parametrize("C,head_n,worker_n", [(4, 3, 1), (8, 6, 2), (16, 12, 4), (20, 15, 5)])
def test_tier1_floor_three_quarter_split(C, head_n, worker_n):
    import math
    cores = list(range(C))
    part = cr.partition(_view(), cores, tier=1, intercept_ratio=0.5)
    assert part.tier == 1 and not part.tier2_matched
    assert len(part.assignments["head"].cores) == head_n == math.ceil(C * 3 / 4)
    assert len(part.assignments["w0"].cores) == worker_n == C // 4
    # thread budgets equal the assigned core count (no oversubscription of the pin)
    assert part.assignments["head"].threads == head_n
    assert part.assignments["w0"].threads == worker_n


def test_tier1_floor_c2_stays_nonempty():
    # C=2: the pure 3/4 formula would leave the worker empty; the clamp keeps both sides
    # non-empty (head 1 / worker 1) — never-oversubscribe + disjoint still hold.
    part = cr.partition(_view(), [0, 1], tier=1, intercept_ratio=0.5)
    assert len(part.assignments["head"].cores) == 1
    assert len(part.assignments["w0"].cores) == 1


def test_tier2_validated_row_applies_split():
    part = cr.partition(_view(), list(range(20)), tier=2, intercept_ratio=0.05)
    assert part.tier == 2 and part.tier2_matched
    assert part.assignments["head"].threads == 16   # the validated w2h16 row
    assert part.assignments["w0"].threads == 2
    assert set(part.assignments["head"].cores).isdisjoint(part.assignments["w0"].cores)


def test_tier2_unvalidated_profile_falls_back_to_floor():
    # ratio outside the validated band ⇒ tier-1 floor (D-e honesty check).
    part = cr.partition(_view(), list(range(20)), tier=2, intercept_ratio=0.5)
    assert part.tier == 1 and not part.tier2_matched
    assert part.assignments["head"].threads == 15
    assert part.assignments["w0"].threads == 5


def test_tier2_wrong_core_count_falls_back():
    # the row is C=20-specific; a 16-core box ⇒ no match ⇒ floor.
    part = cr.partition(_view(), list(range(16)), tier=2, intercept_ratio=0.05)
    assert part.tier == 1 and not part.tier2_matched


def test_partition_assigned_cores_are_physical_no_smt_siblings(tmp_path):
    # mocked SMT box: 4 physical cores, 8 logical, siblings (0,4)(1,5)(2,6)(3,7).
    _write_mock_sysfs(tmp_path, n_logical=8, siblings=[(0, 4), (1, 5), (2, 6), (3, 7)])
    physical = cr.enumerate_physical_cores(str(tmp_path / "cpu"))
    assert physical == [0, 1, 2, 3]     # one logical id per physical core
    part = cr.partition(_view(), physical, tier=1, intercept_ratio=0.5)
    assigned = set(part.assignments["head"].cores) | set(part.assignments["w0"].cores)
    # no two assigned ids are SMT siblings (all are the enumerated physical set)
    assert assigned.issubset({0, 1, 2, 3})


def test_partition_distributes_across_multiple_local_workers():
    view = _view(workers=("w0", "w1"))
    part = cr.partition(view, list(range(20)), tier=1, intercept_ratio=0.5)
    w0 = set(part.assignments["w0"].cores)
    w1 = set(part.assignments["w1"].cores)
    head = set(part.assignments["head"].cores)
    assert w0 and w1 and w0.isdisjoint(w1) and head.isdisjoint(w0 | w1)


# --------------------------------------------------------------------------------------
# B.1.3 — never-constrain-remote (executable guarantee)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("transport,box", [(_TCP, "boxA"), (_TCP_LOOPBACK, "boxA"),
                                           (_IPC, "boxB")])
def test_never_constrain_remote_zero_mutation(transport, box, monkeypatch):
    """A tcp / loopback / other-Box worker must trigger ZERO affinity mutation
    (Codex's monkeypatch obligation): spy on sched_setaffinity, assert never called."""
    loaded = make_swarm(workers=[("w0", box, transport, "lane0")])
    calls = []
    monkeypatch.setattr(cr.os, "sched_setaffinity", lambda *a, **k: calls.append(a))
    dec = cr.pin_worker_process(loaded, "w0", "auto", physical_cores=list(range(20)))
    assert dec.should_pin is False
    assert calls == []                    # never constrained a remote worker
    # and the head reserves no cores for a non-co-resident worker
    hdec = cr.plan_pin(loaded, "head", "auto", physical_cores=list(range(20)))
    assert hdec.should_pin is False


def test_policy_off_is_no_pin(monkeypatch):
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    calls = []
    monkeypatch.setattr(cr.os, "sched_setaffinity", lambda *a, **k: calls.append(a))
    dec = cr.pin_worker_process(loaded, "w0", "off", physical_cores=list(range(20)))
    assert dec.should_pin is False and calls == []
    assert "policy=off" in dec.transcript


def test_coresident_worker_is_pinned(monkeypatch):
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    calls = []
    monkeypatch.setattr(cr.os, "sched_setaffinity", lambda *a, **k: calls.append(a))
    # guard passes (assigned ⊆ this process's real affinity: use ids we actually hold)
    allowed = sorted(os.sched_getaffinity(0))
    dec = cr.pin_worker_process(loaded, "w0", "floor", physical_cores=allowed)
    assert dec.should_pin is True
    assert len(calls) == 1                # pinned exactly once


# --------------------------------------------------------------------------------------
# B.1.4 — physical-core enumeration
# --------------------------------------------------------------------------------------


def _write_mock_sysfs(tmp_path, *, n_logical, siblings):
    """siblings: list of tuples grouping SMT siblings that share one physical core."""
    cpu_root = tmp_path / "cpu"
    # map each logical cpu -> (package, core)
    core_of = {}
    for core_id, group in enumerate(siblings):
        for cpu in group:
            core_of[cpu] = core_id
    for cpu in range(n_logical):
        core_id = core_of.get(cpu, cpu)
        topo = cpu_root / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True, exist_ok=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{core_id}\n")
    return cpu_root


def test_enumerate_dedups_smt_siblings(tmp_path):
    _write_mock_sysfs(tmp_path, n_logical=8, siblings=[(0, 4), (1, 5), (2, 6), (3, 7)])
    cores = cr.enumerate_physical_cores(str(tmp_path / "cpu"))
    assert cores == [0, 1, 2, 3]      # lowest logical id per physical core, sorted


def test_enumerate_unreadable_sysfs_falls_back_to_affinity(tmp_path):
    # no sysfs tree at all ⇒ fallback to sorted(sched_getaffinity(0)); SMT-dedup NOT claimed.
    cores = cr.enumerate_physical_cores(str(tmp_path / "does-not-exist"))
    assert cores == sorted(os.sched_getaffinity(0))


def test_machine_global_returns_none_when_sysfs_unavailable(tmp_path):
    # machine_global_physical_cores has NO affinity fallback — unavailable ⇒ None (so the pin
    # path fails open rather than partition from a caller-dependent source).
    assert cr.machine_global_physical_cores(str(tmp_path / "nope")) is None
    _write_mock_sysfs(tmp_path, n_logical=4, siblings=[(0,), (1,), (2,), (3,)])
    assert cr.machine_global_physical_cores(str(tmp_path / "cpu")) == [0, 1, 2, 3]


def test_topology_fallback_fails_open_no_pin(monkeypatch):
    """gap-fix-1 #3: when machine-global sysfs topology is unavailable, the PIN path must FAIL
    OPEN (no pin) — NEVER partition from caller-dependent os.sched_getaffinity, which could give
    the head and worker DIFFERENT core sets and silently break the disjointness guarantee."""
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    monkeypatch.setattr(cr, "machine_global_physical_cores", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(cr.os, "sched_setaffinity", lambda *a, **k: calls.append(a))
    # physical_cores=None forces the runtime machine-global path (not the test-injected list)
    dec = cr.plan_pin(loaded, "w0", "floor")
    assert dec.should_pin is False and "FAIL-OPEN" in dec.transcript
    wdec = cr.pin_worker_process(loaded, "w0", "floor")
    assert wdec.should_pin is False and calls == []   # never pinned from a caller-dependent source


# --------------------------------------------------------------------------------------
# B.1.5 — fail-open guard
# --------------------------------------------------------------------------------------


def test_guard_rejects_non_subset(monkeypatch):
    monkeypatch.setattr(cr.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    assert cr.assigned_subset_ok([0, 1]) is True
    assert cr.assigned_subset_ok([2, 9]) is False    # 9 not allowed ⇒ fail open
    assert cr.assigned_subset_ok([]) is False        # empty ⇒ fail open


def test_guard_failure_yields_no_pin(monkeypatch):
    loaded = make_swarm(workers=[("w0", "boxA", _IPC, "lane0")])
    # constrain this process's view so the assigned set can never be a subset
    monkeypatch.setattr(cr.os, "sched_getaffinity", lambda pid: {0})
    calls = []
    monkeypatch.setattr(cr.os, "sched_setaffinity", lambda *a, **k: calls.append(a))
    dec = cr.pin_worker_process(loaded, "w0", "floor", physical_cores=list(range(20)))
    assert dec.should_pin is False and calls == []   # no partial pin
    assert "FAIL-OPEN" in dec.transcript


# --------------------------------------------------------------------------------------
# intercept_ratio + format helpers
# --------------------------------------------------------------------------------------


def test_intercept_ratio_from_loadresult():
    loaded = make_swarm(n_layers=20, intercept_layers=(5,))   # 1 of 20 moe layers
    assert cr.intercept_ratio(loaded) == pytest.approx(0.05)


def test_format_core_list_compacts_ranges():
    assert cr.format_core_list([0, 1, 2, 3, 15]) == "0-3,15"
    assert cr.format_core_list([16, 17]) == "16-17"
    assert cr.format_core_list([]) == ""


def test_plan_pin_head_and_worker_agree_disjoint():
    """The end-to-end cooperative property: the head process and the worker process each call
    plan_pin with the SAME swarm + physical cores and get DISJOINT sets — no IPC (A.1)."""
    loaded = make_swarm(n_layers=20, intercept_layers=(5,))   # ratio 0.05 ⇒ auto→tuned
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 20:
        pytest.skip("needs a 20-core view to exercise the validated tier-2 row")
    head = cr.plan_pin(loaded, "head", "auto", physical_cores=allowed[:20])
    worker = cr.plan_pin(loaded, "w0", "auto", physical_cores=allowed[:20])
    assert head.should_pin and worker.should_pin
    assert set(head.cores).isdisjoint(worker.cores)
    assert head.tier2_matched and worker.tier2_matched   # both took the validated row
    assert head.threads == 16 and worker.threads == 2
