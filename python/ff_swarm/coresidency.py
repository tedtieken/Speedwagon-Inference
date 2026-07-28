"""Cooperative co-residency pinning — the shared, torch-free, subprocess-free module
(todo-2-11, packet A.2). Imported by BOTH ``ff.runner`` (the `ff run` head launcher)
and ``ff_worker.startup`` (the manually-launched worker); it introduces zero new
dependency edges (``ff_swarm`` already sits below both).

The problem (packet §0): `ff run` spawns ONLY the head; the worker is a separate
`ff-worker` process. There is no live channel to tell a worker its core set (adding one
would touch the frozen REOP / ff-seam wire). So pinning is a *two-process cooperative*
problem, solved by a **deterministic partition** both processes compute identically from
two shared inputs (D-a):

  1. the swarm.yaml bytes  — both `load_swarm` the same file → identical topology/ratio.
  2. the machine's PHYSICAL-core sysfs topology — machine-global, byte-identical for both
     processes regardless of who launched them (NOT the per-process cpuset mask).

Because both inputs are shared, ``partition(view, physical_cores, tier, ratio)`` returns
the SAME disjoint assignment on both sides with no coordination channel. An independent
per-process ``assigned ⊆ allowed`` fail-open guard (A.1) handles the one residual case —
an operator externally constraining the two processes to *different* cpusets — by degrading
to no-pin + warn rather than pinning a core the process cannot run on.

Never-constrain-remote (A.6): pinning applies ONLY to a worker classified co-resident
(same Box AND every endpoint ``ipc://``, D-b). A remote / tcp / different-Box / ambiguous
worker never enters the pin path (positive-detection-only), and the guard fails open on any
topology anomaly. This module never oversubscribes and never overlaps head with worker.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# classify_worker verdicts
LOCAL_IPC = "LOCAL_IPC"
REMOTE_OR_AMBIGUOUS = "REMOTE_OR_AMBIGUOUS"

# policy values (D-f): auto (tuned for a validated profile, else floor), floor (tier-1
# deterministic), off (byte-identical legacy behavior — the honest naive baseline).
POLICIES = ("auto", "floor", "off")

_SYSFS_CPU_ROOT = "/sys/devices/system/cpu"

# --- Tier-2 validated lookup (D-e) -------------------------------------------------------
# The single T21 datum proves ratio-DEPENDENCE, not a curve shape, so tier-2 is a *lookup*
# for the ONE measured profile with a tier-1 fallback everywhere else — never a fitted
# interpolation. `clamp(round(C*r), 2, C//2)` is documented ONLY as the seed that generated
# this row (r≈0.05, C=20 → worker≈round(1)=clamped 2, head≈16), NOT as a general formula.
# `promoted` reflects the §B evidence gate: auto ships this row as the default ONLY when the
# co-located evidence run showed tuned ≤ floor. Flip to False (honest) if it did not.
_TIER2_ROWS = [
    {
        "name": "T21/M1r-w2h16",
        "ratio_lo": 0.0,   # exclusive: a zero-dispatch plan needs no worker split
        "ratio_hi": 0.10,
        "cores": 20,
        "head": 16,
        "worker": 2,
        "promoted": True,
        "provenance": "tests/evidence/t21-profile/dev-sweep/derived/sweep-surface.yaml "
                      "(w2h16=59.016 beat w16h16-tsd=69.158; re-measured under todo-2-11 §B)",
    },
]


# --- public result types -----------------------------------------------------------------


@dataclass(frozen=True)
class CoResidencyView:
    head_node: str | None
    head_box: str | None
    coresident_workers: tuple[str, ...]
    # node_name -> (same_box: bool, classification: LOCAL_IPC|REMOTE_OR_AMBIGUOUS)
    classifications: dict = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True)
class CoreAssignment:
    node: str
    role: str            # "head" | "worker"
    cores: tuple[int, ...]
    threads: int


@dataclass(frozen=True)
class Partition:
    tier: int            # the EFFECTIVE tier applied (2 only when a validated row matched)
    intercept_ratio: float
    tier2_matched: bool
    assignments: dict    # node_name -> CoreAssignment (head + each co-resident worker)
    reason: str = ""


@dataclass(frozen=True)
class PinDecision:
    node: str
    policy: str
    should_pin: bool
    cores: tuple[int, ...]
    threads: int | None
    tier: int | None
    tier2_matched: bool
    transcript: str      # the observable per-process policy line (A.6 / hld amendment)


# --- physical-core enumeration -----------------------------------------------------------


def _read_sysfs_physical(sysfs_root: str) -> list[int]:
    """One logical CPU id per physical core, keyed by (physical_package_id, core_id).
    Returns [] on ANY unreadable/partial sysfs so the caller falls back cleanly."""
    seen: dict[tuple[int, int], int] = {}
    try:
        base = Path(sysfs_root)
        entries = sorted(base.glob("cpu[0-9]*"), key=lambda p: p.name)
        if not entries:
            return []
        for d in entries:
            m = re.fullmatch(r"cpu(\d+)", d.name)
            if not m:
                continue
            topo = d / "topology"
            pkg = int((topo / "physical_package_id").read_text().strip())
            core = int((topo / "core_id").read_text().strip())
            cpu = int(m.group(1))
            key = (pkg, core)
            if key not in seen or cpu < seen[key]:
                seen[key] = cpu
    except (OSError, ValueError):
        return []
    return sorted(seen.values())


def machine_global_physical_cores(sysfs_root: str = _SYSFS_CPU_ROOT) -> list[int] | None:
    """The RELIABLE, caller-INDEPENDENT physical-core list from machine-global sysfs topology,
    or ``None`` when sysfs topology is unavailable. This is the basis the pin path MUST use: it
    describes the hardware, not the calling process, so both head and worker compute the same
    set. There is deliberately NO affinity fallback here — ``os.sched_getaffinity(0)`` is
    per-process, so partitioning from it could give the two processes DIFFERENT core sets and
    silently break the hard-disjointness guarantee. No machine-global topology ⇒ the caller
    fails open (no pin), never partitions from a caller-dependent source."""
    cores = _read_sysfs_physical(sysfs_root)
    return cores or None


def enumerate_physical_cores(sysfs_root: str = _SYSFS_CPU_ROOT) -> list[int]:
    """Deterministic list of one logical cpu id per PHYSICAL core (SMT siblings deduped by
    (package, core)). Fallback when sysfs is unreadable (WSL/container): sorted
    ``os.sched_getaffinity(0)`` — and in that fallback SMT-dedup is NOT claimed. NOTE: this
    convenience fallback is for non-pin callers (diagnostics, thread-count sizing); the PIN
    path uses ``machine_global_physical_cores`` and fails open when sysfs is unavailable."""
    cores = _read_sysfs_physical(sysfs_root)
    if cores:
        return cores
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


# --- detection (A.3, D-b) ----------------------------------------------------------------


def classify_worker(node) -> str:
    """LOCAL_IPC iff ALL of the node's endpoints (management/reop/preload, both bind and
    connect) are ``ipc://`` — a Unix-domain socket literally cannot cross a machine, the
    hardest local proof. ANY tcp:// (incl. tcp://127.0.0.1 — no loopback exception in v0)
    or a missing transport ⇒ REMOTE_OR_AMBIGUOUS."""
    t = getattr(node, "transport", None)
    if t is None:
        return REMOTE_OR_AMBIGUOUS
    for pair in (t.management, t.reop, t.preload):
        for uri in (getattr(pair, "bind", None), getattr(pair, "connect", None)):
            if not isinstance(uri, str) or not uri.startswith("ipc://"):
                return REMOTE_OR_AMBIGUOUS
    return LOCAL_IPC


def detect_coresidency(loaded) -> CoResidencyView:
    """Pure over a validated ``LoadResult``. A worker is co-resident iff it is in the SAME
    Box as the head AND ``classify_worker`` == LOCAL_IPC (the strictest intersection, D-b)."""
    node_to_box = loaded.placement.node_to_box
    head_node = head_box = None
    for box in loaded.swarm.boxes:
        for n in box.nodes:
            if n.role == "head":
                head_node, head_box = n.name, box.name
    coresident: list[str] = []
    classifications: dict[str, tuple[bool, str]] = {}
    for box in loaded.swarm.boxes:
        for n in box.nodes:
            if n.role != "worker":
                continue
            same_box = head_box is not None and node_to_box.get(n.name) == head_box
            klass = classify_worker(n)
            classifications[n.name] = (same_box, klass)
            if same_box and klass == LOCAL_IPC:
                coresident.append(n.name)
    coresident_t = tuple(sorted(coresident))
    if not coresident_t:
        reason = "no co-resident worker (no same-Box all-ipc worker) — never-constrain-remote"
    else:
        reason = f"co-resident (same-Box ∧ all-ipc): {list(coresident_t)}"
    return CoResidencyView(head_node, head_box, coresident_t, classifications, reason)


# --- intercept ratio (A.2) ---------------------------------------------------------------


def intercept_ratio(loaded) -> float:
    """(#intercepted MoE layers) / (#MoE layers). Derived from the validated placement +
    model metadata — NEVER a model-name guess. Accepts a ``LoadResult`` (preferred) or a
    duck-typed BuiltPlan (``.modes`` list[(idx, mode_int)]; MODE_INTERCEPT == 2)."""
    if hasattr(loaded, "placement") and hasattr(loaded, "swarm"):
        moe = set(loaded.swarm.model.metadata.moe_layers)
        if not moe:
            return 0.0
        intercepted = sum(1 for L, m in loaded.placement.layer_modes.items()
                          if m == "intercept" and L in moe)
        return intercepted / len(moe)
    modes = getattr(loaded, "modes", None)
    moe_attr = getattr(loaded, "moe_layers", None)
    if modes is not None and moe_attr:
        intercepted = sum(1 for _idx, mi in modes if mi == 2)
        return intercepted / len(set(moe_attr))
    return 0.0


# --- partition (A.5) ---------------------------------------------------------------------


def _even_slices(pool: list[int], k: int) -> list[list[int]]:
    """Split ``pool`` into k contiguous, near-even chunks (deterministic; earlier chunks get
    the remainder). Empty chunks only if k > len(pool) (guarded against in partition)."""
    if k <= 0:
        return []
    n = len(pool)
    base, extra = divmod(n, k)
    out, i = [], 0
    for j in range(k):
        take = base + (1 if j < extra else 0)
        out.append(pool[i:i + take])
        i += take
    return out


def _match_tier2(ratio: float, C: int, n_workers: int):
    """Return the validated tier-2 row for (ratio, C) with a single co-resident worker, or
    None (⇒ tier-1 fallback). Only ``promoted`` rows are eligible (D-e)."""
    if n_workers != 1:
        return None
    for row in _TIER2_ROWS:
        if (row["promoted"] and C == row["cores"]
                and row["ratio_lo"] < ratio <= row["ratio_hi"]):
            return row
    return None


def partition(view: CoResidencyView, physical_cores, *, tier: int,
              intercept_ratio: float) -> Partition:  # noqa: A002 (kwarg name mirrors A.2)
    """Deterministic disjoint assignment: head takes the low cores, each co-resident worker a
    disjoint high slice. Pure function of (view, physical_cores, tier, ratio) — this is what
    lets the head and worker agree with no IPC. Never oversubscribes; never overlaps."""
    cores = list(physical_cores)
    C = len(cores)
    workers = list(view.coresident_workers)
    if not workers or C < 2 or view.head_node is None:
        return Partition(tier=1, intercept_ratio=intercept_ratio, tier2_matched=False,
                         assignments={}, reason="no co-resident worker / <2 cores: no pin")

    row = _match_tier2(intercept_ratio, C, len(workers)) if tier == 2 else None
    if row is not None:
        head_n = row["head"]
        worker_pool = cores[head_n:head_n + row["worker"]]
        eff_tier, tier2_matched = 2, True
    else:
        eff_tier, tier2_matched = 1, False
        k = len(workers)
        # >=k so each worker gets >=1 core; <=C-1 so the head keeps >=1. For C>=4 this is the
        # 3/4 : 1/4 head-favoring floor (C=20 → head 15 / worker 5); at C=2 the clamp keeps
        # both sides non-empty (head 1 / worker 1) — the 3/4 formula is the C>=4 regime.
        worker_total = min(max(C // 4, k), C - 1)
        head_n = C - worker_total
        worker_pool = cores[head_n:]

    assignments: dict[str, CoreAssignment] = {}
    head_cores = tuple(cores[:head_n])
    assignments[view.head_node] = CoreAssignment(view.head_node, "head", head_cores,
                                                 len(head_cores))
    for name, sl in zip(workers, _even_slices(worker_pool, len(workers))):
        assignments[name] = CoreAssignment(name, "worker", tuple(sl), len(sl))
    reason = (f"tier={eff_tier} ({'tuned/validated-row' if tier2_matched else 'floor'}) "
              f"C={C} head={head_n} worker_pool={len(worker_pool)} ratio={intercept_ratio:.4f}")
    return Partition(tier=eff_tier, intercept_ratio=intercept_ratio,
                     tier2_matched=tier2_matched, assignments=assignments, reason=reason)


# --- the fail-open guard + affinity application (A.1) ------------------------------------


def assigned_subset_ok(assigned_cores) -> bool:
    """The A.1 guard: True iff the assigned set is non-empty AND a subset of this process's
    actual ``sched_getaffinity`` mask. False (⇒ caller fails open, applies NO pin) on an
    empty set, a cpuset-divergence mismatch, or an OS without sched affinity."""
    cores = set(assigned_cores)
    if not cores:
        return False
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return False
    return cores.issubset(allowed)


def apply_current_process_affinity(cpu_ids) -> None:
    """Pin THIS process (``os.sched_setaffinity(0, ...)``). Callers gate on
    ``assigned_subset_ok`` first; this raises on an unsupported OS (caller catches)."""
    os.sched_setaffinity(0, set(cpu_ids))


# --- range formatting for taskset -c -----------------------------------------------------


def format_core_list(cores) -> str:
    """Compact ``taskset -c`` list: [0,1,2,3,15] -> "0-3,15"."""
    xs = sorted(set(cores))
    if not xs:
        return ""
    parts: list[tuple[int, int]] = []
    start = prev = xs[0]
    for c in xs[1:]:
        if c == prev + 1:
            prev = c
            continue
        parts.append((start, prev))
        start = prev = c
    parts.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


# --- the high-level per-process decision (shared by head + worker) -----------------------


def _no_pin(node_name: str, policy: str, reason: str) -> PinDecision:
    return PinDecision(node=node_name, policy=policy, should_pin=False, cores=(),
                       threads=None, tier=None, tier2_matched=False,
                       transcript=f"co-residency policy={policy} node={node_name}: {reason} (no pin)")


def plan_pin(loaded, node_name: str, policy: str = "auto", *,
             physical_cores=None) -> PinDecision:
    """Compute the pin decision for ``node_name`` (head or a worker) under ``policy``.
    Applies detection → ratio → tier resolution → partition → the fail-open guard. Returns a
    PinDecision; NEVER raises for a normal topology, NEVER mutates anything (the head taskset
    prefix / worker sched_setaffinity are applied by the caller). policy=off ⇒ legacy no-pin."""
    policy = (policy or "auto").strip()
    if policy not in POLICIES:
        policy = "auto"
    if policy == "off":
        return _no_pin(node_name, policy, "policy=off, legacy behavior")

    view = detect_coresidency(loaded)
    if not view.coresident_workers:
        return _no_pin(node_name, policy, "no co-resident worker detected")
    if node_name != view.head_node and node_name not in view.coresident_workers:
        return _no_pin(node_name, policy, "node is not co-resident (remote / tcp / other-Box)")

    ratio = intercept_ratio(loaded)
    tier = 2 if policy == "auto" else 1     # auto tries tuned; floor forces tier-1
    if physical_cores is None:
        # Pin ONLY from machine-global sysfs topology — never the per-process affinity fallback,
        # which could give the head and worker different sets and break disjointness. Unavailable
        # ⇒ FAIL-OPEN (no pin + warn), preserving the hard-disjointness contract (gap-fix-1 #3).
        cores = machine_global_physical_cores()
        if cores is None:
            return _no_pin(node_name, policy,
                           "machine-global sysfs topology unavailable — FAIL-OPEN "
                           "(cannot guarantee cross-process disjointness)")
    else:
        cores = list(physical_cores)
    part = partition(view, cores, tier=tier, intercept_ratio=ratio)
    a = part.assignments.get(node_name)
    if a is None or not a.cores:
        return _no_pin(node_name, policy, "empty assignment for this node")
    if not assigned_subset_ok(a.cores):
        return _no_pin(node_name, policy,
                       f"assigned {format_core_list(a.cores)} NOT subset of allowed cpus — "
                       "FAIL-OPEN (cpuset divergence)")
    tuned = "tuned" if part.tier2_matched else "floor"
    transcript = (f"co-residency policy={policy} node={node_name} role={a.role} "
                  f"tier={part.tier}/{tuned} cores={format_core_list(a.cores)} "
                  f"threads={a.threads} ratio={ratio:.4f} "
                  f"coresident={list(view.coresident_workers)}")
    return PinDecision(node=node_name, policy=policy, should_pin=True, cores=a.cores,
                       threads=a.threads, tier=part.tier, tier2_matched=part.tier2_matched,
                       transcript=transcript)


def pin_worker_process(loaded, node_name: str, policy: str = "auto", *,
                       physical_cores=None) -> PinDecision:
    """Worker-side helper: compute the decision and, when it says so, actually pin THIS
    process via ``os.sched_setaffinity``. Returns the decision (the caller clamps threads).
    A guard-failed / remote / off decision applies nothing (never-constrain-remote)."""
    dec = plan_pin(loaded, node_name, policy, physical_cores=physical_cores)
    if dec.should_pin:
        try:
            apply_current_process_affinity(dec.cores)
        except (AttributeError, OSError):
            # unsupported OS — fail open, report no-pin (legacy behavior preserved)
            return _no_pin(node_name, dec.policy, "sched_setaffinity unavailable")
    return dec
