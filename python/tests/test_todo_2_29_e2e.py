"""todo-2-29 R-POLICY-E2E — the release number, with 2-3b-style bootstrap-CI rigor.

Runs the hermetic C++ replay sim (test-ff-roster-policy e2e) over the COMMITTED real gate21 decode
trace (tests/evidence/todo-2-29/traces/gate21-decode.jsonl — 3 prompts x 255 decode tokens x 2
layers = 1530 frames), parses the 12 per-(layer,capacity) cells, and computes a PAIRED bootstrap CI
of the mean VRAM-hit-rate delta under the RATIFIED operating point (N_PROFILE=512, the §5 cost chain,
faithful STATIC/plain-LRU baselines, one concatenated worker-lifetime session):

  * PRIMARY (the release claim): policy - static full-owned id-order. The packet's baseline (§8.2);
    the claim is whatever CI-bounded delta the honest config yields (may be IMPROVEMENT/NULL/REGRESSION).
  * SECONDARY: policy - plain-LRU (the cost-efficiency tradeoff) + the promotion-count reduction.

A REAL trace is mandatory — synthetic ids have no routing locality, so static/policy would tie
(the bench-RNG caveat, packet §8.2). NULL-honest per D-204 (honest wording): the verdict is whatever
the CI shows, reported, never inflated. The independence is SINGLE-TRACE (stated in the result's
`independence_bound`); the bootstrap is a CI on this trace's per-cell dispersion, not a population CI.
Writes the evidence packet to tests/evidence/todo-2-29/e2e-result.json.

Skips clean if the sim binary isn't built (the ff-tests umbrella builds it; a bare `pytest` may not).
"""
from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "cpp/ff_llama.cpp/build-ff-on/bin/test-ff-roster-policy"
_TRACE = _REPO / "tests/evidence/todo-2-29/traces/gate21-decode.jsonl"
_EVID = _REPO / "tests/evidence/todo-2-29/e2e-result.json"


def _percentile(sorted_xs, p):
    if not sorted_xs:
        raise ValueError("percentile of empty sequence")
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    rank = (p / 100.0) * (len(sorted_xs) - 1)
    lo = int(rank)
    frac = rank - lo
    hi = min(lo + 1, len(sorted_xs) - 1)
    return float(sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * frac)


def _paired_bootstrap_ci(deltas, n_boot=10000, conf=0.95, seed=20260718):
    """CI of the MEAN of paired per-cell deltas — resample the cells (paired) with replacement."""
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(n_boot):
        means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo_p = (1.0 - conf) / 2.0 * 100.0
    hi_p = (1.0 - (1.0 - conf) / 2.0) * 100.0
    return {
        "point": sum(deltas) / n,
        "ci_lo": _percentile(means, lo_p),
        "ci_hi": _percentile(means, hi_p),
        "conf": conf,
        "n_cells": n,
        "n_boot": n_boot,
    }


def _run_sim():
    out = subprocess.run([str(_BIN), "e2e", str(_TRACE)], capture_output=True, text=True, timeout=180)
    cells = []
    grab = False
    for line in out.stdout.splitlines():
        if line.strip() == "E2E_CELLS_BEGIN":
            grab = True
            continue
        if line.strip() == "E2E_CELLS_END":
            grab = False
            continue
        if grab and line.strip().startswith("{"):
            cells.append(json.loads(line))
    return cells, out.stdout


def test_policy_beats_static_id_order_bootstrap_ci():
    if not _BIN.exists():
        pytest.skip(f"sim binary not built ({_BIN}); build the ff-tests umbrella first")
    if not _TRACE.exists():
        pytest.skip(f"real gate21 trace fixture absent ({_TRACE})")

    cells, _raw = _run_sim()
    assert len(cells) >= 12, f"need >=12 cells for the bootstrap (2-3b), got {len(cells)}"

    # G2 (review-1): the paired bootstrap is ORDER-INVARIANT by construction (it resamples cells with
    # replacement), so this shuffle is a no-op on the statistic — NOT the ruled "randomized cell
    # order" (that governs measurement collection order, which the committed trace fixes). Kept only
    # as an order-invariance smoke check; it does not manufacture independence the single trace lacks.
    random.Random(20260718).shuffle(cells)

    d_static = [c["hitrate_policy"] - c["hitrate_static"] for c in cells]   # PRIMARY (release claim)
    d_lru = [c["hitrate_policy"] - c["hitrate_lru"] for c in cells]         # SECONDARY (cost tradeoff)
    promos_lru = sum(c["promos_lru"] for c in cells)
    promos_pol = sum(c["promos_policy"] for c in cells)

    ci_static = _paired_bootstrap_ci(d_static)
    ci_lru = _paired_bootstrap_ci(d_lru)

    verdict = ("IMPROVEMENT (CI_lo > 0)" if ci_static["ci_lo"] > 0
               else "NULL (CI straddles 0)" if ci_static["ci_hi"] >= 0
               else "REGRESSION (CI_hi < 0)")
    result = {
        "todo": "todo-2-29",
        "claim": "the 2-29 cost-aware placement policy beats static id-order placement on VRAM hit-rate",
        "trace": {
            "path": str(_TRACE.relative_to(_REPO)),
            "provenance": "REAL gate21 decode (Qwen3.5-35B-A3B Q4_K_M, gate21-ggml split, layers "
                          "10+25 intercepted to a ggml_cpu ff-worker over REOP); 3 prompts "
                          "(p1-basic/p2-medium/p3-longprefill) x 255 DECODE TOKENS x 2 layers = 1530 "
                          "frames (255, not 256: the 256th sampled token never feeds forward — the "
                          "rung-arithmetic off-by-one); captured via the FF_KCACHE_TRACE "
                          "§9.1-selection dump at ffkggml_compute.",
            # R3 (gap-fix-2): honest field names. n_trace_frames is the fixture size (the 1530
            # decode-frame trace). n_selection_events_replayed is the SUM of per-cell replayed expert
            # selections across ALL 12 (layer,capacity) cells — each cell replays its layer's frames,
            # so the total is ~12x the per-layer selection count, NOT a frame count.
            "n_trace_frames": 1530,
            "n_selection_events_replayed": sum(c["total"] for c in cells),
        },
        "n_cells": len(cells),
        "operating_point": "RATIFIED: N_PROFILE=512 burst = 512 OBSERVED STEPS PER LAYER (the human's "
                           "worker-observed-steps ruling 2026-07-18; a layer ticks once per decode "
                           "compute() it participates in, NOT wall-clock tokens); costs via the policy "
                           "§5 chain (measured->mini-burst re-measure->structural estimate, no injected "
                           "constants); STATIC = full-owned id-order (0..255) held fixed; plain-LRU = "
                           "the 2-28 default, UNPREWARMED + always-admit; the 3 prompts concatenated "
                           "into ONE continuous worker-lifetime session (burst covers observed steps "
                           "1..512 per layer, the cost-aware threshold governs 513..765). EQUIVALENCE: "
                           "this trace is FULL-OWNERSHIP (both layers observe every token), so "
                           "observed-steps == token index and the numbers are UNCHANGED by the "
                           "observed-steps re-specification.",
        "independence_bound": "SINGLE-TRACE: the 12 cells derive from ONE captured trace (3 prompts, "
                              "1 seed). They are NOT 12 independent draws — layers share the prompt "
                              "stream, capacities share the layer stream. The bootstrap CI here is a "
                              "CI on THIS trace's per-cell dispersion, not a population CI. More "
                              "prompts/seeds through the capture path (GPU-gated) is the recorded "
                              "path to genuine independence.",
        "primary_vs_static_id_order": ci_static,
        "secondary_vs_plain_lru": ci_lru,
        "promotions": {
            "plain_lru": promos_lru, "policy": promos_pol,
            "pct_fewer_transfers": round(100.0 * (promos_lru - promos_pol) / promos_lru, 2) if promos_lru else None,
        },
        "verdict_primary": verdict,
        "cells": cells,
        "note": "D-204 (honest wording) honest reporting: the verdict is the CI, never inflated. The "
                "cost terms come from the policy's own §5 estimate chain (representative NVMe+PCIe "
                "order-of-magnitude, real costs come from the burst in production); the sim isolates "
                "PLACEMENT mechanics (hit-rate / transfer count), not wall-time. The vs-static "
                "improvement is dominated by the admit-on-miss burst inheriting LRU behavior; the "
                "policy's OWN lever is the vs-LRU transfer reduction on the post-burst tail.",
    }
    _EVID.parent.mkdir(parents=True, exist_ok=True)
    _EVID.write_text(json.dumps(result, indent=2) + "\n")

    # THE RELEASE CLAIM: the policy beats static id-order, CI-bounded (lower bound strictly > 0).
    assert ci_static["ci_lo"] > 0, (
        f"policy did NOT beat static id-order with CI margin: {ci_static}")
    # structural: the policy uses no more transfers than plain LRU (the threshold gates).
    assert promos_pol <= promos_lru
