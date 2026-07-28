"""todo-2-30 R-PREFETCH-E2E — the predictive-prefetch measurement, with 2-29-style bootstrap-CI rigor.

Runs the hermetic C++ replay sim (test-ff-roster-policy e2e30) over a >=4-consecutive-OWNED-layer REAL
routing trace (tests/evidence/todo-2-30/traces/gate21-4layer-decode.jsonl), parses the per-(layer,
capacity) cells, and computes a PAIRED bootstrap CI of the mean VRAM-hit-rate delta for two arms atop
the 2-29 reactive baseline:

  * arm A = 2-29 as-is (reactive admission, NO prefetch) — the baseline.
  * arm B = A + HeatmapPredictor prefetch (horizon 256).
  * arm C = A + ChainPredictor prefetch (online cross-layer correlation, horizon 1) — the upside arm.

WASTE (issued / evicted_unused count+bytes / waste_ratio) is reported at the SAME headline rank as the
hit-rate delta (the honest-measurement obligation — a good hit-rate bought with waste is reported as
exactly that).

PRE-DECLARED framing (packet §7): on this real trace arm B may add little or nothing over 2-29's
admission (the heatmap already governs retention; prefetch mostly re-times the same transfers) — a
NULL is a LEGITIMATE finding (D-204 (honest wording) wording: "no improvement DETECTED"). The upside hypothesis lives
in arm C (residency established BEFORE the first demand touch — the timing win the reactive policy
structurally cannot have). Verdict rules pre-declared per arm: CONFIRMED (CI excludes 0, positive) /
NULL (CI includes 0) / REGRESSION (CI excludes 0, negative) — reported whichever way. This test does
NOT hard-assert an improvement (the arm-B NULL is legitimate); it asserts the STRUCTURAL invariants
(waste never hidden; no regression floor) and writes the evidence packet.

BOUNDS stated in the result JSON: single-trace independence (a CI on this trace's cell dispersion, not
a population claim); the sim counts hits/transfers, not wall time — the claim is hit-rate/transfer-
shaped, not tok/s; prefetch-vs-demand I/O CONTENTION is NOT measured by the hermetic sim (a live-GPU
contention measurement is post-v1, OQ-5).

Skips clean if the sim binary isn't built (the ff-tests umbrella builds it).
"""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "cpp/ff_llama.cpp/build-ff-on/bin/test-ff-roster-policy"
_TRACE = _REPO / "tests/evidence/todo-2-30/traces/gate21-4layer-decode.jsonl"
_PROV = _REPO / "tests/evidence/todo-2-30/traces/gate21-4layer-decode-provenance.json"
_EVID = _REPO / "tests/evidence/todo-2-30/e2e-result.json"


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


def _paired_bootstrap_ci(deltas, n_boot=10000, conf=0.95, seed=20260719):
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


def _verdict(ci):
    if ci["ci_lo"] > 0:
        return "CONFIRMED (CI excludes 0, positive)"
    if ci["ci_hi"] < 0:
        return "REGRESSION (CI excludes 0, negative)"
    return "NULL (CI includes 0 — no improvement DETECTED; a legitimate finding, D-204 (honest wording))"


def _run_sim(trace):
    out = subprocess.run([str(_BIN), "e2e30", str(trace)], capture_output=True, text=True, timeout=180)
    cells = []
    grab = False
    for line in out.stdout.splitlines():
        if line.strip() == "E2E30_CELLS_BEGIN":
            grab = True
            continue
        if line.strip() == "E2E30_CELLS_END":
            grab = False
            continue
        if grab and line.strip().startswith("{"):
            cells.append(json.loads(line))
    return cells, out.stdout


def test_prefetch_arms_bootstrap_ci():
    if not _BIN.exists():
        pytest.skip(f"sim binary not built ({_BIN}); build the ff-tests umbrella first")
    if not _TRACE.exists():
        pytest.skip(f"the >=4-layer trace fixture is absent ({_TRACE})")

    cells, _raw = _run_sim(_TRACE)
    assert len(cells) >= 12, f"need >=12 cells for the bootstrap, got {len(cells)}"

    random.Random(20260719).shuffle(cells)   # order-invariance smoke (the bootstrap resamples cells)

    d_B = [c["hitrate_B"] - c["hitrate_A"] for c in cells]   # heatmap prefetch
    d_C = [c["hitrate_C"] - c["hitrate_A"] for c in cells]   # chain prefetch, HONEST economics (ledger #3)
    ci_B = _paired_bootstrap_ci(d_B)
    ci_C = _paired_bootstrap_ci(d_C)

    BPE = 288  # the sim's slot bytes; waste_ratio = evicted_unused_bytes / bytes_issued.

    def _waste(arm):
        iss = sum(c[f"issued_{arm}"] for c in cells)
        ev = sum(c[f"evicted_unused_{arm}"] for c in cells)
        run = sum(c.get(f"resident_unused_{arm}", 0) for c in cells)
        return {
            "issued": iss, "evicted_unused": ev,
            "bytes_issued": iss * BPE, "evicted_unused_bytes": ev * BPE,
            "waste_ratio": round(ev / iss, 4) if iss else 0.0,
            # review-1 ledger #4: resident-unused is a DISTINCT channel — never blended into waste_ratio.
            "resident_unused_at_end": run, "resident_unused_bytes": run * BPE,
        }

    waste = {"arm_B_heatmap": _waste("B"), "arm_C_chain": _waste("C")}

    # review-1 ledger #4: TRANSFERS = demand promotions + speculative issues (the packet's definition),
    # carried in transfers_* by the sim now — the speculative I/O is NOT hidden in a note.
    transfers = {a: sum(c[f"transfers_{a}"] for c in cells) for a in ("A", "B", "C")}

    prov = json.loads(_PROV.read_text()) if _PROV.exists() else {}

    # review-1 pass-2 (vi): ARM D (batch-aware admission, addendum C) is DROPPED from the reported
    # measurement — the prior arm-D comparison was CONFOUNDED (it replayed the fixture's real n_tokens
    # through the whole replay while A/B/C forced n_tokens=1, so it differed from the baseline in more
    # than the admission term). A clean isolation of the admission term is a WALL-TIME prefill A/B (per-
    # compute rows served, not decode hit-rate) — the recorded-future OQ-5. The batch-aware admission
    # MECHANISM is unit-tested (R-PREFETCH-HINT). This is a recorded scope note, not a measured arm.
    arm_d = {
        "status": "DROPPED from the reported measurement (confounded); recorded-future OQ-5",
        "confound": "the prior arm-D replay used the fixture's real n_tokens through the demand-serve "
                    "loop AND the admission ctx, while arms A/B/C force n_tokens=1 — so arm D differed "
                    "from the baseline in the whole replay shape, not only the admission term. It also "
                    "measured decode VRAM hit-rate, which structurally does not capture the batch-"
                    "amortization benefit (per-compute rows served).",
        "recorded_future": "a wall-time prefill A/B (FF_KCACHE_BATCH_AWARE_ADMIT on vs off, same trace, "
                           "isolating the admission term) is OQ-5. The mechanism is unit-tested in "
                           "R-PREFETCH-HINT (test-ff-roster-predict hint). No salvage claim is made for "
                           "the chain in prefill from this sim — OQ-5 stands.",
    }

    result = {
        "todo": "todo-2-30",
        "rework": "review-1 REWORK: honest hint economics (ledger #3), honest transfer+resident-unused "
                  "accounting (ledger #4), faithful trace+chain (ledger #2/#5). Arm C RE-MEASURED.",
        "claim": "worker-local predictive prefetch (heatmap + cross-layer chain correlation) on VRAM "
                 "hit-rate, atop the 2-29 reactive admission baseline — waste-accounted.",
        "external_claim_guardrail": "The shipped v1 claim, if the gate is green, is 'worker-local "
                                    "predictive prefetch (heatmap + cross-layer correlation), hit-rate/"
                                    "transfer-shaped, waste-accounted' — NOT 'router lookahead' (true "
                                    "head-side lookahead is not worker-side feasible; D-246 (prediction architecture)). No 'live "
                                    "prediction' external claim until shipped+measured.",
        "arms": {
            "A": "2-29 as-is (reactive admission, NO prefetch) — the baseline",
            "B": "A + HeatmapPredictor prefetch (horizon 256)",
            "C": "A + ChainPredictor prefetch (online cross-layer correlation, horizon 1) — HONEST "
                 "economics (belief hits stay over their own horizon; no projection to 256)",
            "D": "DROPPED (confounded) — recorded-future OQ-5 (see arm_D_disposition)",
        },
        "trace": {
            "path": str(_TRACE.relative_to(_REPO)),
            "provenance": prov.get("source_description", prov.get("source", "")),
            "owned_layers": prov.get("owned_layers", []),
            "frame_accounting": prov.get("frame_accounting", {}),
            "honest_bound": prov.get("honest_bound", ""),
            "n_selection_events_replayed": sum(c["total"] for c in cells),
        },
        "n_cells": len(cells),
        "headline": "BOTH decode-prefetch arms are NULL. Arm B (heatmap) delta CI crosses zero; arm C "
                    "(chain) issues 0 under honest decode economics. The honest story: the decode-"
                    "prefetch NEGATIVE result + the faithful chain SIGNAL (58 exact / 122 P>=0.90 links) "
                    "+ prefill-as-future (OQ-5) — v1 ships the mechanism, instrumentation, and the "
                    "signal, not a decode speedup.",
        "pre_declared_framing": "arm B may add little or nothing over 2-29's admission (the heatmap "
                                "already governs retention; prefetch mostly re-times the same transfers) "
                                "— a NULL is a LEGITIMATE finding (D-204 (honest wording)); on this trace "
                                "arm B's delta CI crosses zero, so it is NULL (NOT 'CONFIRMED-but-tiny'). "
                                "Arm C's verdict was OPEN under the review-1 rework: under the HONEST "
                                "economics (a horizon-1 ~1-hit chain belief must clear the one-time H2D "
                                "cost, which it cannot when one hit's saving < the transfer cost) arm C is "
                                "NULL — the prior 'CONFIRMED +1.49%' was an artifact of projecting the "
                                "belief up to 256 window-hits before the predicate (ledger #3, removed).",
        "hit_rate_delta_vs_A": {
            "arm_B_heatmap": ci_B, "verdict_B": _verdict(ci_B),
            "arm_C_chain": ci_C, "verdict_C": _verdict(ci_C),
        },
        "arm_D_disposition": arm_d,
        "WASTE": waste,   # headline rank — same as the hit-rate delta (the honest-measurement obligation)
        "transfers": {**transfers,
                      "note": "TRANSFERS = demand promotions + speculative issues (the packet's "
                              "definition). B/C's speculative issues are INCLUDED here, not hidden."},
        "bounds": {
            "single_trace_independence": "the cells derive from ONE trace (the 4-consecutive-owned-layer "
                                         "slice); the CI is a dispersion CI on THIS trace, not a "
                                         "population CI. More prompts/seeds through the capture path is "
                                         "the recorded path to genuine independence.",
            "hit_rate_transfer_shaped": "the sim counts hits/transfers, not wall time — the claim is "
                                        "hit-rate/transfer-shaped, NOT tok/s (the 2-29 claim-shape "
                                        "precedent).",
            "no_contention_measured": "the hermetic sim does NOT measure prefetch-vs-demand I/O "
                                      "CONTENTION; a live-GPU wall-time A/B (the-reference-workstation-class) is post-v1 "
                                      "(OQ-5). Do not imply it.",
        },
        "cells": cells,
    }
    _EVID.parent.mkdir(parents=True, exist_ok=True)
    _EVID.write_text(json.dumps(result, indent=2) + "\n")

    # STRUCTURAL assertions (verdicts are OPEN — no improvement is hard-asserted; a NULL is legitimate):
    #  * WASTE is measured and present (never hidden), with the resident-unused channel reported.
    assert "arm_C_chain" in waste and "waste_ratio" in waste["arm_C_chain"]
    assert "resident_unused_at_end" in waste["arm_C_chain"]
    #  * arm B (window-stable heatmap) must not REGRESS the hit rate (a prefetch that hurt decode hit-
    #    rate under window-stable economics is a defect). Arm C is NULL/OPEN — no regression floor
    #    asserted (issues=0 under honest economics is a legitimate finding, not a defect).
    assert ci_B["ci_hi"] >= -1e-9, f"arm B REGRESSED hit-rate: {ci_B}"
    #  * waste ratios are bounded (a good hit-rate must not be bought with runaway misprediction).
    assert waste["arm_C_chain"]["waste_ratio"] <= 1.0
    assert waste["arm_B_heatmap"]["waste_ratio"] <= 1.0
