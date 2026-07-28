#!/usr/bin/env python3
"""todo-2-27 — the causal-A/B stats driver.

Reuses todo_2_3b_stats.summarize (imports, does NOT edit the 2-3b module) and adds a SEEDED
mean-DIFFERENCE bootstrap (the packet's claim primitive) + the pre-declared verdict rules. The claim
is on the MEAN per-request latency (p50 reported alongside); a difference is claimed ONLY when the
95% CI of the difference EXCLUDES 0. NULL wording follows D-204 (honest wording) ("no X DETECTED", never "X does not
exist").

Two entry points:
  * summarize_cells(cells)      -> {name: summarize(reps)} for a dict of {name: [reps...]}
  * mean_diff_bootstrap(a, b)   -> {"mean_a","mean_b","diff","ci_lo","ci_hi","excludes_zero",...}
                                   diff = mean(a) - mean(b); a<b (a faster) => negative diff.
  * ratio_bootstrap(a, b)       -> mean(a)/mean(b) CI (for the Part-A ram/nvme ratios).

CLI: todo_2_27_ab_stats.py <cells.json>
  cells.json = {"cell_name": [rep1_us, rep2_us, ...], ...} plus an optional "_compare" list of
  [name_a, name_b, kind] triples (kind in {"diff","ratio"}); prints a JSON report to stdout.
"""
import json
import random
import sys
from typing import Sequence

sys.path.insert(0, __import__("os").path.dirname(__file__))
from todo_2_3b_stats import summarize  # reuse, do not edit


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def mean_diff_bootstrap(a: Sequence[float], b: Sequence[float],
                        n_boot: int = 10000, conf: float = 0.95, seed: int = 20260718) -> dict:
    """Seeded bootstrap CI of mean(a) - mean(b). Each iter resamples BOTH cells with replacement.

    excludes_zero True iff the [lo,hi] band does not contain 0 (the pre-declared claim gate).
    """
    if len(a) < 2 or len(b) < 2:
        raise ValueError("mean-diff bootstrap needs >=2 reps per cell")
    rng = random.Random(seed)
    na, nb = len(a), len(b)
    diffs = []
    for _ in range(n_boot):
        ra = sum(a[rng.randrange(na)] for _ in range(na)) / na
        rb = sum(b[rng.randrange(nb)] for _ in range(nb)) / nb
        diffs.append(ra - rb)
    diffs.sort()
    lo_p = (1.0 - conf) / 2.0
    hi_p = 1.0 - lo_p
    lo = diffs[int(lo_p * (len(diffs) - 1))]
    hi = diffs[int(hi_p * (len(diffs) - 1))]
    return {
        "mean_a": mean(a), "mean_b": mean(b), "diff": mean(a) - mean(b),
        "ci_lo": lo, "ci_hi": hi, "conf": conf, "n_boot": n_boot,
        "excludes_zero": (lo > 0.0 or hi < 0.0),
    }


def ratio_bootstrap(a: Sequence[float], b: Sequence[float],
                    n_boot: int = 10000, conf: float = 0.95, seed: int = 20260718) -> dict:
    """Seeded bootstrap CI of mean(a) / mean(b) (a=numerator). For Part-A ram/nvme cost ratios."""
    if len(a) < 2 or len(b) < 2:
        raise ValueError("ratio bootstrap needs >=2 reps per cell")
    rng = random.Random(seed)
    na, nb = len(a), len(b)
    ratios = []
    for _ in range(n_boot):
        ra = sum(a[rng.randrange(na)] for _ in range(na)) / na
        rb = sum(b[rng.randrange(nb)] for _ in range(nb)) / nb
        if rb != 0:
            ratios.append(ra / rb)
    ratios.sort()
    lo_p = (1.0 - conf) / 2.0
    hi_p = 1.0 - lo_p
    return {
        "mean_a": mean(a), "mean_b": mean(b),
        "ratio": (mean(a) / mean(b)) if mean(b) else None,
        "ci_lo": ratios[int(lo_p * (len(ratios) - 1))],
        "ci_hi": ratios[int(hi_p * (len(ratios) - 1))],
        "conf": conf, "n_boot": len(ratios),
    }


def part_b_verdict(mean_a, mean_b, mean_c, mean_d,
                   diff_c_a: dict, diff_b_a: dict, diff_c_b: dict) -> dict:
    """The PRE-DECLARED Part-B verdict rule (CONFIRMED / PARTIAL / NULL) — the human's hypothesis test.

    A = all-cpu comparator; B = cache low-budget nvme (BEFORE); C = cache low-budget auto (AFTER);
    D = all-vram hit floor.  diffs are mean-difference bootstraps of (first - second).

    CONFIRMED: mean(B) >= mean(A) (cache-slower-than-CPU reproduced) AND mean(C) < mean(A), both CIs
               excluding 0 — the fix FLIPS the sign.
    PARTIAL:   mean(C) < mean(B) (CI excludes 0) but mean(C) >= mean(A) — source is A cause, not THE
               cause; report the residual decomposition (co-suspects h2d + mixed-graph).
    NULL:      C vs B CI straddles 0 — "no promotion-source effect DETECTED at this cell" (D-204 (honest wording)).
    """
    c_lt_a = mean_c < mean_a and diff_c_a["excludes_zero"]
    b_ge_a = mean_b >= mean_a and diff_b_a["excludes_zero"]
    c_lt_b = mean_c < mean_b and diff_c_b["excludes_zero"]

    if b_ge_a and c_lt_a:
        v = "CONFIRMED"
        note = ("the human's hypothesis holds as PRIMARY cause: cache-slower-than-CPU reproduced "
                "(B>=A) AND the fix flips it (C<A), both CIs excluding 0.")
    elif c_lt_b and mean_c >= mean_a:
        v = "PARTIAL"
        note = ("promotion source is A cause, not THE cause: C<B (CI excludes 0) but C still >= A. "
                "Residual co-suspects (h2d, batch-1 mixed-graph) quantified below.")
    elif not diff_c_b["excludes_zero"]:
        v = "NULL"
        note = ("no promotion-source effect DETECTED at this cell (C vs B CI straddles 0). The fix "
                "still lands structurally (no per-promotion gguf parse, no storage dependence); the "
                "CLAIM is scoped to what was measured (D-204 (honest wording)).")
    else:
        v = "INCONCLUSIVE"
        note = ("pattern does not match a pre-declared case; report the raw diffs and decide by hand "
                "(do not soften).")
    return {"verdict": v, "note": note,
            "mean_A_allcpu": mean_a, "mean_B_nvme": mean_b, "mean_C_auto": mean_c, "mean_D_allvram": mean_d,
            "C_vs_A": diff_c_a, "B_vs_A": diff_b_a, "C_vs_B": diff_c_b}


def summarize_cells(cells: dict) -> dict:
    return {name: summarize(reps) for name, reps in cells.items() if not name.startswith("_")}


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: todo_2_27_ab_stats.py <cells.json>\n")
        return 2
    with open(argv[1]) as f:
        data = json.load(f)
    compares = data.get("_compare", [])
    report = {"summary": summarize_cells(data), "comparisons": []}
    for tri in compares:
        a_name, b_name, kind = tri[0], tri[1], tri[2]
        a, b = data[a_name], data[b_name]
        if len(a) < 2 or len(b) < 2:
            # smoke path (n<2): bootstrap undefined; report the point estimate only, declared.
            r = {"note": "n<2 — bootstrap skipped (smoke)", "mean_a": mean(a), "mean_b": mean(b)}
        elif kind == "ratio":
            r = ratio_bootstrap(a, b)
        else:
            r = mean_diff_bootstrap(a, b)
        report["comparisons"].append({"a": a_name, "b": b_name, "kind": kind, "result": r})
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
