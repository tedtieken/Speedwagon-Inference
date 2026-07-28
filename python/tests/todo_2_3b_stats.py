"""todo-2-3b — load-time distribution statistics + the pre-declared variance claim rule.

Pure, dependency-light (stdlib only) stats over the raw per-cell load_us reps emitted by
ff-load-probe. Reuses the min/max/mean/stdev + p50/p95 shape of ffn_numerics_probe's
`stats()` (plan §4b: "reuse the stats_json shape where natural"), extended with the
dispersion measures the causal A/B needs (CV, MAD, variance) and the bootstrap dispersion
ratio.

THE PRE-DECLARED CLAIM RULE (plan §4b, ratified): a candidate cell's dispersion is called
"variance reduced" vs a baseline cell ONLY IF the UPPER bound of the 95% bootstrap CI of the
dispersion ratio (candidate / baseline) is < 1. A ratio whose CI straddles 1 is a NULL result
(no reduction demonstrated) — a valid finding. The bootstrap is seeded for reproducibility.
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def summarize(xs: Sequence[float]) -> dict:
    """Distribution summary of one cell's reps. Empty -> all-None (declared, never faked)."""
    n = len(xs)
    if n == 0:
        return {"n": 0, "min": None, "max": None, "mean": None, "stdev": None,
                "cv": None, "mad": None, "p50": None, "p95": None, "p99": None, "variance": None}
    s = sorted(xs)
    mean = sum(xs) / n
    # sample variance/stdev (n-1); n==1 -> 0.0 dispersion (declared, not undefined).
    var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    stdev = math.sqrt(var)
    med = _percentile(s, 50)
    mad = _median([abs(x - med) for x in xs])
    return {
        "n": n,
        "min": float(s[0]),
        "max": float(s[-1]),
        "mean": float(mean),
        "stdev": float(stdev),
        "cv": float(stdev / mean) if mean != 0 else None,
        "mad": float(mad),
        "p50": float(med),
        "p95": float(_percentile(s, 95)),
        "p99": float(_percentile(s, 99)),   # plan §4b: p95/p99 both reported
        "variance": float(var),
    }


def _median(xs: Sequence[float]) -> float:
    return _percentile(sorted(xs), 50)


def _percentile(sorted_xs: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (numpy 'linear' default) over a pre-sorted sequence."""
    if not sorted_xs:
        raise ValueError("percentile of empty sequence")
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    rank = (p / 100.0) * (len(sorted_xs) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_xs[lo])
    frac = rank - lo
    return float(sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac)


def _dispersion(xs: Sequence[float], measure: str) -> float:
    d = summarize(xs)
    if measure == "stdev":
        return d["stdev"]
    if measure == "variance":
        return d["variance"]
    if measure == "mad":
        return d["mad"]
    if measure == "cv":
        return d["cv"] if d["cv"] is not None else float("inf")
    raise ValueError(f"unknown dispersion measure {measure!r}")


def dispersion_ratio(candidate: Sequence[float], baseline: Sequence[float],
                     measure: str = "stdev") -> float:
    """candidate_dispersion / baseline_dispersion (< 1 means the candidate is tighter)."""
    b = _dispersion(baseline, measure)
    if b == 0:
        return float("inf") if _dispersion(candidate, measure) > 0 else 1.0
    return _dispersion(candidate, measure) / b


def bootstrap_ci_ratio(candidate: Sequence[float], baseline: Sequence[float],
                       measure: str = "stdev", n_boot: int = 10000,
                       conf: float = 0.95, seed: int = 20260715) -> dict:
    """Two-sided `conf` bootstrap CI of the dispersion ratio (candidate/baseline).

    Each iteration resamples BOTH cells independently with replacement and recomputes the
    ratio; the CI is the [ (1-conf)/2 , 1-(1-conf)/2 ] percentile band of that distribution.
    Returns point estimate, lo/hi bounds, and the measure — seeded for reproducibility.
    """
    if len(candidate) < 2 or len(baseline) < 2:
        raise ValueError("bootstrap needs >=2 reps per cell")
    rng = random.Random(seed)
    nc, nb = len(candidate), len(baseline)
    ratios = []
    for _ in range(n_boot):
        rc = [candidate[rng.randrange(nc)] for _ in range(nc)]
        rb = [baseline[rng.randrange(nb)] for _ in range(nb)]
        db = _dispersion(rb, measure)
        if db == 0:
            continue  # degenerate resample; skip (rare, both-identical draws)
        ratios.append(_dispersion(rc, measure) / db)
    ratios.sort()
    lo_p = (1.0 - conf) / 2.0 * 100.0
    hi_p = (1.0 - (1.0 - conf) / 2.0) * 100.0
    return {
        "measure": measure,
        "point": dispersion_ratio(candidate, baseline, measure),
        "ci_lo": _percentile(ratios, lo_p),
        "ci_hi": _percentile(ratios, hi_p),
        "conf": conf,
        "n_boot": len(ratios),
    }


def claim_variance_reduced(candidate: Sequence[float], baseline: Sequence[float],
                           measure: str = "stdev", n_boot: int = 10000,
                           conf: float = 0.95, seed: int = 20260715) -> dict:
    """THE pre-declared rule: reduced ONLY IF the upper 95% CI bound of the ratio < 1.

    Returns the CI plus `reduced` (bool) and a `verdict` string. A CI straddling 1 -> NULL.
    """
    ci = bootstrap_ci_ratio(candidate, baseline, measure, n_boot, conf, seed)
    reduced = ci["ci_hi"] < 1.0
    if reduced:
        verdict = "VARIANCE-REDUCED (upper 95% CI < 1)"
    elif ci["ci_lo"] > 1.0:
        verdict = "VARIANCE-INCREASED (lower 95% CI > 1)"
    else:
        verdict = "NULL (95% CI straddles 1 — no reduction demonstrated)"
    ci["reduced"] = reduced
    ci["verdict"] = verdict
    return ci


# --- F2: MINIMUM DETECTABLE EFFECT (the NULL's sensitivity) -----------------------------------
# The pre-declared rule fires only when the UPPER 95% bootstrap-CI bound of the dispersion ratio
# falls below 1. At small n that upper bound is wide, so only a LARGE true tightening is detectable.
# These helpers make the packet SELF-REPORT that sensitivity instead of leaving the NULL bare: a
# NULL means "no reduction DETECTED at this power", not "no reduction exists". Both review lanes'
# power analyses (Opus ~78% power at true stdev-ratio 0.5; Codex ~80% at true 0.4) are reproduced
# by this same Monte-Carlo, keeping the reported MDE in the concordant 0.4-0.5 band.

def power_of_ratio(baseline: Sequence[float], true_ratio: float, n: int | None = None,
                   n_sims: int = 200, n_boot: int = 300, measure: str = "stdev",
                   seed: int = 20260715) -> float:
    """Monte-Carlo power of the pre-declared claim rule at a given TRUE dispersion ratio.

    Models load times as Normal(mu, sigma) fit to `baseline`; the candidate has the same mu and
    sigma * true_ratio. Draws n reps for each arm, runs the claim rule, and returns the fraction of
    simulated experiments in which it FIRES (upper 95% CI < 1). Seeded for reproducibility.
    """
    d = summarize(baseline)
    if d["n"] < 2 or d["stdev"] == 0:
        raise ValueError("power_of_ratio needs a baseline with >=2 reps and nonzero stdev")
    mu, sigma = d["mean"], d["stdev"]
    nn = n if n is not None else d["n"]
    rng = random.Random(seed)
    fired = 0
    for _ in range(n_sims):
        base = [rng.gauss(mu, sigma) for _ in range(nn)]
        cand = [rng.gauss(mu, sigma * true_ratio) for _ in range(nn)]
        # a fresh inner seed per sim so the bootstrap is not identical across sims
        res = claim_variance_reduced(cand, base, measure, n_boot=n_boot, seed=rng.randrange(1 << 30))
        if res["reduced"]:
            fired += 1
    return fired / n_sims


def mde_stdev_ratio(baseline: Sequence[float], target_power: float = 0.80, n: int | None = None,
                    grid: Sequence[float] | None = None, n_sims: int = 200, n_boot: int = 300,
                    measure: str = "stdev", seed: int = 20260715) -> dict:
    """Minimum Detectable Effect: the LARGEST true dispersion ratio (closest to 1) still detected
    with >= target_power. Coarse grid search (power rises as the ratio falls). Returns the MDE
    ratio, the per-grid power curve, and the target — or mde=None if nothing on the grid reaches it.
    """
    if grid is None:
        grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
    curve = []
    mde = None
    for r in grid:
        p = power_of_ratio(baseline, r, n=n, n_sims=n_sims, n_boot=n_boot, measure=measure, seed=seed)
        curve.append({"true_ratio": r, "power": p})
        if p >= target_power:
            mde = r if (mde is None or r > mde) else mde   # largest detectable ratio
    return {
        "measure": measure,
        "target_power": target_power,
        "n": n if n is not None else summarize(baseline)["n"],
        "mde_stdev_ratio": mde,
        "power_curve": curve,
        "note": "MDE = largest true stdev-ratio still detected at >= target_power under the "
                "pre-declared upper-95%-CI<1 rule. A NULL result means no reduction was DETECTED "
                "at this sensitivity, NOT that none exists.",
    }
