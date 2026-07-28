"""Unit tests for todo-2-3b load-time stats + the pre-declared variance claim rule.

These are the gate-covered tests for the A/B harness's analysis layer (the harness itself
runs OUTSIDE the gate as an evidence run). They pin the claim rule so a NULL result cannot be
silently converted into a "variance reduced" claim (lesson-57 fail-closed, at the stats layer).
"""
from __future__ import annotations

import math

import pytest

import todo_2_3b_stats as S


def test_summarize_known_values():
    d = S.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert d["n"] == 5
    assert d["min"] == 1.0 and d["max"] == 5.0
    assert d["mean"] == pytest.approx(3.0)
    assert d["p50"] == pytest.approx(3.0)
    # sample stdev of 1..5 == sqrt(2.5)
    assert d["stdev"] == pytest.approx(math.sqrt(2.5))
    assert d["variance"] == pytest.approx(2.5)
    # MAD: |x-3| = [2,1,0,1,2] -> median 1
    assert d["mad"] == pytest.approx(1.0)
    assert d["cv"] == pytest.approx(math.sqrt(2.5) / 3.0)


def test_summarize_empty_is_declared_none_not_crash():
    d = S.summarize([])
    assert d["n"] == 0 and d["mean"] is None and d["stdev"] is None


def test_summarize_single_rep_zero_dispersion():
    d = S.summarize([7.0])
    assert d["n"] == 1 and d["stdev"] == 0.0 and d["variance"] == 0.0 and d["mad"] == 0.0


def test_percentile_p95_interpolates():
    xs = sorted([float(i) for i in range(1, 101)])  # 1..100
    # linear-interp p95 of 1..100 == 95.05
    assert S._percentile(xs, 95) == pytest.approx(95.05)


def test_dispersion_ratio_tighter_is_below_one():
    baseline = [10.0, 20.0, 30.0, 40.0]       # wide
    candidate = [24.0, 25.0, 26.0, 25.0]      # tight
    r = S.dispersion_ratio(candidate, baseline, "stdev")
    assert r < 1.0


def test_claim_reduced_when_clearly_tighter():
    # candidate dispersion an order of magnitude below baseline -> upper CI must fall below 1.
    baseline = [10.0, 30.0, 5.0, 45.0, 12.0, 38.0, 8.0]
    candidate = [25.0, 25.1, 24.9, 25.05, 24.95, 25.02, 24.98]
    res = S.claim_variance_reduced(candidate, baseline, "stdev", n_boot=3000)
    assert res["reduced"] is True
    assert res["ci_hi"] < 1.0
    assert "VARIANCE-REDUCED" in res["verdict"]


def test_claim_null_when_indistinguishable():
    # two samples from the same-shaped distribution -> CI straddles 1 -> NULL, NOT reduced.
    baseline = [20.0, 22.0, 19.0, 21.0, 20.5, 21.5, 19.5, 20.2]
    candidate = [20.1, 21.9, 19.1, 21.1, 20.4, 21.4, 19.6, 20.3]
    res = S.claim_variance_reduced(candidate, baseline, "stdev", n_boot=3000)
    assert res["reduced"] is False
    assert res["ci_lo"] <= 1.0 <= res["ci_hi"]
    assert "NULL" in res["verdict"]


def test_claim_increase_detected():
    baseline = [25.0, 25.1, 24.9, 25.05, 24.95, 25.02, 24.98]
    candidate = [10.0, 30.0, 5.0, 45.0, 12.0, 38.0, 8.0]
    res = S.claim_variance_reduced(candidate, baseline, "stdev", n_boot=3000)
    assert res["reduced"] is False
    assert res["ci_lo"] > 1.0
    assert "VARIANCE-INCREASED" in res["verdict"]


def test_bootstrap_is_reproducible_under_seed():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    b = [2.0, 4.0, 1.0, 8.0, 3.0, 6.0, 5.0]
    r1 = S.bootstrap_ci_ratio(a, b, "stdev", n_boot=2000, seed=42)
    r2 = S.bootstrap_ci_ratio(a, b, "stdev", n_boot=2000, seed=42)
    assert r1["ci_lo"] == r2["ci_lo"] and r1["ci_hi"] == r2["ci_hi"]


def test_bootstrap_requires_two_reps():
    with pytest.raises(ValueError):
        S.bootstrap_ci_ratio([1.0], [1.0, 2.0], "stdev")


def test_summarize_reports_p99():
    xs = sorted([float(i) for i in range(1, 101)])  # 1..100
    d = S.summarize(xs)
    # linear-interp p99 of 1..100 == 99.01; and p99 >= p95 always.
    assert d["p99"] == pytest.approx(99.01)
    assert d["p99"] >= d["p95"]


def test_summarize_empty_p99_is_none():
    assert S.summarize([])["p99"] is None


# --- F2: MDE / power self-report ---
def test_power_rises_as_candidate_tightens():
    # A tighter candidate (smaller true ratio) must be MORE detectable than a near-null one.
    base = [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.4]
    p_tight = S.power_of_ratio(base, 0.30, n_sims=60, n_boot=200)
    p_null = S.power_of_ratio(base, 0.95, n_sims=60, n_boot=200)
    assert 0.0 <= p_null <= 1.0 and 0.0 <= p_tight <= 1.0
    assert p_tight > p_null


def test_mde_is_in_unit_interval_and_concordant_band():
    base = [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.4]
    res = S.mde_stdev_ratio(base, target_power=0.80, n_sims=60, n_boot=200)
    assert res["mde_stdev_ratio"] is None or 0.0 < res["mde_stdev_ratio"] < 1.0
    # the power curve must be monotone-ish: the tightest grid point is the most powerful.
    curve = res["power_curve"]
    assert curve[0]["power"] >= curve[-1]["power"]


def test_power_requires_nonzero_baseline_dispersion():
    with pytest.raises(ValueError):
        S.power_of_ratio([5.0, 5.0, 5.0], 0.5, n_sims=10, n_boot=50)
