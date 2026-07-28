"""T21 — the derive_t21 fixture-proof. Proves the decomposition ALGEBRA on synthetic points built
from KNOWN ground-truth taxes, BEFORE any real measurement touches it:

  * clean fixture  → every C-free route + both C estimates + the LS solution + the two-level
    K_ggml estimate recover the injected truth within tolerance;
  * poisoned (non-additive) fixture → the independent C estimates DISAGREE and the LS residuals
    are non-zero — surfaced, never swallowed;
  * wrong-algebra calibration (lesson-7) → a sign-flipped route does NOT recover the truth, so the
    recovery assertions have real teeth (they would catch a broken formula).

`derive_t21` lives under tests/integration/ (the PN-8 gate invokes it with stock python3); this
pytest imports it by path so the uv suite (ci.sh stage-6) collects the proof.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "derive_t21", _REPO / "tests" / "integration" / "derive_t21.py")
derive_t21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(derive_t21)


# ground-truth taxes (ms/tok). C is NEGATIVE by design (C = H − K_ggml(2L)).
TRUTH = dict(P0=47.4, C=-1.5, IPC=0.5, PY=3.0, K_torch=12.0, K_cpp=4.0,
             WIRE=2.0, PYe=3.4, eps=0.05, K_ggml=1.5, H=0.01)


def _build_points(truth, *, non_additive=0.0):
    """Assemble per-point per_token_ms + rtt_mean_ms from the component model. `non_additive` adds a
    residual to Δ(P4) only (breaks additivity → the C estimates must disagree by that amount)."""
    t = truth
    comp = {
        "P2":  t["C"] + t["IPC"],
        "P1":  t["C"] + t["IPC"] + t["PY"],
        "M1r": t["C"] + t["IPC"] + t["PY"] + t["K_torch"],
        "P4":  t["C"] + t["IPC"] + t["K_cpp"] + non_additive,
        "P5":  t["C"] + t["eps"] + t["K_cpp"],
        "P7":  t["C"] + t["IPC"] + t["WIRE"],
        "P6":  t["C"] + t["eps"] + t["PYe"],
        "P3":  t["C"] + t["eps"] + t["PYe"] + t["K_torch"],
        "P2i": t["C"] + t["eps"],
    }
    points = {"P0": {"per_token_ms": t["P0"]}}
    for name, d in comp.items():
        # two-level ground truth: I_outside = 0 ⇒ rtt_mean = (K_ggml + Δ − H) / 2.
        rtt = (t["K_ggml"] + d - t["H"]) / 2.0
        points[name] = {"per_token_ms": t["P0"] + d, "rtt_mean_ms": rtt}
    return points


def test_cfree_routes_recover_truth():
    s = derive_t21.solve(_build_points(TRUTH), epsilon=TRUTH["eps"], H=TRUTH["H"])
    cf = s["cfree_routes"]
    assert cf["PY"] == pytest.approx(TRUTH["PY"], abs=1e-9)
    assert cf["K_torch"] == pytest.approx(TRUTH["K_torch"], abs=1e-9)
    assert cf["K_cpp"] == pytest.approx(TRUTH["K_cpp"], abs=1e-9)
    assert cf["WIRE"] == pytest.approx(TRUTH["WIRE"], abs=1e-9)
    # in-process variants recover the same primitives
    assert cf["K_torch_inproc"] == pytest.approx(TRUTH["K_torch"], abs=1e-9)
    assert cf["K_cpp_inproc"] == pytest.approx(TRUTH["K_cpp"], abs=1e-9)


def test_c_estimates_agree_and_recover_C():
    s = derive_t21.solve(_build_points(TRUTH), epsilon=TRUTH["eps"], H=TRUTH["H"])
    ce = s["c_estimates"]
    assert ce["C_via_P4check"] == pytest.approx(TRUTH["C"], abs=1e-9)
    assert ce["C_via_P2i"] == pytest.approx(TRUTH["C"], abs=1e-9)
    assert s["c_estimate_spread"] == pytest.approx(0.0, abs=1e-9), "clean fixture: C estimates agree"


def test_ls_recovers_all_primitives_zero_residual():
    s = derive_t21.solve(_build_points(TRUTH), epsilon=TRUTH["eps"], H=TRUTH["H"])
    sol = s["ls"]["solution"]
    for k in ("C", "IPC", "PY", "K_torch", "K_cpp", "WIRE", "PYe"):
        assert sol[k] == pytest.approx(TRUTH[k], abs=1e-6), f"LS did not recover {k}"
    assert max(abs(r) for r in s["ls"]["per_equation_residual"].values()) < 1e-6, \
        "clean (additive) fixture must have ~zero LS residuals"


def test_two_level_recovers_K_ggml():
    s = derive_t21.solve(_build_points(TRUTH), epsilon=TRUTH["eps"], H=TRUTH["H"])
    tl = s["two_level_K_ggml_estimates"]
    for p, v in tl.items():
        assert v == pytest.approx(TRUTH["K_ggml"], abs=1e-6), f"two-level {p} != K_ggml truth"
    assert s["two_level_spread"] == pytest.approx(0.0, abs=1e-6)
    # and the verdict's implied K_ggml ≈ −C agrees with the two-level route
    v = derive_t21.kernel_verdict(s)
    assert v["K_ggml_2L_ms_via_negC"] == pytest.approx(TRUTH["K_ggml"], abs=1e-6)
    assert v["K_ggml_2L_ms_via_two_level"] == pytest.approx(TRUTH["K_ggml"], abs=1e-6)


def test_poisoned_fixture_surfaces_disagreement():
    """A non-additive interaction on Δ(P4) must make the independent C estimates DISAGREE (by the
    injected amount) and drive the LS residuals non-zero — surfaced, never averaged away."""
    poison = 0.8
    clean = derive_t21.solve(_build_points(TRUTH), epsilon=TRUTH["eps"], H=TRUTH["H"])
    s = derive_t21.solve(_build_points(TRUTH, non_additive=poison), epsilon=TRUTH["eps"], H=TRUTH["H"])
    ce = s["c_estimates"]
    # C_via_P4check absorbs the poison (Δ(P4) larger ⇒ C estimate smaller by `poison`); C_via_P2i
    # is untouched → they disagree by exactly `poison` (clean fixture agrees, spread 0).
    assert abs(ce["C_via_P4check"] - ce["C_via_P2i"]) == pytest.approx(poison, abs=1e-9)
    assert s["c_estimate_spread"] == pytest.approx(poison, abs=1e-9)
    assert clean["c_estimate_spread"] == pytest.approx(0.0, abs=1e-9)
    # the additivity residual (itself a C-measurement, so it carries −C−ε even when additive)
    # SHIFTS by exactly `poison` relative to the clean fixture — localizing the break to P4.
    assert (s["additivity_residuals"]["P4_check"]
            - clean["additivity_residuals"]["P4_check"]) == pytest.approx(poison, abs=1e-9)
    # the over-determined LS can no longer fit every equation exactly
    assert max(abs(r) for r in s["ls"]["per_equation_residual"].values()) > 1e-3, \
        "poisoned fixture must yield NON-zero LS residuals (non-additivity is real, not swallowed)"
    assert max(abs(r) for r in clean["ls"]["per_equation_residual"].values()) < 1e-6


def test_wrong_algebra_does_not_recover():
    """Calibration (lesson-7): the recovery assertions are non-vacuous. A sign-flipped PY route
    (Δ(P2)−Δ(P1) instead of Δ(P1)−Δ(P2)) yields −PY, which the truth check would REJECT."""
    pts = _build_points(TRUTH)
    d = {p: pts[p]["per_token_ms"] - pts["P0"]["per_token_ms"] for p in pts if p != "P0"}
    py_correct = d["P1"] - d["P2"]
    py_wrong = d["P2"] - d["P1"]
    assert py_correct == pytest.approx(TRUTH["PY"], abs=1e-9)
    assert py_wrong != pytest.approx(TRUTH["PY"], abs=1e-6)   # the wrong formula is CAUGHT
    assert py_wrong == pytest.approx(-TRUTH["PY"], abs=1e-9)


def test_no_data_path_is_graceful():
    """solve() requires P0; load_points on an absent dir returns empty; main-path callers degrade
    to a declared no-data status rather than crashing (PN-8 gate must run on an empty evidence tree)."""
    assert derive_t21.load_points("/nonexistent/t21/dev") == {}
    with pytest.raises(ValueError):
        derive_t21.solve({"P2": {"per_token_ms": 46.4}})   # no P0
