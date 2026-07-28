"""PN-6 / lesson-20 guard-liveness ledger for the two-reference comparator (amendment §A1.3).

compare_oracle.py is the tool the ship gates trust; before trusting it we prove it FAIL-ABLE
and its envelope classifier LIVE:

  * MATCH → CLEAN-GREEN (gate exit 0); a single MUTATED token → DIVERGENT + first_div dump +
    gate exit 1 (the fail-able-harness proof, FF47-E2 precedent).
  * in-envelope classification is provable from the REAL committed probe data (the five
    stock-vs-stock near-tie runner-up flips, margins 0.023–0.104 — all rank 1, all "in").
  * out-of-envelope classification is provable from a DOCTORED margin/rank fixture (rank ≥ 2,
    absent, or margin > the 0.30 ceiling — RAISED from 0.25 by D-091 (envelope ceiling raised),
    2026-07-05 disposition).
  * Reference-B reconstruction from committed probe evidence round-trips to the probe's own
    committed sha (hash_table.txt) — no evidence file is rewritten.

Primary sources: the real oracle (tests/reference/oracle) and probe evidence
(tests/evidence/t12-pass1/probe). lesson-17: claims verified against the state they describe.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE = REPO_ROOT / "tests" / "reference" / "oracle"
PROBE = REPO_ROOT / "tests" / "evidence" / "t12-pass1" / "probe"
SUPPLEMENT = REPO_ROOT / "tests" / "evidence" / "t12-pass1" / "probe-supplement"
PROMPTS = REPO_ROOT / "tests" / "reference" / "prompt-set" / "prompts.yaml"

_spec = importlib.util.spec_from_file_location(
    "compare_oracle", REPO_ROOT / "tests" / "integration" / "compare_oracle.py")
co = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(co)

PROBE_DIVERGENT = ["p1-basic", "p2-medium", "p4-longdecode", "p5-code", "p8-bos"]
PROBE_MATCHED = ["p3-longprefill", "p6-multilingual", "p7-repeat"]


# --------------------------------------------------------------------- reconstruction fidelity

def _hash_table():
    rows = {}
    for line in (PROBE / "hash_table.txt").read_text().splitlines()[1:]:
        name, oracle, probe, verdict = line.split()
        rows[name] = {"oracle": oracle, "probe": probe, "verdict": verdict}
    return rows


@pytest.mark.parametrize("name", co.PROMPT_ORDER)
def test_reference_B_reconstructs_committed_probe_sha(name):
    """Reference B (reconstructed from probe evidence, never rewritten) hashes to the probe's
    own committed 12-char sha in hash_table.txt — for BOTH divergent (top5 tok reconstruction)
    and matched (oracle-stream fallback) prompts."""
    ids, _, _ = co.load_reference_B(str(PROBE), str(ORACLE), name)
    got = co.sha_ids(ids)[:12]
    assert got == _hash_table()[name]["probe"], name


@pytest.mark.parametrize("name", co.PROMPT_ORDER)
def test_reference_A_sha_matches_committed(name):
    ids, _, _ = co.load_reference_A(str(ORACLE), name)
    committed = (ORACLE / name / "tokens.sha256").read_text().split()[0]
    assert co.sha_ids(ids) == committed == co.sha_file(str(ORACLE / name / "tokens.txt"))


# ------------------------------------------------------------- ingest founding-entry / envelope IN

def test_ingest_probe_founding_entries(tmp_path):
    """The founding stddev datapoints: 8 lines, exactly 5 divergent, and every divergence is
    the near-tie runner-up-flip signature — rank 1, margin in the observed band, envelope 'in'
    (the in-envelope liveness row, provable from REAL probe data)."""
    acc = tmp_path / "divergence-metrics.jsonl"
    rc = co.main(["ingest-probe", "--oracle", str(ORACLE), "--probe", str(PROBE),
                  "--prompts", str(PROMPTS), "--accumulator", str(acc)])
    assert rc == 0
    lines = [json.loads(l) for l in acc.read_text().splitlines()]
    assert len(lines) == 8
    divergent = [l for l in lines if not l["metrics"]["match"]]
    assert sorted(l["prompt"] for l in divergent) == sorted(PROBE_DIVERGENT)
    for l in divergent:
        fd = l["metrics"]["first_div"]
        assert fd["dist_pick_ref_rank"] == 1, l["prompt"]          # oracle runner-up flip
        assert 0.0 < fd["ref_top1_margin"] < 0.25, l["prompt"]     # near-tie, in-envelope band
        assert l["metrics"]["envelope"] == "in", l["prompt"]
        assert l["comparison"] == "A-canary"
        assert l["host_cpu"] == co.DEV_CPU and l["ref_host_cpu"] == co.STRIX_CPU
    for l in lines:
        if l["metrics"]["match"]:
            assert l["metrics"]["envelope"] == "n/a"


def test_agree_region_delta_present_for_divergent_prompts(tmp_path):
    """The drift-accumulation column exists where both sides committed top5 (divergent prompts:
    probe top5 committed) — the column the stddev dataset most needs is actually populated."""
    ids_b, top_b, _ = co.load_reference_B(str(PROBE), str(ORACLE), "p4-longdecode")
    ids_a, top_a, _ = co.load_reference_A(str(ORACLE), "p4-longdecode")
    m = co.compute_metrics(ids_b, top_b, ids_a, top_a, "logprob", "logprob")
    assert m["agree_region"] is not None
    assert m["agree_region"]["logprob_delta_n"] > 0
    assert m["agree_region"]["logprob_delta_max"] >= 0.0
    # margin_delta is the field-safe drift column — present here too
    assert m["agree_region"]["margin_delta_n"] > 0


def test_agree_region_cross_field_nulls_logprob_delta():
    """Real-data finding (gate 2.1): ff-head captures LOGITS, references capture LOGPROBS —
    absolute chosen-token deltas across fields are meaningless (softmax normalizer unknowable
    from a top-5). Cross-field comparisons must NULL logprob_delta (with a note) and still
    populate the field-safe margin_delta (gaps == gaps, D-074 (oracle comparison semantics) point 5)."""
    ids_b, top_b, _ = co.load_reference_B(str(PROBE), str(ORACLE), "p4-longdecode")
    ids_a, top_a, _ = co.load_reference_A(str(ORACLE), "p4-longdecode")
    m = co.compute_metrics(ids_b, top_b, ids_a, top_a, "logit", "logprob")  # doctored field
    ar = m["agree_region"]
    assert ar is not None
    assert "logprob_delta_mean" not in ar and "logprob_delta_max" not in ar
    assert "cross-field" in ar["logprob_delta_note"]
    assert ar["margin_delta_n"] > 0


# --------------------------- supplement (D-082 (supplemental same-box top-5 capture), 2026-07-05)

@pytest.mark.skipif(not SUPPLEMENT.exists(), reason="supplement not captured (run capture_supplement.sh)")
@pytest.mark.parametrize("name", co.PROMPT_ORDER)
def test_supplement_streams_round_trip_committed_sha(name):
    """The authorized supplemental same-box capture is a FAITHFUL Reference B: every one of its
    8 token streams round-trips to the committed probe/oracle sha (matched == oracle, divergent
    == probe). Probe evidence is never rewritten — the supplement is additive."""
    sup_ids = co.read_ids_file(str(SUPPLEMENT / name / "tokens.txt"))
    got = co.sha_ids(sup_ids)
    probe_top = PROBE / f"{name}.probe-top5.jsonl"
    if probe_top.exists():                                        # divergent prompt -> probe
        recs = co.read_top5_jsonl(str(probe_top))
        want = co.sha_ids([recs[i]["tok"] for i in sorted(recs)])
    else:                                                         # matched prompt -> oracle
        want = (ORACLE / name / "tokens.sha256").read_text().split()[0]
    assert got == want, name


@pytest.mark.skipif(not SUPPLEMENT.exists(), reason="supplement not captured")
def test_p6_B_reclassifies_from_supplement_margins():
    """p6-multilingual is a probe-MATCHED prompt: without the supplement Reference B had no
    top-5 at the divergence (margin_unknowable → conservative OUT). WITH the supplement the
    distance is computable (0.089 ≤ 0.25) → IN-ENVELOPE, no artifact-out remains."""
    run = REPO_ROOT / "tests" / "evidence" / "t12-pass1" / "gate-2.1" / "run" / "p6-multilingual"
    dist_ids = co.read_ids_file(str(run / "tokens.txt"))
    dist_top5 = co.read_top5_jsonl(str(run / "top5.jsonl"))
    # WITHOUT supplement: conservative out, flagged unknowable
    rb, tb, fb = co.load_reference_B(str(PROBE), str(ORACLE), "p6-multilingual")
    m0 = co.compute_metrics(dist_ids, dist_top5, rb, tb, "logit", fb)
    assert m0["envelope"] == "out" and m0["first_div"]["margin_unknowable"] is True
    # WITH supplement: distance computable, in-envelope
    rb, tb, fb = co.load_reference_B(str(PROBE), str(ORACLE), "p6-multilingual", str(SUPPLEMENT))
    m1 = co.compute_metrics(dist_ids, dist_top5, rb, tb, "logit", fb)
    assert m1["first_div"]["pos"] == 33
    assert 0.08 < m1["first_div"]["dist_pick_ref_distance"] < 0.10
    assert m1["envelope"] == "in"


def test_first_div_margin_unknowable_flagged():
    """When the reference committed no top-5 at the divergence (Reference B on a probe-MATCHED
    prompt), the conservative 'out' must carry margin_unknowable=true so adjudication can
    distinguish the framework artifact from a substantive confident disagreement."""
    ref_ids = [10, 20, 30]
    dist_ids = [10, 99, 30]
    m = co.compute_metrics(dist_ids, {}, ref_ids, {}, "logit", "logprob")
    assert m["envelope"] == "out"                       # conservative, ratified-safe
    assert m["first_div"]["margin_unknowable"] is True  # ...but flagged as artifact-out


# ------------------------------------------- envelope: DISTANCE rule (adjudication 2026-07-05)
# in := distributed pick within 0.30 logprob of the reference top-1 — RANK IRRELEVANT;
# out := distance > 0.30, absent from ref top-5, or distance unknowable (no ref top-5).
# (ceiling RAISED 0.25 -> 0.30 by D-091 (envelope ceiling raised), 2026-07-05 disposition.)

def test_envelope_out_absent_pick():
    """Absent from the reference top-5 → out, whatever the (unknowable) distance."""
    assert co.classify_envelope({"dist_pick_ref_rank": "absent",
                                 "dist_pick_ref_distance": None}) == "out"


def test_envelope_out_distance_over_ceiling():
    """A runner-up (rank 1) flip whose distance sits > 0.30 below the top-1 is OUT — the rank
    no longer rescues it (this is still the p4-A canary shape: rank 1, distance 0.403 > 0.30)."""
    assert co.classify_envelope({"dist_pick_ref_rank": 1,
                                 "dist_pick_ref_distance": 0.35}) == "out"


def test_envelope_030_knob_liveness_28_in_35_out():
    """CAN-FAIL / liveness proof of the D-091 (envelope ceiling raised) knob (lesson-20): a flip at distance 0.28
    now classifies IN (it was OUT under the old 0.25 ceiling — the raise is what moved it), and a
    flip at distance 0.35 classifies OUT. The classifier is live at the new boundary in both
    directions, so a real out-of-envelope divergence still halts."""
    assert co.classify_envelope({"dist_pick_ref_rank": 1, "dist_pick_ref_distance": 0.28}) == "in"
    assert co.classify_envelope({"dist_pick_ref_rank": 1, "dist_pick_ref_distance": 0.35}) == "out"
    # the very datum the disposition turns on: gate-2.1 p1-B distance 0.293 is now IN (was OUT).
    assert co.classify_envelope({"dist_pick_ref_rank": 1, "dist_pick_ref_distance": 0.293}) == "in"
    # and the pre-raise ceiling is proven to have been the flip point (0.28 > 0.25).
    assert 0.25 < 0.28 <= co.ENVELOPE_MARGIN_CEILING == 0.30


def test_envelope_in_rank2_inside_cluster():
    """The REFINEMENT the adjudication turns on: a rank-2 pick inside a near-tie cluster
    spanning ≤ 0.30 is IN-ENVELOPE (the old rank≥2 rule wrongly forced it out — p4-B,
    distance 0.145)."""
    assert co.classify_envelope({"dist_pick_ref_rank": 2,
                                 "dist_pick_ref_distance": 0.145}) == "in"


def test_envelope_in_boundary_and_na():
    assert co.classify_envelope({"dist_pick_ref_rank": 3,
                                 "dist_pick_ref_distance": 0.30}) == "in"   # boundary, any rank
    assert co.classify_envelope({"dist_pick_ref_rank": 1,
                                 "dist_pick_ref_distance": None}) == "out"  # unknowable → out
    assert co.classify_envelope(None) == "n/a"


def test_p4_B_reclassifies_in_envelope_from_real_data():
    """End-to-end on the REAL gate-2.1 p4 run + real Reference-B probe top-5: the distance rule
    reclassifies p4-B from OUT (rank-2, old rule) to IN (distance 0.145 ≤ 0.25). This is the
    concrete divergence the human adjudicated as accepted numerics fuzz."""
    run = REPO_ROOT / "tests" / "evidence" / "t12-pass1" / "gate-2.1" / "run" / "p4-longdecode"
    dist_ids = co.read_ids_file(str(run / "tokens.txt"))
    dist_top5 = co.read_top5_jsonl(str(run / "top5.jsonl"))
    ref_ids, ref_top5, ref_field = co.load_reference_B(str(PROBE), str(ORACLE), "p4-longdecode")
    m = co.compute_metrics(dist_ids, dist_top5, ref_ids, ref_top5, "logit", ref_field)
    fd = m["first_div"]
    assert fd["pos"] == 47 and fd["dist_tok"] == 7785
    assert fd["dist_pick_ref_rank"] == 2                           # still a rank-2 pick
    assert 0.14 < fd["dist_pick_ref_distance"] < 0.15             # inside the cluster
    assert m["envelope"] == "in"                                  # ...now IN-ENVELOPE


def test_compute_metrics_out_of_envelope_end_to_end():
    """A DOCTORED comparison where the run picks a token absent from the reference top-5 at a
    CONFIDENT reference position → out-of-envelope, the halt trigger."""
    ref_ids = [10, 20, 30]
    dist_ids = [10, 999, 30]  # flip at pos 1 to a token not in the ref top-5
    ref_top5 = {0: {"i": 0, "tok": 10, "top": [{"id": 10, "logprob": -0.1}, {"id": 11, "logprob": -3.0}]},
                1: {"i": 1, "tok": 20, "top": [{"id": 20, "logprob": -0.2}, {"id": 21, "logprob": -2.0}]}}
    dist_top5 = {1: {"i": 1, "tok": 999, "top": [{"id": 999, "logit": 5.0}, {"id": 20, "logit": 4.0}]}}
    m = co.compute_metrics(dist_ids, dist_top5, ref_ids, ref_top5, "logit", "logprob")
    assert m["match"] is False
    assert m["first_div"]["pos"] == 1
    assert m["first_div"]["dist_pick_ref_rank"] == "absent"
    assert m["first_div"]["dist_pick_ref_distance"] is None
    assert m["envelope"] == "out"


# --------------------------------- reference-aware verdicts / canary REPORT-ONLY (lesson-22)

# -------- D-092 (reference-role-by-worker-locality): worker-locality-aware halt authority
# HALT iff (Reference-B DISTANCE-out AND same-CPU gate) OR (pick ABSENT from ref top-5, either
# ref, any gate); else report-only. Canary never halts on distance (D-081 (canary report-only));
# the absent-from-top5 backstop applies to both references. (human disposition 2026-07-05; the
# 0.0014-dev vs 0.328-the-reference-workstation same-prompt evidence — a remote Reference-B near-tie is cross-CPU
# fuzz, not seam.)

_MATCH = {"match": True, "envelope": "n/a"}
_IN = {"match": False, "envelope": "in"}
_OUT_DISTANCE = {"match": False, "envelope": "out",
                 "first_div": {"dist_pick_ref_rank": 1, "dist_pick_ref_distance": 0.35}}
_OUT_ABSENT = {"match": False, "envelope": "out",
               "first_div": {"dist_pick_ref_rank": "absent", "dist_pick_ref_distance": None}}


def test_out_reason_axis():
    """`_out_reason` names WHY a divergence is out — the axis the D-092 (reference-role-by-worker-locality)
    halt rule turns on."""
    assert co._out_reason(_MATCH) is None
    assert co._out_reason(_IN) is None
    assert co._out_reason(_OUT_DISTANCE) == "distance"
    assert co._out_reason(_OUT_ABSENT) == "absent"
    assert co._out_reason({"match": False, "envelope": "out",
                           "first_div": {"dist_pick_ref_rank": 1,
                                         "dist_pick_ref_distance": None}}) == "unknowable"


def test_verdict_matrix_full_space_with_locality():
    """The full D-092 (reference-role-by-worker-locality) verdict space: {Reference B,
    Reference A} × {same-cpu, remote} × {match,
    in-envelope, out-distance, out-absent}. MATCH / in-envelope are locality-independent."""
    for is_ref_b in (True, False):
        for same_cpu in (True, False):
            assert co._verdict(_MATCH, is_ref_b, same_cpu) == "MATCH"
            assert co._verdict(_IN, is_ref_b, same_cpu) == "DIVERGENT-IN-ENVELOPE-ESCALATED"
            # absent-from-top5 HALTS everywhere (backstop): either ref, either locality
            assert co._verdict(_OUT_ABSENT, is_ref_b, same_cpu) \
                == "DIVERGENT-OUT-OF-ENVELOPE-HALTED"
    # (iii) same-CPU Reference-B DISTANCE-out still HALTS (gate 2.1 keeps seam halt authority)
    assert co._verdict(_OUT_DISTANCE, True, True) == "DIVERGENT-OUT-OF-ENVELOPE-HALTED"
    # (i) remote Reference-B DISTANCE-out is REPORT-ONLY (gate 2.2 / 2.3 — cross-CPU fuzz)
    assert co._verdict(_OUT_DISTANCE, True, False) == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"
    # (iv) canary NEVER halts on distance — same-cpu or remote
    assert co._verdict(_OUT_DISTANCE, False, True) == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"
    assert co._verdict(_OUT_DISTANCE, False, False) == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"


def test_halts_four_canfail_proofs():
    """The four can-fail proofs the disposition demands, on `_halts` directly."""
    # (i) a remote-gate Reference-B distance-out → NO halt (report-only)
    assert co._halts(_OUT_DISTANCE, is_ref_b=True, same_cpu=False) is False
    # (ii) a remote-gate absent-from-top5 → HALT (backstop, either ref)
    assert co._halts(_OUT_ABSENT, is_ref_b=True, same_cpu=False) is True
    assert co._halts(_OUT_ABSENT, is_ref_b=False, same_cpu=False) is True
    # (iii) a same-CPU gate-2.1 Reference-B distance-out → still HALT
    assert co._halts(_OUT_DISTANCE, is_ref_b=True, same_cpu=True) is True
    # (iv) canary never halts on distance (same-cpu or remote)
    assert co._halts(_OUT_DISTANCE, is_ref_b=False, same_cpu=True) is False
    assert co._halts(_OUT_DISTANCE, is_ref_b=False, same_cpu=False) is False
    # match / in-envelope never halt
    assert co._halts(_MATCH, True, True) is False
    assert co._halts(_IN, True, True) is False


def test_gate_2_2_p2_locality_flips_halt_real_data(tmp_path):
    """END-TO-END on the REAL committed gate-2.2 p2-medium run (the datum the disposition turns
    on: Reference-B distance 0.328, dist pick 7071 present in the ref top-5 at rank 1 — a
    near-tie, NOT absent). The SAME run data HALTS under same-cpu and is REPORT-ONLY under
    remote — locality is the only thing that changed. This is exactly the gate-2.2 reclass."""
    run = REPO_ROOT / "tests" / "evidence" / "t13-pass2" / "gate-2.2" / "run"
    prompts = _synthetic_prompts_yaml(tmp_path, ["p2-medium"])
    # remote (the gate's true topology: the-reference-workstation worker) → NO halt, Reference-B REPORTED
    out_r = tmp_path / "remote.yaml"
    rc = co.main(["gate", "--run", str(run), "--oracle", str(ORACLE), "--probe", str(PROBE),
                  "--supplement", str(SUPPLEMENT), "--prompts", str(prompts),
                  "--out", str(out_r), "--gate", "2.2", "--worker-locality", "remote"])
    s = json.loads(out_r.read_text())
    assert rc == 1                                                    # divergent (never PASS)
    assert s["worker_locality"] == "remote"
    assert s["sequence_halt_triggered"] is False                     # remote distance-out ≠ halt
    b = s["results"]["p2-medium"]["comparisons"]["B-samebox"]
    assert b["verdict"] == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"
    assert b["out_reason"] == "distance"                             # near-tie, NOT absent
    assert b["halts_sequence"] is False
    fd = b["metrics"]["first_div"]
    assert fd["dist_tok"] == 7071 and fd["dist_pick_ref_rank"] == 1   # present in ref top-5
    assert 0.32 < fd["dist_pick_ref_distance"] < 0.33
    # same-cpu (counterfactual) → the SAME divergence HALTS (proves the flag is live, not inert)
    out_s = tmp_path / "samecpu.yaml"
    co.main(["gate", "--run", str(run), "--oracle", str(ORACLE), "--probe", str(PROBE),
             "--supplement", str(SUPPLEMENT), "--prompts", str(prompts),
             "--out", str(out_s), "--gate", "2.2", "--worker-locality", "same-cpu"])
    s2 = json.loads(out_s.read_text())
    assert s2["sequence_halt_triggered"] is True
    assert s2["results"]["p2-medium"]["comparisons"]["B-samebox"]["verdict"] \
        == "DIVERGENT-OUT-OF-ENVELOPE-HALTED"


def test_verdict_matrix_full_space():
    """Legacy verdict-space guard, updated to the D-092 (reference-role-by-worker-locality)
    3-arg signature: only the seam
    halt-gate (Reference B, same-CPU) HALTS an out-of-envelope near-tie; the canary reports."""
    assert co._verdict(_MATCH, True, True) == "MATCH"
    assert co._verdict(_IN, True, True) == "DIVERGENT-IN-ENVELOPE-ESCALATED"
    assert co._verdict(_OUT_DISTANCE, True, True) == "DIVERGENT-OUT-OF-ENVELOPE-HALTED"
    assert co._verdict(_MATCH, False, True) == "MATCH"
    assert co._verdict(_IN, False, True) == "DIVERGENT-IN-ENVELOPE-ESCALATED"
    assert co._verdict(_OUT_DISTANCE, False, True) == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"


def test_gate_halt_flag_from_real_A_out_B_in(tmp_path):
    """Real gate-2.1 p4: Reference A is out-of-envelope (distance 0.403) but Reference B is
    in-envelope (distance 0.145). Under the refinement the gate on p4 alone must NOT halt —
    the canary's out is report-only and B's divergence is in-envelope fuzz."""
    run_src = REPO_ROOT / "tests" / "evidence" / "t12-pass1" / "gate-2.1" / "run" / "p4-longdecode"
    run = tmp_path / "run" / "p4-longdecode"
    run.mkdir(parents=True)
    (run / "tokens.txt").write_text((run_src / "tokens.txt").read_text())
    (run / "top5.jsonl").write_text((run_src / "top5.jsonl").read_text())
    prompts = _synthetic_prompts_yaml(tmp_path, ["p4-longdecode"])
    out = tmp_path / "s.yaml"
    rc = co.main(["gate", "--run", str(tmp_path / "run"), "--oracle", str(ORACLE),
                  "--probe", str(PROBE), "--prompts", str(prompts), "--out", str(out),
                  "--gate", "reclass-p4"])
    s = json.loads(out.read_text())
    assert rc == 1                                                # divergent (never PASS)
    assert s["sequence_halt_triggered"] is False                 # ...but NO halt
    assert s["canary_report_only"] is True
    cmps = s["results"]["p4-longdecode"]["comparisons"]
    assert cmps["B-samebox"]["verdict"] == "DIVERGENT-IN-ENVELOPE-ESCALATED"
    assert cmps["A-canary"]["verdict"] == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"


# --------------------------------------------------------- fail-able harness (mutated-tokens)

def _write_run(run_dir: Path, streams: dict[str, list[int]]):
    for name, ids in streams.items():
        d = run_dir / name
        d.mkdir(parents=True)
        (d / "tokens.txt").write_text("".join(f"{i}\n" for i in ids))


def _synthetic_prompts_yaml(tmp_path: Path, names) -> Path:
    doc = {"prompts": [{"name": n} for n in names]}
    p = tmp_path / "prompts.yaml"
    p.write_text(json.dumps(doc))
    return p


def _synthetic_oracle(tmp_path: Path, streams: dict[str, list[int]]) -> Path:
    od = tmp_path / "oracle"
    for name, ids in streams.items():
        d = od / name
        d.mkdir(parents=True)
        (d / "tokens.txt").write_text("".join(f"{i}\n" for i in ids))
        (d / "tokens.sha256").write_text(co.sha_ids(ids) + "\n")
    return od


def test_gate_clean_green_then_mutation_fails(tmp_path):
    """CLEAN-GREEN when the run equals both references; a SINGLE mutated token flips the gate to
    DIVERGENT with exit 1 and a first_div dump — the comparator is genuinely fail-able."""
    names = ["a", "b"]
    streams = {"a": [1, 2, 3, 4], "b": [7, 8, 9]}
    oracle = _synthetic_oracle(tmp_path, streams)
    # empty probe dir → Reference B falls back to the oracle stream (matched-prompt path) so
    # both references agree; the run equalling them must be CLEAN-GREEN.
    probe = tmp_path / "probe"
    probe.mkdir()
    prompts = _synthetic_prompts_yaml(tmp_path, names)

    run_ok = tmp_path / "run_ok"
    _write_run(run_ok, streams)
    out_ok = tmp_path / "ok.yaml"
    rc = co.main(["gate", "--run", str(run_ok), "--oracle", str(oracle), "--probe", str(probe),
                  "--prompts", str(prompts), "--out", str(out_ok), "--gate", "synthetic"])
    assert rc == 0
    assert json.loads(out_ok.read_text())["gate_verdict"] == "CLEAN-GREEN"

    # mutate exactly one token of stream "a"
    mutated = dict(streams)
    mutated["a"] = [1, 2, 999, 4]
    run_bad = tmp_path / "run_bad"
    _write_run(run_bad, mutated)
    out_bad = tmp_path / "bad.yaml"
    rc = co.main(["gate", "--run", str(run_bad), "--oracle", str(oracle), "--probe", str(probe),
                  "--prompts", str(prompts), "--out", str(out_bad), "--gate", "synthetic"])
    assert rc == 1  # FAIL-ABLE
    summ = json.loads(out_bad.read_text())
    assert summ["gate_verdict"] == "DIVERGENT-AWAITING-ADJUDICATION"
    fd = summ["results"]["a"]["comparisons"]["A-canary"]["metrics"]["first_div"]
    assert fd["pos"] == 2 and fd["dist_tok"] == 999 and fd["ref_tok"] == 3
    # the §1.4 diagnostic dump was persisted beside the prompt
    assert (run_bad / "a" / "diagnostic.A-canary.yaml").exists()
    # Reference-B (halting) out-of-envelope MUST fire the sequence halt — the halt path is LIVE
    # (mutated token 999 is absent from B's top-5 → out → B halts). The A-canary verdict on the
    # same divergence is REPORTED, never HALTED.
    assert summ["sequence_halt_triggered"] is True
    assert summ["results"]["a"]["comparisons"]["B-samebox"]["verdict"] \
        == "DIVERGENT-OUT-OF-ENVELOPE-HALTED"
    assert summ["results"]["a"]["comparisons"]["A-canary"]["verdict"] \
        == "DIVERGENT-OUT-OF-ENVELOPE-REPORTED"
