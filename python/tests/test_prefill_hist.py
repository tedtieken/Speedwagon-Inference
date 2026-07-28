"""PN-6 guard-liveness for prefill_hist.py (§3.2 pass-2 prefill dispatch-size distribution).

A prefill dispatch is a dispatch with n_tokens>1 (the multi-token chunk that exercises the
n>1 wire); a decode dispatch is n_tokens==1. Per-layer sizes are layer-dependent (a later
intercept can see a pruned n_tokens=1 prefill — stock inp_out_ids), so there is NO cross-layer
symmetry invariant. Legs:
  * engage on REAL committed pass-1 data (gate-2.3 fanout, all n=1 decode-only) -> 0 prefill
    (n>1) dispatches, decode counts exact — the tool must not hallucinate prefill.
  * synthetic pass-2 (1 x n_tokens=505 + 31 x n=1 per layer) -> per-layer prefill count 1,
    sum==prompt_tokens, distribution exact.
  * asymmetric pass-2 (layer A full-prompt prefill, layer B pruned to n=1) -> both classify
    without error (the observed real shape).
  * defeat: n_tokens > prompt_tokens; a multi-token dispatch after decode; a missing intercept
    layer; --require-multitoken with no n>1 dispatch -> nonzero + named violation.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE23_FANOUT = (REPO_ROOT / "tests" / "evidence" / "t12-pass1" /
                 "gate-2.3" / "fanout" / "events.p1-basic.jsonl")

_spec = importlib.util.spec_from_file_location(
    "prefill_hist", REPO_ROOT / "tests" / "integration" / "prefill_hist.py")
ph = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ph)


def _ev(seq, layer, n_tokens):
    return {"seq": seq, "layer_idx": layer, "n_tokens": n_tokens, "n_assignments": n_tokens * 8,
            "dispatcher_request_id": seq, "expert_ids": [0], "failure_reason": None,
            "intercept_start_ns": seq * 10, "intercept_end_ns": seq * 10 + 5,
            "retry_count": 0, "success": 1, "timestamp_ns": seq}


def _write_run(tmp_path, name, events):
    d = tmp_path / "run" / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    return tmp_path / "run"


def test_prefill_hist_engage_pass1_decode_only(tmp_path):
    """Real committed gate-2.3 p1-basic (pass-1: 62 events = 31/layer, all n=1) -> 0 prefill
    (n>1), decode counts exact, NOT a violation."""
    events = [json.loads(l) for l in GATE23_FANOUT.read_text().splitlines() if l.strip()]
    assert len(events) == 62
    run = _write_run(tmp_path, "p1-basic", events)
    meta = {"p1-basic": {"prompt_tokens": 8}}
    rec = ph.build(str(run), meta, [10, 25], gate="2.3-pass1")
    lr = rec["per_prompt"]["p1-basic"]["layers"]
    for L in (10, 25):
        assert lr[L]["prefill_dispatch_count"] == 0
        assert lr[L]["decode_dispatch_count"] == 31
    assert rec["totals"]["prefill_dispatches_gt1"] == 0
    assert rec["totals"]["decode_dispatches_eq1"] == 62
    assert rec["prefill_n_tokens_distribution"] == {}


def test_prefill_hist_synthetic_pass2(tmp_path):
    """Synthetic pass-2: per layer 1 prefill (n_tokens=505) + 31 decode -> count 1, sum==505,
    covers prompt, distribution {"505": 2}."""
    prompt_tokens = 505
    events = []
    seq = 1
    for L in (10, 25):
        events.append(_ev(seq, L, prompt_tokens)); seq += 1
        for _ in range(31):
            events.append(_ev(seq, L, 1)); seq += 1
    run = _write_run(tmp_path, "p3-longprefill", events)
    meta = {"p3-longprefill": {"prompt_tokens": prompt_tokens}}
    rec = ph.build(str(run), meta, [10, 25], gate="2.1", require_multitoken=True)
    lr = rec["per_prompt"]["p3-longprefill"]["layers"]
    for L in (10, 25):
        assert lr[L]["prefill_dispatch_count"] == 1
        assert lr[L]["prefill_n_tokens"] == [505]
        assert lr[L]["prefill_covers_prompt"] is True
        assert lr[L]["decode_dispatch_count"] == 31
    assert rec["prefill_n_tokens_distribution"] == {"505": 2}
    assert rec["totals"] == {"prefill_dispatches_gt1": 2, "decode_dispatches_eq1": 62}


def test_prefill_hist_asymmetric_layers(tmp_path):
    """The observed real shape: first intercept carries the full prompt (n=2), a later intercept
    is pruned to n=1 during prefill (stock inp_out_ids). Both classify without error; the pruned
    layer records 0 n>1 prefill dispatches, honestly."""
    prompt_tokens = 2
    events = []
    seq = 1
    # layer 10: [2,1,1,1]  (full-prompt prefill)
    events.append(_ev(seq, 10, 2)); seq += 1
    for _ in range(3):
        events.append(_ev(seq, 10, 1)); seq += 1
    # layer 25: [1,1,1,1]  (pruned prefill)
    for _ in range(4):
        events.append(_ev(seq, 25, 1)); seq += 1
    run = _write_run(tmp_path, "p1-basic", events)
    meta = {"p1-basic": {"prompt_tokens": prompt_tokens}}
    rec = ph.build(str(run), meta, [10, 25], gate="2.1", require_multitoken=True)
    lr = rec["per_prompt"]["p1-basic"]["layers"]
    assert lr[10]["prefill_dispatch_count"] == 1 and lr[10]["prefill_n_tokens"] == [2]
    assert lr[10]["prefill_covers_prompt"] is True
    assert lr[25]["prefill_dispatch_count"] == 0 and lr[25]["decode_dispatch_count"] == 4
    assert lr[25]["prefill_covers_prompt"] is False
    assert rec["prefill_n_tokens_distribution"] == {"2": 1}


def test_prefill_hist_p8bos_edge(tmp_path):
    """p8-bos (prompt_tokens==1): no n_tokens>1 dispatch exists (prefill is n=1, indistinguishable
    from decode) -> 0 prefill dispatches, recorded honestly, NOT a failure."""
    events = []
    seq = 1
    for L in (10, 25):
        for _ in range(32):
            events.append(_ev(seq, L, 1)); seq += 1
    run = _write_run(tmp_path, "p8-bos", events)
    meta = {"p8-bos": {"prompt_tokens": 1}}
    rec = ph.build(str(run), meta, [10, 25], gate="2.1")
    lr = rec["per_prompt"]["p8-bos"]["layers"]
    for L in (10, 25):
        assert lr[L]["prefill_dispatch_count"] == 0
        assert lr[L]["total_dispatch_count"] == 32
    assert rec["prefill_n_tokens_distribution"] == {}
    assert rec["all_dispatch_n_tokens_distribution"] == {"1": 64}


def test_prefill_hist_defeat_exceeds_prompt(tmp_path):
    """A dispatch with n_tokens > prompt_tokens -> violation."""
    events = [_ev(1, 10, 600)]          # 600 > prompt_tokens 505
    events += [_ev(i, 10, 1) for i in range(2, 33)]
    events += [_ev(i, 25, 1) for i in range(33, 65)]
    run = _write_run(tmp_path, "p3-longprefill", events)
    meta = {"p3-longprefill": {"prompt_tokens": 505}}
    with pytest.raises(ph.HistViolation) as ei:
        ph.build(str(run), meta, [10, 25])
    assert "> prompt_tokens" in str(ei.value)


def test_prefill_hist_defeat_multitoken_after_decode(tmp_path):
    """A multi-token dispatch AFTER decode began -> corruption violation."""
    events = [_ev(1, 10, 2), _ev(2, 10, 1), _ev(3, 10, 3)]   # n=3 after a decode
    events += [_ev(i, 25, 1) for i in range(4, 7)]
    run = _write_run(tmp_path, "p1-basic", events)
    meta = {"p1-basic": {"prompt_tokens": 5}}
    with pytest.raises(ph.HistViolation) as ei:
        ph.build(str(run), meta, [10, 25])
    assert "after a decode dispatch" in str(ei.value)


def test_prefill_hist_defeat_missing_layer(tmp_path):
    """A prompt whose events omit intercept layer 25 -> missing-layer violation."""
    events = [_ev(i, 10, 1) for i in range(1, 33)]      # only layer 10
    run = _write_run(tmp_path, "p1-basic", events)
    meta = {"p1-basic": {"prompt_tokens": 8}}
    with pytest.raises(ph.HistViolation) as ei:
        ph.build(str(run), meta, [10, 25])
    assert "absent from events" in str(ei.value) and "25" in str(ei.value)


def test_prefill_hist_defeat_require_multitoken(tmp_path):
    """--require-multitoken with an all-decode run -> §3.2 violation (nonzero exit)."""
    events = [_ev(i, 10, 1) for i in range(1, 33)] + [_ev(i, 25, 1) for i in range(33, 65)]
    run = _write_run(tmp_path, "p1-basic", events)
    meta = {"p1-basic": {"prompt_tokens": 8}}
    with pytest.raises(ph.HistViolation) as ei:
        ph.build(str(run), meta, [10, 25], require_multitoken=True)
    assert "no n_tokens>1" in str(ei.value)
    # CLI: nonzero exit, no file written
    out = tmp_path / "x.yaml"
    doc = {"prompts": [{"name": "p1-basic", "prompt_tokens": 8, "type": "text"}]}
    pf = tmp_path / "prompts.yaml"; pf.write_text(json.dumps(doc), encoding="utf-8")
    rc = ph.main(["--run", str(run), "--prompts", str(pf), "--out", str(out),
                  "--require-multitoken"])
    assert rc == 1 and not out.exists()
