"""todo-2-3c — Builder footprint summary: validate + aggregate memory_footprint_bytes,
and SURFACE BuiltPlan.warnings (runner.py never printed them before this todo).

Spec: ../todos/todo-2-3/plan-integrated.md §3d Builder-side + SI-030 rider. describe v0v5
§200-209 sanctions the in-spec per-Box footprint summary (no schema change); the RAM-fit
warning is GATED on the SI-030 optional host-memory diagnostic (absent today -> never fires).

lesson-57: every check ships a positive AND a forced-FAIL negative. The load-bearing leg is
that the warnings actually PRINT — tested against captured stderr, not just the list.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from ff import runner
from ff.builder import (
    BoxFootprint, BuilderValidationError, aggregate_footprints, validate_session,
)
from ff.builder.validate import _U64_MAX

from test_ff45_helpers import canonical, worker_nodes


def _run(loaded, responses, head_meta, **kw):
    return validate_session(loaded, head_meta, responses, n_ubatch=kw.pop("n_ubatch", 64), **kw)


def _first_lane(responses, node):
    return responses[node]["lane_runners"][0]


# --- validation (fail-fast; house style: strict everywhere except telemetry) -----------


def test_footprint_present_accepted_and_summarized():
    """POSITIVE: canonical carries memory_footprint_bytes=123456 -> plan built + summarized."""
    loaded, responses, head_meta, _ = canonical()
    plan = _run(loaded, responses, head_meta)
    assert plan.footprint_summary                      # a per-Box summary exists
    total = sum(bf.total_footprint_bytes for bf in plan.footprint_summary)
    assert total == 123456 * len(worker_nodes(loaded))  # one lane per worker, each 123456


def test_footprint_missing_fatal():
    """FORCED-FAIL: a describe body omitting the required field is rejected at 9.8."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    del _first_lane(responses, n)["memory_footprint_bytes"]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8" and "memory_footprint_bytes" in str(e.value)


def test_footprint_negative_fatal():
    """FORCED-FAIL: a negative footprint genuinely fails validation (not a warning)."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = -1
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8" and "negative" in str(e.value)


def test_footprint_bool_as_int_fatal():
    """FORCED-FAIL: True is an int subclass but bool-as-int is rejected."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = True
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8" and "bool" in str(e.value)


def test_footprint_non_int_fatal():
    """FORCED-FAIL: a string footprint is rejected (wrong type)."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = "20GB"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


def test_footprint_overflow_fatal():
    """FORCED-FAIL: a value beyond the u64 ceiling is rejected (overflow nonsense)."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = _U64_MAX + 1
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8" and "u64" in str(e.value)


def test_footprint_zero_warns_not_fatal():
    """POSITIVE-but-suspicious: a 0 footprint is a WARNING (plan still builds)."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = 0
    plan = _run(loaded, responses, head_meta)             # NOT fatal
    assert any("memory_footprint_bytes=0" in w for w in plan.warnings)


# --- aggregation shape (per-lane / per-Box; no double-count of host capacity) ----------


def test_aggregate_sums_per_box():
    fps = [("boxA", "r0", "laneA0", 100), ("boxA", "r0", "laneA1", 200),
           ("boxB", "r1", "laneB0", 50)]
    summary, warnings = aggregate_footprints(fps, {}, box_order=["boxA", "boxB"])
    by_box = {bf.box_name: bf for bf in summary}
    assert by_box["boxA"].total_footprint_bytes == 300
    assert by_box["boxA"].lane_count == 2
    assert by_box["boxB"].total_footprint_bytes == 50
    assert warnings == []


def test_aggregate_multi_receiver_one_box_no_host_double_count():
    """Two Receivers on ONE Box: footprints SUM (distinct processes) but the host-RAM
    denominator is a property of the Box, taken ONCE — never doubled."""
    fps = [("boxA", "r0", "lane0", 1000), ("boxA", "r1", "lane1", 2000)]
    host = {"boxA": (16 * 1024**3, 8 * 1024**3)}          # one host figure for the Box
    summary, warnings = aggregate_footprints(fps, host, box_order=["boxA"])
    assert len(summary) == 1
    bf = summary[0]
    assert bf.total_footprint_bytes == 3000               # footprints add
    assert bf.receiver_count == 2
    assert bf.host_memory_total_bytes == 16 * 1024**3      # host taken ONCE (not 32 GiB)
    assert warnings == []                                  # 3000 << 16 GiB -> no RAM-fit warn


def test_aggregate_zero_warns():
    fps = [("boxA", "r0", "lane0", 0)]
    _, warnings = aggregate_footprints(fps, {}, box_order=["boxA"])
    assert any("memory_footprint_bytes=0" in w for w in warnings)


# --- C-F3: duplicate Lane Runner ownership across Receivers on one Box is FATAL ---------
# The PROFILE_SPLIT canonical is a TWO-worker-on-ONE-Box swarm (w0/lane0, w1/lane1). A lane_name
# claimed by two Receivers on the same Box is fatal replication (describe v0v5 §252) AND would
# double-count the lane's footprint; the fix is a per-BOX claimed-lane set. (gap-fix-1 C-F3.)


def _clone_lane(responses, from_node, into_node, new_lane_name):
    """Append a COPY of from_node's first lane_runner into into_node's response, renamed — a
    duplicate Lane Runner ownership on the same Box (both nodes share the canonical Box)."""
    dup = copy.deepcopy(_first_lane(responses, from_node))
    dup["lane_name"] = new_lane_name
    responses[into_node]["lane_runners"].append(dup)


def test_cf3_same_lane_duplicated_into_both_receivers_fatal():
    """(a) lane0 claimed by BOTH Receivers on the Box -> FATAL, citing describe v0v5 §252."""
    loaded, responses, head_meta, _ = canonical()          # PROFILE_SPLIT: w0/lane0, w1/lane1, one Box
    (w0, _), (w1, _) = worker_nodes(loaded)[:2]
    lane0 = _first_lane(responses, w0.name)["lane_name"]
    _clone_lane(responses, w0.name, w1.name, lane0)         # w1 now ALSO claims lane0
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.9" and "§252" in str(e.value) and "one Receiver" in str(e.value)


def test_cf3_both_lanes_duplicated_into_both_receivers_fatal():
    """(b) both lanes claimed on both Receivers -> FATAL (the first cross-Receiver collision wins)."""
    loaded, responses, head_meta, _ = canonical()
    (w0, _), (w1, _) = worker_nodes(loaded)[:2]
    lane0 = _first_lane(responses, w0.name)["lane_name"]
    lane1 = _first_lane(responses, w1.name)["lane_name"]
    _clone_lane(responses, w1.name, w0.name, lane1)         # w0 also claims lane1
    _clone_lane(responses, w0.name, w1.name, lane0)         # w1 also claims lane0
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.9" and "§252" in str(e.value)


def test_cf3_correct_disjoint_plan_passes_with_undoubled_sum():
    """(c) the CORRECT disjoint plan validates and sums each lane ONCE (no double-count)."""
    loaded, responses, head_meta, _ = canonical()
    plan = _run(loaded, responses, head_meta)               # no mutation -> disjoint lanes
    total = sum(bf.total_footprint_bytes for bf in plan.footprint_summary)
    assert total == 123456 * len(worker_nodes(loaded))      # each lane counted exactly once


# --- C-F4: the RAM-fit warning is DOMAIN-AWARE (device VRAM ≠ host RAM) ------------------


def test_cf4_device_lane_footprint_not_counted_against_host_ram():
    """A device (VRAM) lane footprint must NOT fire the host-RAM warning even when it dwarfs host
    RAM — its bytes live on the GPU, not in host memory. (gap-fix-1 C-F4.)"""
    fps = [("boxA", "r0", "lane0", 20 * 1024**3, "ggml_cuda")]   # 20 GiB VRAM
    host = {"boxA": (16 * 1024**3, 4 * 1024**3)}                 # only 16 GiB host RAM
    summary, warnings = aggregate_footprints(fps, host, box_order=["boxA"])
    assert summary[0].device_footprint_bytes == 20 * 1024**3     # kept in the display total, labeled
    assert summary[0].host_footprint_bytes == 0
    assert not any("RAM-fit" in w for w in warnings)             # NO host warning (domain-aware)


def test_cf4_host_lane_exceeding_still_warns():
    """The forced-FAIL leg: a HOST-domain (ggml_cpu) lane exceeding host RAM DOES warn."""
    fps = [("boxA", "r0", "lane0", 20 * 1024**3, "ggml_cpu")]
    host = {"boxA": (16 * 1024**3, 4 * 1024**3)}
    summary, warnings = aggregate_footprints(fps, host, box_order=["boxA"])
    assert summary[0].host_footprint_bytes == 20 * 1024**3
    assert any("RAM-fit" in w and "host-domain" in w for w in warnings)


def test_cf4_mixed_box_counts_only_host_against_ram():
    """A Box with BOTH a host lane (under RAM) and a device lane (over RAM in VRAM): the device
    bytes stay in the display total but only the host bytes are compared to host RAM."""
    fps = [("boxA", "r0", "host0", 4 * 1024**3, "ggml_cpu"),
           ("boxA", "r0", "dev0", 40 * 1024**3, "ggml_cuda")]
    host = {"boxA": (16 * 1024**3, 8 * 1024**3)}
    summary, warnings = aggregate_footprints(fps, host, box_order=["boxA"])
    bf = summary[0]
    assert bf.total_footprint_bytes == 44 * 1024**3             # display total = host + device
    assert bf.host_footprint_bytes == 4 * 1024**3               # only the host lane vs RAM
    assert bf.device_footprint_bytes == 40 * 1024**3
    assert not any("RAM-fit" in w for w in warnings)            # 4 GiB host << 16 GiB -> no warn
    assert "device-domain" in bf.summary_line()                # labeled in the summary


# --- SI-030 slot: RAM-fit warning gated on the optional host-memory diagnostic ----------


def test_si030_ram_fit_warning_absent_when_no_host_denominator():
    """Today: no describe diagnostic -> box_host_memory empty -> RAM-fit warning NEVER fires."""
    fps = [("boxA", "r0", "lane0", 999 * 1024**3)]        # absurdly large, but no denominator
    summary, warnings = aggregate_footprints(fps, {}, box_order=["boxA"])
    assert summary[0].host_memory_total_bytes is None
    assert not any("RAM-fit" in w for w in warnings)


def test_si030_ram_fit_warning_fires_when_host_denominator_present():
    """FORCED slot: once SI-030 lands, Σ footprint > reported host RAM -> advisory warning."""
    fps = [("boxA", "r0", "lane0", 20 * 1024**3)]
    host = {"boxA": (16 * 1024**3, 4 * 1024**3)}          # 20 GiB footprint > 16 GiB host
    summary, warnings = aggregate_footprints(fps, host, box_order=["boxA"])
    assert summary[0].host_memory_total_bytes == 16 * 1024**3
    assert any("RAM-fit" in w for w in warnings)


def test_si030_diagnostic_flows_through_validate_session():
    """End-to-end SI-030 slot: a describe body carrying diagnostic.host_memory_total_bytes
    populates the per-Box summary and (when exceeded) fires the RAM-fit warning."""
    loaded, responses, head_meta, _ = canonical()
    # inject the (future) optional diagnostic on every response; make the host tiny so the
    # 123456-byte footprint "exceeds" it and the gated warning fires through the full pipeline.
    for n in responses:
        responses[n]["diagnostic"] = {"host_memory_total_bytes": 1000,
                                      "host_memory_available_bytes": 500}
    plan = _run(loaded, responses, head_meta)
    assert all(bf.host_memory_total_bytes == 1000 for bf in plan.footprint_summary)
    assert any("RAM-fit" in w for w in plan.warnings)


# --- LOAD-BEARING: the warnings actually PRINT (a warning nobody sees is not one) -------


def test_emit_prints_summary_and_warnings_to_stderr(capsys):
    plan = SimpleNamespace(
        footprint_summary=[BoxFootprint("boxA", 300, 2, 1)],
        warnings=["lane 'lane0' reports memory_footprint_bytes=0 — suspicious under-report"])
    runner._emit_plan_diagnostics(plan, prefix="ff verify")
    out = capsys.readouterr()
    assert out.out == ""                                  # nothing on stdout (TOK/FNV channel)
    assert "footprint summary" in out.err and "boxA" in out.err
    assert "WARNING" in out.err and "under-report" in out.err


def test_verify_wires_the_emitter(monkeypatch, capsys):
    """ff verify must PRINT the plan's warnings — proved by driving verify() with a stubbed
    build_plan (no live workers) and reading captured stderr."""
    plan = SimpleNamespace(
        footprint_summary=[BoxFootprint("boxA", 42, 1, 1)],
        warnings=["weight_dtype_or_quant varies (warning only)"])
    monkeypatch.setattr(runner, "build_plan", lambda *a, **k: plan)
    rc = runner.verify("/does/not/matter.yaml")
    assert rc == 0
    err = capsys.readouterr().err
    assert "ff verify: WARNING — weight_dtype_or_quant varies" in err
    assert "ff verify: footprint summary" in err


def test_zero_footprint_warning_reaches_stderr_end_to_end(capsys):
    """The full chain: a suspicious-0 footprint -> validate_session warning -> PRINTED. This
    is the load-bearing fix (the warning was previously populated but never surfaced)."""
    loaded, responses, head_meta, _ = canonical()
    n = worker_nodes(loaded)[0][0].name
    _first_lane(responses, n)["memory_footprint_bytes"] = 0
    plan = _run(loaded, responses, head_meta)
    runner._emit_plan_diagnostics(plan, prefix="ff verify")
    err = capsys.readouterr().err
    assert "memory_footprint_bytes=0" in err and "WARNING" in err
