"""describe v0v6 (schema 2) — the per-lane effective ffn_layout + Builder triple-
validation (SI-029, describe_v0_v6 §156/§258/§178; test-plan v0v8 §4.5).

The Builder accepts schema_version {1, 2}. At v2 it validates the model-wide
`model_metadata.ffn_layout_by_layer` (one entry per moe layer, legal values, and —
when the swarm declares one — equal to the swarm map: LEG 1), the per-lane EFFECTIVE
`ffn_layout` on every loaded_experts entry against that model map (LEG 2), and
cross-Receiver agreement of the model map (LEG 3). Each leg has a positive and a
forced-FAIL negative.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from ff.builder import BuilderValidationError
from ff.builder.validate import _validate_response_meta, validate_session

from test_ff45_helpers import canonical, worker_nodes


def _first_worker(loaded):
    return worker_nodes(loaded)[0][0].name


def _run(loaded, responses, head_meta):
    return validate_session(loaded, head_meta, responses, n_ubatch=64)


def _upgrade_v2(responses, layout="gated_separate", layout_map=None):
    """Upgrade every canonical (schema-1) response to a valid schema-2 shape: add the
    model-wide ffn_layout_by_layer + a per-lane effective ffn_layout on each entry."""
    for body in responses.values():
        moe = list(body["model_metadata"]["moe_layers"])
        lm = layout_map or {L: layout for L in moe}
        body["schema_version"] = 2
        body["model_metadata"]["ffn_layout_by_layer"] = dict(lm)
        for lr in body["lane_runners"]:
            for entry in lr["loaded_experts"]:
                entry["ffn_layout"] = lm[entry["layer"]]
    return responses


# --- positive: a valid v2 session is accepted -------------------------------

def test_v2_valid_session_accepted():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    plan = _run(loaded, responses, head_meta)
    assert len(plan.assignments) == 8


def test_v1_still_accepted():
    """Legacy schema-1 responses (no layout map) remain accepted indefinitely."""
    loaded, responses, head_meta, _ = canonical()
    _run(loaded, responses, head_meta)  # canonical is schema 1 — must not raise


# --- LEG 2: per-lane effective layout vs the model map ----------------------

def test_v2_lane_layout_contradicts_model_map_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    n = _first_worker(loaded)
    # one lane entry claims a DIFFERENT effective layout than the model map declares.
    responses[n]["lane_runners"][0]["loaded_experts"][0]["ffn_layout"] = "ungated"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"
    assert "contradicts model_metadata.ffn_layout_by_layer" in str(e.value)


def test_v2_lane_missing_effective_layout_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    n = _first_worker(loaded)
    del responses[n]["lane_runners"][0]["loaded_experts"][0]["ffn_layout"]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.8"


# --- model-map structural validation ----------------------------------------

def test_v2_missing_layout_map_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    for body in responses.values():
        del body["model_metadata"]["ffn_layout_by_layer"]
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.7"


def test_v2_layout_map_keys_not_moe_layers_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    for body in responses.values():
        body["model_metadata"]["ffn_layout_by_layer"].pop(
            sorted(body["model_metadata"]["ffn_layout_by_layer"])[0])
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.7"
    assert "one entry per moe layer" in str(e.value)


def test_v2_illegal_layout_value_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    for body in responses.values():
        k = sorted(body["model_metadata"]["ffn_layout_by_layer"])[0]
        body["model_metadata"]["ffn_layout_by_layer"][k] = "bogus_layout"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.7"
    assert "not a legal layout" in str(e.value)


# --- LEG 3: cross-Receiver agreement ----------------------------------------

def test_v2_cross_receiver_layout_mismatch_fatal():
    loaded, responses, head_meta, _ = canonical()
    _upgrade_v2(responses)
    # flip ONE receiver's model map to a different (still legal, key-complete) layout.
    n2 = worker_nodes(loaded)[1][0].name
    lm2 = responses[n2]["model_metadata"]["ffn_layout_by_layer"]
    for k in lm2:
        lm2[k] = "ungated"
    for lr in responses[n2]["lane_runners"]:
        for entry in lr["loaded_experts"]:
            entry["ffn_layout"] = "ungated"
    with pytest.raises(BuilderValidationError) as e:
        _run(loaded, responses, head_meta)
    assert e.value.check_id == "9.10"


# --- LEG 1: describe model map vs swarm.yaml map (direct unit) ---------------

def _mk_body(sv, moe, layout_map):
    return {
        "schema_version": sv, "reop_version": 1, "supported_reop_versions": [1],
        "worker_box_name": "box0", "model_identity": "m@q",
        "model_metadata": {
            "hidden_size": 8, "ffn_intermediate_size": 8, "activation_fn": "swiglu_oai",
            "activation_dtype": "fp32", "weight_dtype_or_quant": "mxfp4_moe",
            "n_routed_experts_per_layer": 4, "router_top_k": 2,
            "n_shared_experts_per_layer": 0, "n_layers": 2, "moe_layers": list(moe),
            "ffn_layout_by_layer": dict(layout_map),
        },
    }


def _swarm_meta(moe, layout_map):
    meta = SimpleNamespace(
        hidden_size=8, ffn_intermediate_size=8, activation_fn="swiglu_oai",
        activation_dtype="fp32", weight_dtype_or_quant="mxfp4_moe",
        n_routed_experts_per_layer=4, router_top_k=2, n_layers=2,
        moe_layers=tuple(moe), ffn_layout_by_layer=dict(layout_map))
    return {"identity": "m@q", "meta": meta}


def test_leg1_describe_map_matches_swarm_ok():
    moe = [0, 1]
    lm = {0: "gated_separate", 1: "gated_separate"}
    body = _mk_body(2, moe, lm)
    _validate_response_meta(body, "r0", "box0", _swarm_meta(moe, lm), None)  # no raise


def test_leg1_describe_map_contradicts_swarm_fatal():
    moe = [0, 1]
    body = _mk_body(2, moe, {0: "gated_separate", 1: "ungated"})
    swarm = _swarm_meta(moe, {0: "gated_separate", 1: "gated_separate"})
    with pytest.raises(BuilderValidationError) as e:
        _validate_response_meta(body, "r0", "box0", swarm, None)
    assert e.value.check_id == "9.7"
    assert "!= swarm.yaml" in str(e.value)


# --- worker EMISSION side: build_describe_body emits a valid schema 2 body ---
#
# gap-fix-1 G1 (describe v0v6 §258): the per-lane EFFECTIVE ffn_layout is DERIVED from the
# shards the lane actually loaded (the backend's load-verified `ffn_layout_by_layer`
# inventory), NOT echoed from the swarm/config map. The worker REFUSES to emit a describe
# whose shard-derived layout contradicts the declared map — the contradiction fails at the
# Receiver, before the Builder ever sees the body.

def _emit_cfg(layout_map):
    return SimpleNamespace(
        worker_box_name="box0", model_identity="gpt-oss-20b@mxfp4",
        hidden_size=2880, ffn_intermediate_size=2880, activation_fn="swiglu_oai",
        activation_dtype_name="fp32", weight_dtype_or_quant="mxfp4_moe",
        n_routed_experts_per_layer=32, router_top_k=4, n_shared_experts_per_layer=0,
        n_layers=24, moe_layers=(0, 1), ffn_layout_by_layer=layout_map)


def _emit_lane(loaded_experts, derived_layout):
    """A fake lane whose backend.describe() reports a SHARD-DERIVED layout inventory
    (`ffn_layout_by_layer`) — the real backends populate this from the shards they loaded."""
    backend = SimpleNamespace(describe=lambda: SimpleNamespace(
        backend_kind="ggml_cpu", loaded_experts=loaded_experts,
        memory_footprint_bytes=1024, ffn_layout_by_layer=derived_layout))
    return SimpleNamespace(name="lane0", backend=backend)


def test_worker_emits_schema2_derived_from_backend_inventory():
    """Positive: the per-lane ffn_layout is the backend's SHARD-DERIVED value, and it
    matches the declared model map (no contradiction) → a valid schema-2 body."""
    import yaml as _yaml

    from ff_worker.describe import build_describe_body

    cfg = _emit_cfg({0: "gated_separate", 1: "gated_separate"})
    lane = _emit_lane([(0, 0), (0, 1), (1, 0)],
                      {0: "gated_separate", 1: "gated_separate"})

    body = _yaml.safe_load(build_describe_body(cfg, [lane]).decode("utf-8"))
    assert body["schema_version"] == 2
    assert body["model_metadata"]["ffn_layout_by_layer"] == {0: "gated_separate",
                                                             1: "gated_separate"}
    for entry in body["lane_runners"][0]["loaded_experts"]:
        assert entry["ffn_layout"] == "gated_separate"

    # a cfg with NO layout map stays schema 1 (legacy) — the backend inventory is not consulted.
    cfg.ffn_layout_by_layer = None
    body1 = _yaml.safe_load(build_describe_body(cfg, [lane]).decode("utf-8"))
    assert body1["schema_version"] == 1
    assert "ffn_layout_by_layer" not in body1["model_metadata"]
    assert all("ffn_layout" not in e for e in body1["lane_runners"][0]["loaded_experts"])


def test_worker_refuses_emit_when_shard_layout_contradicts_config():
    """Forced-FAIL — Codex's exact repro: the backend LOADED gated_separate (its shard-
    derived inventory) but the config map declares ungated. Before G1 the emitter echoed
    the config and shipped 'ungated'; now the worker REFUSES to emit the lying describe."""
    from ff_worker.describe import build_describe_body

    cfg = _emit_cfg({0: "ungated", 1: "ungated"})          # config declares ungated …
    lane = _emit_lane([(0, 0), (0, 1), (1, 0)],
                      {0: "gated_separate", 1: "gated_separate"})   # … shards are gated_separate
    with pytest.raises(ValueError) as e:
        build_describe_body(cfg, [lane])
    msg = str(e.value)
    assert "contradicts" in msg
    assert "gated_separate" in msg and "ungated" in msg


def test_worker_emits_gated_fused_per_lane_layout_2_20c():
    """2-20c (D-218 (fused ffn_gate_up enabler)) — the per-lane `gated_fused` describe discharge, UNIT-LEVEL. No fused
    model loads under the unit-only ruling (no donor, SI-034), so this drives the emitter with
    a STUB backend reporting a shard-derived `gated_fused` inventory (exactly the shape a real
    fused ggml_cpu backend would populate from a loaded gated_fused shard). The machinery is
    layout-agnostic: it emits the per-lane effective ffn_layout=gated_fused verbatim and the
    contradiction guard still fires. The LIVE fused-worker capture stays deferred with the e2e
    rung."""
    import yaml as _yaml

    from ff_worker.describe import build_describe_body

    cfg = _emit_cfg({0: "gated_fused", 1: "gated_fused"})
    cfg.activation_fn = "silu"   # a fused-allowlisted arch (qwen35moe) is silu
    lane = _emit_lane([(0, 0), (0, 1), (1, 0)],
                      {0: "gated_fused", 1: "gated_fused"})
    body = _yaml.safe_load(build_describe_body(cfg, [lane]).decode("utf-8"))
    assert body["schema_version"] == 2
    assert body["model_metadata"]["ffn_layout_by_layer"] == {0: "gated_fused", 1: "gated_fused"}
    for entry in body["lane_runners"][0]["loaded_experts"]:
        assert entry["ffn_layout"] == "gated_fused"

    # forced-FAIL: config declares gated_fused but the shard-derived inventory is gated_separate
    # -> the emitter REFUSES the lying describe (the same §258 catch, fused edge).
    bad = _emit_lane([(0, 0), (1, 0)], {0: "gated_separate", 1: "gated_separate"})
    with pytest.raises(ValueError) as e:
        build_describe_body(cfg, [bad])
    assert "contradicts" in str(e.value)
    assert "gated_fused" in str(e.value) and "gated_separate" in str(e.value)


def test_worker_refuses_schema2_when_backend_reports_no_layout():
    """A schema-2 session (config carries a layout map) requires every backend to report
    its shard-derived inventory. A backend that reports none cannot honestly emit a per-
    lane effective layout → refuse (never fall back to echoing the config)."""
    from ff_worker.describe import build_describe_body

    cfg = _emit_cfg({0: "gated_separate", 1: "gated_separate"})
    lane = _emit_lane([(0, 0), (1, 0)], None)   # backend does not track layout
    with pytest.raises(ValueError) as e:
        build_describe_body(cfg, [lane])
    assert "shard-derived" in str(e.value)
