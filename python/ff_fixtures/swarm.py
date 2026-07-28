"""Paired swarm.yaml emission for a fixture (hld §5, §6).

Two placement profiles per positive fixture:

  * ``single-lane`` — 1 box, head + 1 worker node, 1 lane; all experts of every
    intercept layer on that lane.
  * ``split-lane``  — 1 box, head + 2 worker nodes, 2 lanes; experts split in half
    (0..k-1 / k..n-1) across the two lanes.

Placement: layer 0 ``decline``, layers 1..N-1 ``intercept`` (hld §5). All toy layers
are MoE, so ``moe_layers`` = every layer and there is no ``dense`` rule.

``model.full_model_path`` / ``head_path`` / ``shard_root`` are RUNTIME paths, so this
emits into a dict rendered at test time (not committed / not byte-pinned, hld D1/D4).
The metadata block is rendered from the same ``FixtureSpec`` the GGUF header is, so
the ff_split §9 cross-check fields match by construction (verified against the header
read in test_swarm_metadata_matches_gguf_header — one hop of drift caught, lesson-10).
"""

from __future__ import annotations

import yaml

from .spec import FixtureSpec

PROFILE_SINGLE = "single-lane"
PROFILE_SPLIT = "split-lane"
PROFILES = (PROFILE_SINGLE, PROFILE_SPLIT)

# ff_swarm accepts activation_dtype in {bf16, fp16, fp32} (open question 1, hld §11 /
# §6). Default is fp32: ff-head hardcodes the fp32 engine wire (D-060 (fp32 wire),
# SI-008) and the FFSW C7 scalar cross-check rejects a mismatch at plan-install, so
# fp32 is the only value a swarm intended for ff-head can carry — foot-guns safe by
# default. See D-142 (swarm-emission default fp32), ballot item 14(a),
# boundary-2026-07-09. A fixture exercising a non-fp32 path (e.g. a C7-rejection
# test) sets activation_dtype explicitly rather than inheriting it.
ACTIVATION_FN = "silu"
ACTIVATION_DTYPE = "fp32"


def _metadata(spec: FixtureSpec) -> dict:
    return {
        "hidden_size": spec.hidden,
        "ffn_intermediate_size": spec.n_ff_exp,
        "activation_fn": ACTIVATION_FN,
        "activation_dtype": ACTIVATION_DTYPE,
        "weight_dtype_or_quant": spec.weight_dtype_or_quant,
        "n_layers": spec.n_layers,
        "n_routed_experts_per_layer": spec.n_experts,
        "n_shared_experts_per_layer": spec.n_shared,
        "router_top_k": spec.top_k,
        "moe_layers": list(spec.moe_layers),
    }


def _model(spec: FixtureSpec, *, full_model_path: str, head_path: str, shard_root: str) -> dict:
    return {
        "identity": f"{spec.id}@{spec.weight_dtype_or_quant}",
        "full_model_path": full_model_path,
        "head_path": head_path,
        "shard_root": shard_root,
        "metadata": _metadata(spec),
    }


def _lane_dict(name: str) -> dict:
    return {"name": name, "backend": "pytorch_cpu", "num_threads": 4}


def _worker_node(node_name: str, lane_name: str) -> dict:
    base = f"ipc:///tmp/ff/{node_name}"
    return {
        "name": node_name,
        "role": "worker",
        "transport": {
            "management": f"{base}/management.sock",
            "reop": f"{base}/reop.sock",
            "preload": f"{base}/preload.sock",
        },
        "lanes": [_lane_dict(lane_name)],
    }


def _intercept_rule(spec: FixtureSpec, experts_block: list) -> dict:
    if spec.n_layers == 2:
        selector = {"layer": 1}
    else:
        selector = {"layer_range": [1, spec.n_layers - 1]}
    return {**selector, "mode": "intercept", "experts": experts_block}


def build_swarm_dict(
    spec: FixtureSpec,
    profile: str,
    *,
    full_model_path: str,
    head_path: str,
    shard_root: str,
) -> dict:
    """Render the swarm.yaml mapping for ``spec`` under ``profile``."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    if spec.n_layers < 2:
        raise ValueError(f"{spec.id}: swarm pairing needs >=2 layers (layer 0 decline + intercept)")

    box_name = f"{spec.id}-box"
    head = {"name": f"{spec.id}-head", "role": "head"}

    if profile == PROFILE_SINGLE:
        lane = f"{spec.id}-lane-0"
        worker = _worker_node(f"{spec.id}-worker-0", lane)
        experts_block = [{"expert_range": [0, spec.n_experts - 1], "lane": lane}]
        nodes = [head, worker]
    else:  # split-lane
        half = spec.n_experts // 2
        lane0, lane1 = f"{spec.id}-lane-0", f"{spec.id}-lane-1"
        w0 = _worker_node(f"{spec.id}-worker-0", lane0)
        w1 = _worker_node(f"{spec.id}-worker-1", lane1)
        experts_block = [
            {"expert_range": [0, half - 1], "lane": lane0},
            {"expert_range": [half, spec.n_experts - 1], "lane": lane1},
        ]
        nodes = [head, w0, w1]

    rules = [
        {"layer": 0, "mode": "decline"},
        _intercept_rule(spec, experts_block),
    ]

    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": _model(spec, full_model_path=full_model_path,
                        head_path=head_path, shard_root=shard_root),
        "boxes": [{"name": box_name, "notes": f"toy fixture {spec.id} / {profile}",
                   "nodes": nodes}],
        "placement": {"rules": rules},
        "operational": {"prefill_local": False},
    }


def write_swarm_yaml(
    spec: FixtureSpec,
    profile: str,
    dest_path,
    *,
    full_model_path: str,
    head_path: str,
    shard_root: str,
) -> str:
    data = build_swarm_dict(spec, profile, full_model_path=full_model_path,
                            head_path=head_path, shard_root=shard_root)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)
    with open(dest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return str(dest_path)


def split_lane_expected_assignments(spec: FixtureSpec) -> dict:
    """The (layer, expert) -> lane map the split-lane profile should expand to.
    Used by test_split_lane_covers_all_experts (drives the same API T4/T7 use)."""
    half = spec.n_experts // 2
    lane0, lane1 = f"{spec.id}-lane-0", f"{spec.id}-lane-1"
    out = {}
    intercept_layers = range(1, spec.n_layers)
    for L in intercept_layers:
        for e in range(spec.n_experts):
            out[(L, e)] = lane0 if e < half else lane1
    return out
