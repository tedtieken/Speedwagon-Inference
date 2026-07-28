"""Canonical (swarm, describe-responses) builder for the Phase A Builder matrix tests.

Every negative test mutates exactly ONE thing from this canonical pair (lesson-13). The
responses are crafted mappings (the fast path — no live worker); the live acceptance leg
uses the WorkerHarness separately.
"""

from __future__ import annotations

import copy

import ff_swarm
from ff_fixtures.spec import default_specs
from ff_fixtures.swarm import PROFILE_SPLIT, build_swarm_dict

from ff.builder import HeadMeta


def canonical_swarm_dict(profile=PROFILE_SPLIT) -> dict:
    spec = default_specs()["toy_moe_pattern_b"]
    return build_swarm_dict(spec, profile, full_model_path="/x/source.gguf",
                            head_path="/x/head.gguf_ff", shard_root="/x/shards")


def body_for_node(loaded, node, box_name) -> dict:
    meta = loaded.swarm.model.metadata
    lane = node.lanes[0].name
    by_layer: dict = {}
    for (layer, expert), ln in loaded.placement.assignments.items():
        if ln == lane:
            by_layer.setdefault(layer, []).append(expert)
    loaded_experts = [{"layer": L, "expert_ids": sorted(by_layer[L])} for L in sorted(by_layer)]
    return {
        "schema_version": 1,
        "reop_version": 1,
        "supported_reop_versions": [1],
        "worker_box_name": box_name,
        "model_identity": loaded.swarm.model.identity,
        "model_metadata": {
            "hidden_size": meta.hidden_size,
            "ffn_intermediate_size": meta.ffn_intermediate_size,
            "activation_fn": meta.activation_fn,
            "activation_dtype": meta.activation_dtype,
            "weight_dtype_or_quant": meta.weight_dtype_or_quant,
            "n_routed_experts_per_layer": meta.n_routed_experts_per_layer,
            "router_top_k": meta.router_top_k,
            "n_shared_experts_per_layer": meta.n_shared_experts_per_layer,
            "n_layers": meta.n_layers,
            "moe_layers": list(meta.moe_layers),
        },
        "lane_runners": [{
            "lane_name": lane,
            "backend_kind": "pytorch_cpu",
            "activation_dtype": meta.activation_dtype,
            "supported_wire_quant_schemes": ["none"],
            "loaded_experts": loaded_experts,
            "memory_footprint_bytes": 123456,
        }],
    }


def canonical(profile=PROFILE_SPLIT):
    """Return (loaded, responses, head_meta, swarm_dict) — a VALID crafted session."""
    swarm_dict = canonical_swarm_dict(profile)
    loaded = ff_swarm.validate(copy.deepcopy(swarm_dict))
    responses = {}
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            if node.role == "worker":
                responses[node.name] = body_for_node(loaded, node, box.name)
    head_meta = HeadMeta(file_kind="head_ghost", swarm_yaml_sha256_hex=None,
                         n_layers=loaded.swarm.model.metadata.n_layers, mtp_layers=())
    return loaded, responses, head_meta, swarm_dict


def worker_nodes(loaded):
    out = []
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            if node.role == "worker":
                out.append((node, box.name))
    return out
