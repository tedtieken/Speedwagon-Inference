"""describe response body (describe_v0_v6 §10; field list transcribed in hld §5).

Emits safe-YAML (product law — safe both ways, lesson-9: the schema owner beats
reo-p §4's conceptual sketch), UTF-8, asserted ≤ 1 MiB. The Builder rejects
oversize, so the Receiver must not emit it.

Schema version 2 (describe v0v6, SI-029/SI-030, 2-20a): when the swarm carries a
per-layer FFN-layout map, the response declares ``schema_version: 2`` and adds
``model_metadata.ffn_layout_by_layer`` plus a per-lane EFFECTIVE ``ffn_layout`` on
every ``loaded_experts`` entry (the layout of the shards that lane actually loaded).
A swarm with no layout map keeps emitting schema 1 (legacy, accepted indefinitely).
"""

from __future__ import annotations

import yaml

REOP_VERSION = 1
SCHEMA_VERSION_V1 = 1
SCHEMA_VERSION_V2 = 2
MAX_BODY_BYTES = 1 << 20  # 1 MiB


def _loaded_experts_by_layer(desc, layout_map: dict | None) -> list:
    """Group a backend description's resident (layer, expert) pairs into the schema's
    ``[{layer, expert_ids: sorted asc, no dups}]`` shape.

    gap-fix-1 G1 (describe v0v6 §258): at schema 2 each entry carries the EFFECTIVE
    ``ffn_layout`` for that layer — the layout **derived from the shards the lane actually
    loaded** (``desc.ffn_layout_by_layer``, the backend's load-verified inventory), NOT
    echoed from the swarm/config ``layout_map``. The Receiver REFUSES to emit a describe
    whose shard-derived layout contradicts the declared map: §258 rules that "a shard-
    derived value contradicting the declared map is fatal — it means the artifacts on disk
    are not the model the session claims." The contradiction fails HERE, at the Receiver,
    before the Builder ever validates the body (a second, independent catch)."""
    by_layer: dict[int, set] = {}
    for (layer, expert) in desc.loaded_experts:
        by_layer.setdefault(int(layer), set()).add(int(expert))
    derived = getattr(desc, "ffn_layout_by_layer", None) if layout_map is not None else None
    out = []
    for layer in sorted(by_layer):
        entry = {"layer": layer, "expert_ids": sorted(by_layer[layer])}
        if layout_map is not None:
            if not derived or layer not in derived:
                raise ValueError(
                    f"schema-2 describe requires a shard-derived ffn_layout for every loaded "
                    f"layer, but the backend reported none for layer {layer} — the effective "
                    f"layout must be DERIVED from the loaded shards, not echoed from the config "
                    f"(describe v0v6 §258)")
            eff = str(derived[layer])
            declared = str(layout_map[layer])
            if eff != declared:
                raise ValueError(
                    f"layer {layer}: shard-derived ffn_layout {eff!r} contradicts the declared "
                    f"model_metadata.ffn_layout_by_layer {declared!r} — the artifacts on disk are "
                    f"not the model this session claims (describe v0v6 §258); refusing to emit")
            entry["ffn_layout"] = eff
        out.append(entry)
    return out


def build_describe_body(cfg, lanes, *, diagnostic: dict | None = None) -> bytes:
    """Build the UTF-8 safe-YAML describe body for ``cfg``/``lanes``.

    Every required field of describe_v0_v5 §10 is emitted (hld §5 verbatim
    list). ``loaded_experts`` comes from ``backend.describe()`` — the actually
    resident inventory (v0 makes a part-failed load fatal, so it matches the
    assignment). Raises ValueError if the body exceeds 1 MiB.
    """
    # describe v0v6: schema 2 iff the swarm carries a per-layer FFN-layout map, else the
    # legacy schema 1 (both accepted by the Builder indefinitely). The map's keys are the
    # moe_layers (u32 -> layout token); it rides model_metadata at v2.
    layout_map = getattr(cfg, "ffn_layout_by_layer", None) or None
    if layout_map is not None:
        layout_map = {int(k): str(v) for k, v in layout_map.items()}
    schema_version = SCHEMA_VERSION_V2 if layout_map is not None else SCHEMA_VERSION_V1

    model_metadata = {
        "hidden_size": cfg.hidden_size,
        "ffn_intermediate_size": cfg.ffn_intermediate_size,
        "activation_fn": cfg.activation_fn,
        "activation_dtype": cfg.activation_dtype_name,
        "weight_dtype_or_quant": cfg.weight_dtype_or_quant,
        "n_routed_experts_per_layer": cfg.n_routed_experts_per_layer,
        "router_top_k": cfg.router_top_k,
        "n_shared_experts_per_layer": cfg.n_shared_experts_per_layer,
        "n_layers": cfg.n_layers,
        "moe_layers": list(cfg.moe_layers),
    }
    if layout_map is not None:
        model_metadata["ffn_layout_by_layer"] = {L: layout_map[L] for L in sorted(layout_map)}
    lane_runners = []
    for lane in lanes:
        desc = lane.backend.describe()
        lane_runners.append({
            "lane_name": lane.name,
            "backend_kind": desc.backend_kind,
            "activation_dtype": cfg.activation_dtype_name,
            "supported_wire_quant_schemes": ["none"],
            "loaded_experts": _loaded_experts_by_layer(desc, layout_map),
            "memory_footprint_bytes": int(desc.memory_footprint_bytes),
        })

    body = {
        "schema_version": schema_version,
        "reop_version": REOP_VERSION,
        "supported_reop_versions": [1],
        "worker_box_name": cfg.worker_box_name,
        "model_identity": cfg.model_identity,
        "model_metadata": model_metadata,
        "lane_runners": lane_runners,
    }
    if diagnostic:
        body["diagnostic"] = diagnostic

    text = yaml.safe_dump(body, sort_keys=False, default_flow_style=False, allow_unicode=True)
    data = text.encode("utf-8")
    if len(data) > MAX_BODY_BYTES:
        raise ValueError(f"describe body is {len(data)} bytes, exceeds 1 MiB "
                         f"(the Builder rejects oversize; Receiver must not emit it)")
    return data
