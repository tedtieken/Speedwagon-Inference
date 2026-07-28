"""Shared test helpers: fixture path + valid base dicts to mutate.

Negative fixtures are built by mutating a deep copy of a valid dict (test-plan
preference — keeps the delta visible).
"""

from __future__ import annotations

import copy
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "swarm"

LANE = "the-reference-workstation-worker-lane-0-cpu"
MAC_LANE = "mac-worker-lane-0-cpu"


def fixture(name: str) -> Path:
    return FIXTURES / name


def _metadata(n_layers=48, n_experts=128, moe=None):
    return {
        "hidden_size": 4096,
        "ffn_intermediate_size": 14336,
        "activation_fn": "silu",
        "activation_dtype": "bf16",
        "weight_dtype_or_quant": "q4_k_m",
        "n_layers": n_layers,
        "n_routed_experts_per_layer": n_experts,
        "n_shared_experts_per_layer": 0,
        "router_top_k": 8,
        "moe_layers": moe if moe is not None else list(range(1, n_layers)),
    }


def base():
    """Single-worker valid swarm (example-2 shape): n_layers 48, n_experts 128,
    layer 0 dense + layers 1..47 intercepted to one ipc:// worker lane."""
    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": "Test@q4_k_m",
            "head_path": "/models/head.gguf_ff",
            "shard_root": "/models/shards/",
            "metadata": _metadata(),
        },
        "boxes": [
            {
                "name": "the-reference-workstation",
                "nodes": [
                    {"name": "the-reference-workstation-head", "role": "head"},
                    {
                        "name": "the-reference-workstation-worker",
                        "role": "worker",
                        "transport": {
                            "management": "ipc:///tmp/ff/the-reference-workstation-worker/management.sock",
                            "reop": "ipc:///tmp/ff/the-reference-workstation-worker/reop.sock",
                            "preload": "ipc:///tmp/ff/the-reference-workstation-worker/preload.sock",
                        },
                        "lanes": [
                            {"name": LANE, "backend": "pytorch_cpu", "num_threads": 16},
                        ],
                    },
                ],
            }
        ],
        "placement": {
            "rules": [
                {"layer": 0, "mode": "dense"},
                {
                    "layer_range": [1, 47],
                    "mode": "intercept",
                    "experts": [{"expert_range": [0, 127], "lane": LANE}],
                },
            ]
        },
        "operational": {"reop_timeout_ms": 500, "prefill_local": True},
    }


def base_two_worker():
    """Two-worker valid swarm (example-4 shape): 50/50 split, one ipc + one tcp."""
    d = base()
    d["boxes"].append(
        {
            "name": "mac",
            "nodes": [
                {
                    "name": "mac-worker",
                    "role": "worker",
                    "shard_root": "/Users/dev/shards/",
                    "transport": {
                        "management": {"bind": "tcp://*:5555", "connect": "tcp://expert-box.example:5555"},
                        "reop": {"bind": "tcp://*:5556", "connect": "tcp://expert-box.example:5556"},
                        "preload": {"bind": "tcp://*:5557", "connect": "tcp://expert-box.example:5557"},
                    },
                    "lanes": [{"name": MAC_LANE, "backend": "pytorch_cpu", "num_threads": 8}],
                }
            ],
        }
    )
    d["placement"]["rules"][1]["experts"] = [
        {"expert_range": [0, 63], "lane": LANE},
        {"expert_range": [64, 127], "lane": MAC_LANE},
    ]
    return d


def clone(d):
    return copy.deepcopy(d)
