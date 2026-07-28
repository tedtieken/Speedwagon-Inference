#!/usr/bin/env python3
"""Design the a-second-box 397B T3 fitted hot pool from preserved T2 routing."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import yaml

N_LAYERS = 60
N_EXPERTS = 512
HOT_PER_LAYER = 28
SHARD_ARTIFACT_BYTES_PER_EXPERT_ACROSS_LAYERS = 457_182_720
RESIDENT_TENSOR_BYTES_PER_EXPERT_ACROSS_LAYERS = 457_113_600
GPU_FREE_MIB = 16_140
CUDA_ALLOWANCE_MIB = 1_024


def load_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def select_hot(events: list[dict]) -> dict[int, list[int]]:
    counts: dict[int, Counter[int]] = defaultdict(Counter)
    for event in events:
        counts[event["layer_idx"]].update(event["expert_ids"])
    hot: dict[int, list[int]] = {}
    for layer in range(N_LAYERS):
        ranked = sorted(counts[layer].items(), key=lambda item: (-item[1], item[0]))
        if len(ranked) < HOT_PER_LAYER:
            raise RuntimeError(f"layer {layer}: only {len(ranked)} routed experts")
        hot[layer] = sorted(expert for expert, _ in ranked[:HOT_PER_LAYER])
    return hot


def compressed_ranges(hot: dict[int, list[int]], layer: int) -> list[dict]:
    hot_set = set(hot[layer])
    lane_by_expert = ["lane-gpu" if expert in hot_set else "lane-cpu" for expert in range(N_EXPERTS)]
    ranges: list[dict] = []
    start = 0
    lane = lane_by_expert[0]
    for expert in range(1, N_EXPERTS):
        if lane_by_expert[expert] != lane:
            ranges.append({"expert_range": [start, expert - 1], "lane": lane})
            start = expert
            lane = lane_by_expert[expert]
    ranges.append({"expert_range": [start, N_EXPERTS - 1], "lane": lane})
    return ranges


def coverage(events: list[dict], hot: dict[int, list[int]]) -> tuple[int, int]:
    selected = 0
    total = 0
    hot_sets = {layer: set(experts) for layer, experts in hot.items()}
    for event in events:
        ids = event["expert_ids"]
        selected += sum(expert in hot_sets[event["layer_idx"]] for expert in ids)
        total += len(ids)
    return selected, total


def make_swarm(hot: dict[int, list[int]]) -> dict:
    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": "qwen35moe-397b-a17b@q4_k_m/t3-fitted-top28",
            "head_path": "/mnt/storage/head-t3.gguf_ff",
            "shard_root": "/mnt/storage/shards",
            "metadata": {
                "hidden_size": 4096,
                "ffn_intermediate_size": 1024,
                "activation_fn": "silu",
                "activation_dtype": "fp32",
                "weight_dtype_or_quant": "q4_k_m",
                "n_layers": N_LAYERS,
                "n_routed_experts_per_layer": N_EXPERTS,
                "n_shared_experts_per_layer": 0,
                "router_top_k": 10,
                "moe_layers": list(range(N_LAYERS)),
            },
        },
        "boxes": [{
            "name": "a-second-box-box",
            "nodes": [
                {"name": "a-second-box-head", "role": "head"},
                {
                    "name": "a-second-box-cpu",
                    "role": "worker",
                    "transport": {
                        "management": {"bind": "ipc:///tmp/ffq/t3-cpu-m.sock", "connect": "ipc:///tmp/ffq/t3-cpu-m.sock"},
                        "reop": {"bind": "ipc:///tmp/ffq/t3-cpu-r.sock", "connect": "ipc:///tmp/ffq/t3-cpu-r.sock"},
                        "preload": {"bind": "ipc:///tmp/ffq/t3-cpu-p.sock", "connect": "ipc:///tmp/ffq/t3-cpu-p.sock"},
                    },
                    "lanes": [{"name": "lane-cpu", "backend": "ggml_cpu", "num_threads": 16}],
                },
                {
                    "name": "a-second-box-gpu",
                    "role": "worker",
                    "transport": {
                        "management": {"bind": "ipc:///tmp/ffq/t3-gpu-m.sock", "connect": "ipc:///tmp/ffq/t3-gpu-m.sock"},
                        "reop": {"bind": "ipc:///tmp/ffq/t3-gpu-r.sock", "connect": "ipc:///tmp/ffq/t3-gpu-r.sock"},
                        "preload": {"bind": "ipc:///tmp/ffq/t3-gpu-p.sock", "connect": "ipc:///tmp/ffq/t3-gpu-p.sock"},
                    },
                    "lanes": [{"name": "lane-gpu", "backend": "ggml_cuda", "device_id": 1, "num_threads": 16}],
                },
            ],
        }],
        "placement": {
            "rules": [
                {
                    "layer_range": [layer, layer],
                    "mode": "intercept",
                    "experts": compressed_ranges(hot, layer),
                }
                for layer in range(N_LAYERS)
            ],
        },
        "operational": {"prefill_local": False},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--t2-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    calibration_path = args.t2_root / "seam/matched-ngl99/tg32-r1/events.jsonl"
    calibration = load_events(calibration_path)
    hot = select_hot(calibration)
    hot_artifact_bytes = HOT_PER_LAYER * SHARD_ARTIFACT_BYTES_PER_EXPERT_ACROSS_LAYERS
    hot_resident_bytes = HOT_PER_LAYER * RESIDENT_TENSOR_BYTES_PER_EXPERT_ACROSS_LAYERS
    planned_mib = hot_artifact_bytes / 2**20 + CUDA_ALLOWANCE_MIB
    if planned_mib >= GPU_FREE_MIB:
        raise RuntimeError(f"hot pool does not fit: planned {planned_mib:.1f} MiB >= {GPU_FREE_MIB} MiB")

    hotset_payload = {
        "calibration": str(calibration_path),
        "selection": "per-layer frequency descending, expert_id ascending tie break",
        "n_layers": N_LAYERS,
        "hot_experts_per_layer": HOT_PER_LAYER,
        "gpu_shards": N_LAYERS * HOT_PER_LAYER,
        "cpu_shards": N_LAYERS * (N_EXPERTS - HOT_PER_LAYER),
        "hot_shard_artifact_bytes": hot_artifact_bytes,
        "hot_resident_tensor_bytes_expected": hot_resident_bytes,
        "hot_shard_artifact_gib": hot_artifact_bytes / 2**30,
        "hot_resident_tensor_gib_expected": hot_resident_bytes / 2**30,
        "gpu_free_mib_measured": GPU_FREE_MIB,
        "cuda_allowance_mib": CUDA_ALLOWANCE_MIB,
        "planned_remaining_mib": GPU_FREE_MIB - planned_mib,
        "layers": {str(layer): experts for layer, experts in hot.items()},
    }
    (args.output_dir / "hotset.json").write_text(json.dumps(hotset_payload, indent=2) + "\n")
    (args.output_dir / "swarm-a-second-box-t3.yaml").write_text(yaml.safe_dump(make_swarm(hot), sort_keys=False))

    rows = ["dataset\tselected\ttotal\tcoverage_percent"]
    for name in ["tg32-r1", "tg32-r4", "tg32-r5", "tg32-r6"]:
        events = load_events(args.t2_root / f"seam/matched-ngl99/{name}/events.jsonl")
        selected, total = coverage(events, hot)
        rows.append(f"{name}\t{selected}\t{total}\t{selected / total * 100:.6f}")
    for name in ["pp512-r1", "pp512-r2", "pp512-r3"]:
        events = load_events(args.t2_root / f"seam/matched-ngl99/{name}/events.jsonl")
        selected, total = coverage(events, hot)
        rows.append(f"{name}-unique-presence\t{selected}\t{total}\t{selected / total * 100:.6f}")
    (args.output_dir / "coverage.tsv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
