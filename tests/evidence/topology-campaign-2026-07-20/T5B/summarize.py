#!/usr/bin/env python3
"""Validate and summarize the exact contiguous-rank T5-B campaign."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
LANES = (
    "lane-gpu1-hottest",
    "lane-gpu2-next",
    "lane-a-second-box-warm",
    "lane-worker-box-cold",
)
STATS = {
    LANES[0]: (RUN / "baseline/a-second-box-gpu1-hottest.stats.json", RUN / "a-second-box-gpu1-hottest.stats.json"),
    LANES[1]: (RUN / "baseline/a-second-box-gpu2-next.stats.json", RUN / "a-second-box-gpu2-next.stats.json"),
    LANES[2]: (RUN / "baseline/a-second-box-cpu-warm.stats.json", RUN / "a-second-box-cpu-warm.stats.json"),
    LANES[3]: (ROOT / "worker/baseline-worker-box-cpu-cold.stats.json", ROOT / "worker/worker-box-cpu-cold.stats.json"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lane_sets() -> dict[int, dict[str, set[int]]]:
    roster = json.loads((ROOT / "roster.json").read_text())
    out = {}
    for layer in range(60):
        tiers = roster["layers"][str(layer)]["tiers"]
        out[layer] = {lane: set(tiers[lane]) for lane in LANES}
        flat = set().union(*out[layer].values())
        if flat != set(range(512)) or sum(len(x) for x in out[layer].values()) != 512:
            raise RuntimeError(f"layer {layer}: roster gap/overlap")
    return out


def validate_cell(name: str, tokens_n: int, events_n: int, assignments_n: int, sets) -> dict:
    cell = RUN / name
    rc = int((cell / "rc.txt").read_text().strip())
    tokens = (cell / "tokens.txt").read_text().splitlines()
    events = [json.loads(x) for x in (cell / "events.jsonl").read_text().splitlines() if x]
    combined = (cell / "run.out").read_text() + "\n" + (cell / "run.err").read_text()
    checks = {
        "rc_zero": rc == 0,
        "token_count": len(tokens) == tokens_n,
        "event_count": len(events) == events_n,
        "assignment_count": sum(x["n_assignments"] for x in events) == assignments_n,
        "all_success": all(x["success"] == 1 and x["failure_reason"] is None for x in events),
        "no_retries": all(x["retry_count"] == 0 for x in events),
        "wire_mode": "SESSION mode=wire" in combined,
        "drops_zero": "drops=0" in combined,
        "session_complete": "session complete" in combined,
    }
    if not all(checks.values()):
        raise RuntimeError(f"{name}: failed {[k for k, v in checks.items() if not v]}")
    (cell / "validation.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")

    timing = {}
    m = re.search(r"PREFILL_MS ([0-9.]+) prompt_tokens=([0-9]+)", combined)
    if m:
        timing["prefill_ms"] = float(m.group(1))
        timing["prefill_tok_s"] = int(m.group(2)) * 1000 / float(m.group(1))
    m = re.search(r"DECODE_MS ([0-9.]+) n_predict=([0-9]+)", combined)
    if m:
        timing["decode_ms"] = float(m.group(1))
        timing["decode_tok_s"] = int(m.group(2)) * 1000 / float(m.group(1))

    exact_lanes = None
    if all(x["n_tokens"] == 1 for x in events):
        exact_lanes = {lane: 0 for lane in LANES}
        for event in events:
            layer = event["layer_idx"]
            for expert in event["expert_ids"]:
                owners = [lane for lane in LANES if expert in sets[layer][lane]]
                if len(owners) != 1:
                    raise RuntimeError(f"{name}: owner mismatch layer={layer} expert={expert}")
                exact_lanes[owners[0]] += 1
        if sum(exact_lanes.values()) != assignments_n:
            raise RuntimeError(f"{name}: exact lane count mismatch")

    min_free = {}
    for line in (cell / "gpu.csv").read_text().splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) < 5 or not fields[1].isdigit():
            continue
        try:
            free = int(fields[3].split()[0])
        except ValueError:
            continue
        min_free[fields[1]] = min(min_free.get(fields[1], free), free)

    return {
        "name": name,
        "checks": checks,
        "timing": timing,
        "exact_lane_assignments": exact_lanes,
        "gpu_min_free_mib": min_free,
        "token_sha256": sha256(cell / "tokens.txt"),
        "events_sha256": sha256(cell / "events.jsonl"),
    }


def counter_file(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if v.strip().isdigit():
                out[k] = int(v)
    return out


def one_lane(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if len(payload) != 1:
        raise RuntimeError(f"{path}: expected one lane")
    return next(iter(payload.values()))


def main() -> int:
    sets = lane_sets()
    cells = [validate_cell("smoke", 4, 240, 2_400, sets)]
    cells.append(validate_cell("pp512-warmup", 1, 60, 307_200, sets))
    cells += [validate_cell(f"pp512-r{i}", 1, 60, 307_200, sets) for i in range(1, 6)]
    cells.append(validate_cell("tg32-warmup", 32, 1_920, 19_200, sets))
    cells += [validate_cell(f"tg32-r{i}", 32, 1_920, 19_200, sets) for i in range(1, 6)]

    pp = [x["timing"]["prefill_tok_s"] for x in cells if re.fullmatch(r"pp512-r[1-5]", x["name"])]
    tg = [x["timing"]["decode_tok_s"] for x in cells if re.fullmatch(r"tg32-r[1-5]", x["name"])]
    pp_hashes = {x["token_sha256"] for x in cells if re.fullmatch(r"pp512-r[1-5]", x["name"])}
    tg_hashes = {x["token_sha256"] for x in cells if re.fullmatch(r"tg32-r[1-5]", x["name"])}
    if len(pp_hashes) != 1 or len(tg_hashes) != 1:
        raise RuntimeError("token streams differ across repetitions")

    workers = {}
    deltas = {}
    for lane, (before_path, after_path) in STATS.items():
        before, after = one_lane(before_path), one_lane(after_path)
        if after["failures"] != 0 or after["cache_stats"] is not None:
            raise RuntimeError(f"{lane}: failure/cache invariant")
        deltas[lane] = after["assignments"] - before["assignments"]
        workers[lane] = {
            "requests_delta": after["requests"] - before["requests"],
            "assignments_delta": deltas[lane],
            "failures": after["failures"],
            "memory_footprint_bytes": after["memory_footprint_bytes"],
            "residency": after["residency"],
            "dispatch_witness": after["dispatch_witness"],
            "cache_stats": after["cache_stats"],
        }
    expected_total = 2_400 + 6 * 307_200 + 6 * 19_200
    if sum(deltas.values()) != expected_total:
        raise RuntimeError(f"worker total {sum(deltas.values())} != {expected_total}")

    sequential = {lane: 0 for lane in LANES}
    for cell in cells:
        if cell["exact_lane_assignments"] is not None:
            for lane in LANES:
                sequential[lane] += cell["exact_lane_assignments"][lane]
    pp_group = {lane: deltas[lane] - sequential[lane] for lane in LANES}
    if sum(pp_group.values()) != 6 * 307_200:
        raise RuntimeError("pp group lane residual mismatch")
    tg_cells = [x for x in cells if x["name"].startswith("tg32")]
    tg_group = {lane: sum(x["exact_lane_assignments"][lane] for x in tg_cells) for lane in LANES}
    remote_tg_assignments = tg_group[LANES[3]]

    shards = {
        "a-second-box": json.loads((RUN / "shard-verification-a-second-box.json").read_text()),
        "worker-box": json.loads((ROOT / "worker/shard-verification-worker-box.json").read_text()),
    }
    for host, result in shards.items():
        if result["verified"] != 30_720 or result["mismatches"] != 0:
            raise RuntimeError(f"{host}: shard integrity failed")
    if shards["a-second-box"]["manifest_sha256"] != shards["worker-box"]["manifest_sha256"]:
        raise RuntimeError("manifest hashes differ")

    network = {}
    for host, pre, post in (
        ("a-second-box", RUN / "pre-matrix-a-second-box.txt", RUN / "post-matrix-a-second-box.txt"),
        ("worker-box", ROOT / "worker/pre-matrix-worker-box.txt", ROOT / "worker/post-matrix-worker-box.txt"),
    ):
        a, b = counter_file(pre), counter_file(post)
        network[host] = {k: b[k] - a[k] for k in a.keys() & b.keys()}

    t5a = json.loads((ROOT.parent / "T5/summary.json").read_text())["metrics"]
    metrics = {
        "pp512_tok_s": pp,
        "pp512_mean_tok_s": statistics.mean(pp),
        "pp512_sample_stddev_tok_s": statistics.stdev(pp),
        "tg32_tok_s": tg,
        "tg32_mean_tok_s": statistics.mean(tg),
        "tg32_sample_stddev_tok_s": statistics.stdev(tg),
    }
    baselines = {
        "T5-A striped": (t5a["pp512_mean_tok_s"], t5a["tg32_mean_tok_s"]),
        "T3 fitted": (15.534, 4.910),
        "T4 remote all-RAM": (10.957, 2.131),
    }
    comparisons = {
        name: {
            "pp512_percent": (metrics["pp512_mean_tok_s"] / values[0] - 1) * 100,
            "tg32_percent": (metrics["tg32_mean_tok_s"] / values[1] - 1) * 100,
        }
        for name, values in baselines.items()
    }

    gpu_min = {}
    for cell in cells:
        for gpu, free in cell["gpu_min_free_mib"].items():
            gpu_min[gpu] = min(gpu_min.get(gpu, free), free)

    summary = {
        "campaign": "R720 397B T5-B contiguous hotness",
        "status": "PASS",
        "source_revision": "b438b4fc946f5eb0be793d8bed155099267df1bb",
        "topology": {
            "gpu0_rank_range": [0, 15],
            "gpu1_rank_range": [16, 43],
            "r720_warm_rank_range": [44, 277],
            "dl380p_cold_rank_range": [278, 511],
            "experts_per_layer": [16, 28, 234, 234],
            "calibration": "T2 seam/matched-ngl99/tg32-r1/events.jsonl",
        },
        "swarm_sha256": sha256(ROOT / "swarm.yaml"),
        "roster_sha256": sha256(ROOT / "roster.json"),
        "cells": cells,
        "metrics": metrics,
        "comparisons": comparisons,
        "worker_deltas": workers,
        "group_lane_assignments": {
            "smoke_plus_all_tg32": sequential,
            "all_pp512_by_worker_residual": pp_group,
            "all_tg32": tg_group,
        },
        "remote_tg32_idle": remote_tg_assignments == 0,
        "remote_tg32_assignments": remote_tg_assignments,
        "expected_total_assignments": expected_total,
        "observed_total_assignments": sum(deltas.values()),
        "token_stability": {
            "pp512_repetitions_identical": True,
            "tg32_repetitions_identical": True,
        },
        "gpu_min_free_mib": gpu_min,
        "network_counter_deltas": network,
        "shard_integrity": shards,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (ROOT / "results.tsv").write_text(
        "cell\tmean_tok_s\tsample_stddev_tok_s\trepetitions\n"
        f"pp512\t{statistics.mean(pp):.6f}\t{statistics.stdev(pp):.6f}\t5\n"
        f"tg32\t{statistics.mean(tg):.6f}\t{statistics.stdev(tg):.6f}\t5\n"
    )
    print(
        f"T5B PASS: pp512={statistics.mean(pp):.3f}+/-{statistics.stdev(pp):.3f}; "
        f"tg32={statistics.mean(tg):.3f}+/-{statistics.stdev(tg):.3f}; "
        f"cold_tg={remote_tg_assignments}; assignments={sum(deltas.values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
