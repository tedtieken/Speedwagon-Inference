#!/usr/bin/env python3
"""Independently validate and summarize the T5 raw campaign evidence."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
LANE_STATS = {
    "gpu1_hottest": RUN / "a-second-box-gpu1-hottest.stats.json",
    "gpu2_next": RUN / "a-second-box-gpu2-next.stats.json",
    "r720_warm": RUN / "a-second-box-cpu-warm.stats.json",
    "dl380p_cold": ROOT / "worker/worker-box-cpu-cold.stats.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cell(name: str, expected_tokens: int, expected_events: int, expected_assignments: int) -> dict:
    cell = RUN / name
    rc = int((cell / "rc.txt").read_text().strip())
    tokens = (cell / "tokens.txt").read_text().splitlines()
    events = [json.loads(line) for line in (cell / "events.jsonl").read_text().splitlines() if line]
    combined = (cell / "run.out").read_text() + "\n" + (cell / "run.err").read_text()
    checks = {
        "rc_zero": rc == 0,
        "token_count": len(tokens) == expected_tokens,
        "event_count": len(events) == expected_events,
        "assignment_count": sum(event["n_assignments"] for event in events) == expected_assignments,
        "all_success": all(event["success"] == 1 and event["failure_reason"] is None for event in events),
        "no_retries": all(event["retry_count"] == 0 for event in events),
        "wire_mode": "SESSION mode=wire" in combined,
        "drops_zero": "drops=0" in combined,
        "session_complete": "session complete" in combined,
    }
    failed = [key for key, value in checks.items() if not value]
    if failed:
        raise RuntimeError(f"{name}: failed {', '.join(failed)}")

    timing: dict[str, float] = {}
    prefill = re.search(r"PREFILL_MS ([0-9.]+) prompt_tokens=([0-9]+)", combined)
    decode = re.search(r"DECODE_MS ([0-9.]+) n_predict=([0-9]+)", combined)
    if prefill:
        timing["prefill_ms"] = float(prefill.group(1))
        timing["prefill_tokens"] = int(prefill.group(2))
        timing["prefill_tok_s"] = timing["prefill_tokens"] * 1000 / timing["prefill_ms"]
    if decode:
        timing["decode_ms"] = float(decode.group(1))
        timing["decode_tokens"] = int(decode.group(2))
        timing["decode_tok_s"] = timing["decode_tokens"] * 1000 / timing["decode_ms"]

    min_free: dict[str, int] = {}
    for line in (cell / "gpu.csv").read_text().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 5 or not fields[1].isdigit():
            continue
        index = fields[1]
        try:
            free_mib = int(fields[3].split()[0])
        except ValueError:
            continue
        min_free[index] = min(free_mib, min_free.get(index, free_mib))

    return {
        "name": name,
        "checks": checks,
        "token_sha256": sha256(cell / "tokens.txt"),
        "events_sha256": sha256(cell / "events.jsonl"),
        "timing": timing,
        "gpu_min_free_mib": min_free,
    }


def main() -> int:
    cells = [validate_cell("smoke", 4, 240, 2_400)]
    cells.append(validate_cell("pp512-warmup", 1, 60, 307_200))
    cells.extend(validate_cell(f"pp512-r{i}", 1, 60, 307_200) for i in range(1, 6))
    cells.append(validate_cell("tg32-warmup", 32, 1_920, 19_200))
    cells.extend(validate_cell(f"tg32-r{i}", 32, 1_920, 19_200) for i in range(1, 6))

    pp = [cell["timing"]["prefill_tok_s"] for cell in cells if re.fullmatch(r"pp512-r[1-5]", cell["name"])]
    tg = [cell["timing"]["decode_tok_s"] for cell in cells if re.fullmatch(r"tg32-r[1-5]", cell["name"])]
    pp_hashes = {cell["token_sha256"] for cell in cells if re.fullmatch(r"pp512-r[1-5]", cell["name"])}
    tg_hashes = {cell["token_sha256"] for cell in cells if re.fullmatch(r"tg32-r[1-5]", cell["name"])}
    if len(pp_hashes) != 1 or len(tg_hashes) != 1:
        raise RuntimeError("measured token streams are not stable across repetitions")

    lanes = {}
    for name, path in LANE_STATS.items():
        payload = json.loads(path.read_text())
        if len(payload) != 1:
            raise RuntimeError(f"{name}: expected one lane in witness")
        lane = next(iter(payload.values()))
        if lane["failures"] != 0:
            raise RuntimeError(f"{name}: backend failures={lane['failures']}")
        if lane["cache_stats"] is not None:
            raise RuntimeError(f"{name}: cache unexpectedly enabled")
        lanes[name] = {
            "requests": lane["requests"],
            "assignments": lane["assignments"],
            "failures": lane["failures"],
            "memory_footprint_bytes": lane["memory_footprint_bytes"],
            "residency": lane["residency"],
            "dispatch_witness": lane["dispatch_witness"],
            "cache_stats": lane["cache_stats"],
        }

    expected_total_assignments = 2_400 + 6 * 307_200 + 6 * 19_200
    observed_total_assignments = sum(lane["assignments"] for lane in lanes.values())
    if observed_total_assignments != expected_total_assignments:
        raise RuntimeError(
            f"worker assignment total {observed_total_assignments} != {expected_total_assignments}"
        )

    shard_integrity = {
        "a-second-box": json.loads((RUN / "shard-verification-a-second-box.json").read_text()),
        "worker-box": json.loads((ROOT / "worker/shard-verification-worker-box.json").read_text()),
    }
    for host, result in shard_integrity.items():
        if result["verified"] != 30_720 or result["mismatches"] != 0:
            raise RuntimeError(f"{host}: shard verification failed: {result}")
    if shard_integrity["a-second-box"]["manifest_sha256"] != shard_integrity["worker-box"]["manifest_sha256"]:
        raise RuntimeError("host shard manifests differ")

    summary = {
        "campaign": "R720 397B T5 explicit hotness",
        "status": "PASS",
        "topology": {
            "gpu1_hottest_experts_per_layer": 16,
            "gpu2_next_experts_per_layer": 28,
            "r720_warm_experts_per_layer": 234,
            "dl380p_cold_experts_per_layer": 234,
            "cpu_remainder_split": "alternating hotness ranks 50/50",
            "calibration": "T2 seam/matched-ngl99/tg32-r1/events.jsonl",
        },
        "source_revision": "b438b4fc946f5eb0be793d8bed155099267df1bb",
        "swarm_sha256": sha256(ROOT / "swarm.yaml"),
        "roster_sha256": sha256(ROOT / "roster.json"),
        "cells": cells,
        "metrics": {
            "pp512_tok_s": pp,
            "pp512_mean_tok_s": statistics.mean(pp),
            "pp512_sample_stddev_tok_s": statistics.stdev(pp),
            "tg32_tok_s": tg,
            "tg32_mean_tok_s": statistics.mean(tg),
            "tg32_sample_stddev_tok_s": statistics.stdev(tg),
        },
        "token_stability": {
            "pp512_repetitions_identical": True,
            "tg32_repetitions_identical": True,
            "pp512_token_sha256": next(iter(pp_hashes)),
            "tg32_token_sha256": next(iter(tg_hashes)),
        },
        "workers": lanes,
        "shard_integrity": shard_integrity,
        "expected_total_assignments": expected_total_assignments,
        "observed_total_assignments": observed_total_assignments,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (ROOT / "results.tsv").write_text(
        "cell\tmean_tok_s\tsample_stddev_tok_s\trepetitions\n"
        f"pp512\t{statistics.mean(pp):.6f}\t{statistics.stdev(pp):.6f}\t5\n"
        f"tg32\t{statistics.mean(tg):.6f}\t{statistics.stdev(tg):.6f}\t5\n"
    )
    print(
        f"T5 PASS: pp512={statistics.mean(pp):.3f}+/-{statistics.stdev(pp):.3f} tok/s; "
        f"tg32={statistics.mean(tg):.3f}+/-{statistics.stdev(tg):.3f} tok/s; "
        f"assignments={observed_total_assignments}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
