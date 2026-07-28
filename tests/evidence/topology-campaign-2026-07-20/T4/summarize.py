#!/usr/bin/env python3
"""Revalidate and summarize the copied T4 topology-campaign packet."""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
WORKER = ROOT / "worker"
POOL_BYTES = 234_042_163_200
CELLS = {
    "smoke": (240, 4, 2_400, "smoke"),
    "pp512-r1": (60, 1, 307_200, "pp512"),
    "pp512-r2": (60, 1, 307_200, "pp512"),
    "pp512-r3": (60, 1, 307_200, "pp512"),
    "tg32-r1": (1_920, 32, 19_200, "tg32"),
    "tg32-r2": (1_920, 32, 19_200, "tg32"),
    "tg32-r3": (1_920, 32, 19_200, "tg32"),
}


def network(path: Path) -> dict[str, int]:
    return {key: int(value) for key, value in
            (line.split("=", 1) for line in path.read_text().splitlines())}


def worker_stats(tag: str) -> dict:
    path = RUN / "worker-snapshots" / tag / "worker.stats.json"
    return json.loads(path.read_text())["lane-cpu"]


def parse_gpu_snapshot(path: Path) -> tuple[int, int, int]:
    fields = [field.strip().replace(" MiB", "").replace(" %", "")
              for field in path.read_text().strip().split(",")]
    return int(fields[3]), int(fields[4]), int(fields[5])


def validate_cell(name: str, expected: tuple[int, int, int, str]) -> dict:
    expected_events, expected_tokens, expected_assignments, kind = expected
    cell = RUN / name
    rc = int((cell / "rc.txt").read_text())
    tokens = (cell / "tokens.txt").read_text().splitlines()
    events = [json.loads(line) for line in (cell / "events.jsonl").read_text().splitlines()]
    err = (cell / "run.err").read_text(errors="replace")
    out = (cell / "run.out").read_text(errors="replace")
    validation = json.loads((cell / "validation.json").read_text())
    assert rc == 0
    assert len(tokens) == expected_tokens and all(token.strip() for token in tokens)
    assert len(events) == expected_events
    assert all(event["success"] == 1 and event["failure_reason"] is None for event in events)
    assert all(event["retry_count"] == 0 for event in events)
    assert sum(event["n_assignments"] for event in events) == expected_assignments
    assert Counter(event["layer_idx"] for event in events) == Counter(
        {layer: expected_events // 60 for layer in range(60)})
    expected_event_tokens = 512 if kind == "pp512" else 1
    assert all(event["n_tokens"] == expected_event_tokens for event in events)
    assert f"SESSION mode=wire seq_published={expected_events} drops=0" in err
    assert "session complete" in out
    assert validation["events"] == expected_events
    assert validation["assignments"] == expected_assignments

    before = worker_stats(name + ".before")
    after = worker_stats(name + ".after")
    assert before["backend_kind"] == after["backend_kind"] == "ggml_cpu"
    assert after["requests"] - before["requests"] == expected_events
    assert after["assignments"] - before["assignments"] == expected_assignments
    assert before["failures"] == after["failures"] == 0
    assert before["memory_footprint_bytes"] == after["memory_footprint_bytes"] == POOL_BYTES
    residency = json.loads(after["residency"])
    assert residency["requested"] == residency["effective"] == "prefault"
    assert residency["eligible_bytes"] == residency["prefaulted_bytes"] == POOL_BYTES
    assert residency["partial"] is False
    assert after["cache_stats"] is None

    net_before = network(RUN / "worker-snapshots" / (name + ".before") / "network.txt")
    net_after = network(RUN / "worker-snapshots" / (name + ".after") / "network.txt")
    net_delta = {key: net_after[key] - net_before[key] for key in net_after}
    assert net_delta["rx_bytes"] > 0 and net_delta["tx_bytes"] > 0
    assert net_delta["rx_errors"] == net_delta["tx_errors"] == 0

    for phase in ("before", "after"):
        snap = RUN / "worker-snapshots" / f"{name}.{phase}"
        memory_mib, gpu_util, memory_util = parse_gpu_snapshot(snap / "gpu.txt")
        assert memory_mib == 5 and gpu_util == memory_util == 0
        assert not (snap / "gpu-processes.txt").read_text().strip()

    prefill_ms = float(re.search(r"PREFILL_MS ([0-9.]+)", err).group(1))
    decode_match = re.search(
        r"DECODE_MS ([0-9.]+) n_predict=([0-9]+) per_token_ms=([0-9.]+)", err)
    decode_ms = float(decode_match.group(1))
    per_token_ms = float(decode_match.group(3))
    if kind == "pp512":
        throughput = 512_000.0 / prefill_ms
        active_seconds = prefill_ms / 1_000.0
    elif kind == "tg32":
        throughput = 1_000.0 / per_token_ms
        active_seconds = (prefill_ms + decode_ms) / 1_000.0
    else:
        throughput = 1_000.0 / per_token_ms
        active_seconds = (prefill_ms + decode_ms) / 1_000.0

    head_gpu_rows = []
    with (cell / "head-gpu.csv").open() as stream:
        for row in csv.reader(stream):
            try:
                head_gpu_rows.append((int(row[3].strip()), int(row[4].strip()), int(row[5].strip())))
            except (ValueError, IndexError):
                pass
    assert head_gpu_rows

    return {
        "cell": name,
        "kind": kind,
        "rc": rc,
        "tokens": len(tokens),
        "token_ids": tokens,
        "events": len(events),
        "assignments": sum(event["n_assignments"] for event in events),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "per_token_ms": per_token_ms,
        "throughput_tps": throughput,
        "worker_rx_bytes": net_delta["rx_bytes"],
        "worker_tx_bytes": net_delta["tx_bytes"],
        "worker_rx_mbps_active": net_delta["rx_bytes"] * 8 / active_seconds / 1_000_000,
        "worker_tx_mbps_active": net_delta["tx_bytes"] * 8 / active_seconds / 1_000_000,
        "worker_rx_dropped_delta": net_delta["rx_dropped"],
        "worker_tx_dropped_delta": net_delta["tx_dropped"],
        "head_gpu_max_memory_mib": max(row[0] for row in head_gpu_rows),
        "head_gpu_max_util_percent": max(row[1] for row in head_gpu_rows),
        "worker_p100_memory_mib": 5,
        "worker_p100_compute_processes": 0,
        "worker_backend": "ggml_cpu",
        "worker_pool_bytes": POOL_BYTES,
        "worker_residency": "prefault",
        "mode": "wire",
        "telemetry_drops": 0,
    }


def monitor_window() -> dict:
    start = (RUN / "worker-snapshots/smoke.before/requested").stat().st_mtime
    end = (RUN / "worker-snapshots/tg32-r3.after/requested").stat().st_mtime
    gpu_rows = []
    with (WORKER / "worker-gpu.csv").open() as stream:
        for row in csv.reader(stream):
            try:
                stamp = dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                    tzinfo=dt.timezone.utc).timestamp()
                values = (int(row[3].strip()), int(row[4].strip()), int(row[5].strip()))
            except (ValueError, IndexError):
                continue
            if start <= stamp <= end:
                gpu_rows.append(values)
    assert gpu_rows
    assert max(row[0] for row in gpu_rows) == 5
    assert max(row[1] for row in gpu_rows) == 0
    assert max(row[2] for row in gpu_rows) == 0

    net_rows = []
    with (WORKER / "worker-net.csv").open() as stream:
        for row in csv.DictReader(stream):
            stamp = dt.datetime.fromisoformat(row["timestamp"]).timestamp()
            if start <= stamp <= end:
                net_rows.append((float(row["rx_bytes_per_s"]), float(row["tx_bytes_per_s"])))
    assert net_rows
    return {
        "start_utc": dt.datetime.fromtimestamp(start, dt.timezone.utc).isoformat(),
        "end_utc": dt.datetime.fromtimestamp(end, dt.timezone.utc).isoformat(),
        "samples": len(net_rows),
        "rx_peak_bytes_per_s": max(row[0] for row in net_rows),
        "tx_peak_bytes_per_s": max(row[1] for row in net_rows),
        "p100_samples": len(gpu_rows),
        "p100_max_memory_mib": max(row[0] for row in gpu_rows),
        "p100_max_gpu_util_percent": max(row[1] for row in gpu_rows),
        "p100_max_memory_util_percent": max(row[2] for row in gpu_rows),
    }


def main() -> int:
    rows = [validate_cell(name, expected) for name, expected in CELLS.items()]
    smoke_tokens = next(row["token_ids"] for row in rows if row["cell"] == "smoke")
    tg_tokens = [row["token_ids"] for row in rows if row["kind"] == "tg32"]
    pp_tokens = [row["token_ids"] for row in rows if row["kind"] == "pp512"]
    assert all(tokens == tg_tokens[0] for tokens in tg_tokens)
    assert all(tokens == pp_tokens[0] for tokens in pp_tokens)
    assert smoke_tokens == tg_tokens[0][:4]

    final_stats = json.loads((WORKER / "worker-shutdown.stats.json").read_text())["lane-cpu"]
    assert final_stats["requests"] == sum(row["events"] for row in rows)
    assert final_stats["assignments"] == sum(row["assignments"] for row in rows)
    assert final_stats["failures"] == 0
    assert final_stats["backend_kind"] == "ggml_cpu"
    assert final_stats["memory_footprint_bytes"] == POOL_BYTES
    assert final_stats["cache_stats"] is None

    assert "Speed: 1000Mb/s" in (RUN / "network-link-head.txt").read_text()
    assert "Speed: 1000Mb/s" in (WORKER / "network-link-worker.txt").read_text()
    assert "expert-box.example dev eno1 src expert-box.example" in (
        RUN / "network-link-head.txt").read_text()
    assert "expert-box.example dev eno1 src expert-box.example" in (
        WORKER / "network-link-worker.txt").read_text()
    worker_build = (WORKER / "worker-build-provenance.txt").read_text()
    assert "GGML_CUDA:BOOL=OFF" in worker_build
    assert "GGML_AVX2:BOOL=OFF" in worker_build
    assert "GGML_BMI2:BOOL=OFF" in worker_build
    assert "libcuda" not in worker_build and "libggml-cuda" not in worker_build
    assert "verified=30720 mismatches=0" in (
        WORKER / "shard-hash-verification.txt").read_text()
    provenance = json.loads((WORKER / "shard-provenance.json").read_text())
    assert provenance["manifest_sha256"] == provenance["manifest_sidecar"]
    assert provenance["shard_count"] == provenance["manifest_shard_count"] == 30_720
    assert provenance["shard_file_bytes"] == provenance["manifest_shard_bytes"] == 234_077_552_640
    assert provenance["missing_count"] == provenance["size_mismatch_count"] == 0

    pp = [row["throughput_tps"] for row in rows if row["kind"] == "pp512"]
    tg = [row["throughput_tps"] for row in rows if row["kind"] == "tg32"]
    monitor = monitor_window()
    stock_pp, stock_tg = 10.41, 4.96
    summary = {
        "status": "PASS",
        "framing": "preliminary/WIP semi-worst-case remote bound; not a high-bound claim",
        "topology": {
            "head": "a-second-box GPU0 V100; dense/attention/KV on GPU0",
            "worker": "worker-box system RAM + ggml_cpu; P100 excluded",
            "transport": "REOP TCP over eno1, negotiated 1000Mb/s full duplex",
            "placement": "layers 0..59, experts 0..511 on one remote CPU lane",
        },
        "source_revision": "d710458f6414754988b846f39b8f595f0ea88b6a",
        "upstream_pin": "152d337fadb93c2a099653c4072d5512c92c5bfd",
        "swarm_sha256": "38da60eeedc5a122b045a5ddee7b3416d0536908d20b50321e47c3d61fe6ded2",
        "head_sha256": "4c9f34d57ddcbc91c852566da39580a1e3855c17a7b0553f574886524abcf6ba",
        "worker_library_sha256": "ed6a91aa7422c38fa3a61ea355c5ed2183093b3c5a08e2a3ae834e2f8b66ccf8",
        "pp512": {
            "repetitions_tps": pp,
            "mean_tps": statistics.mean(pp),
            "sample_sd_tps": statistics.stdev(pp),
            "stock_mean_tps": stock_pp,
            "delta_vs_stock_percent": (statistics.mean(pp) / stock_pp - 1) * 100,
        },
        "tg32": {
            "repetitions_tps": tg,
            "mean_tps": statistics.mean(tg),
            "sample_sd_tps": statistics.stdev(tg),
            "stock_mean_tps": stock_tg,
            "delta_vs_stock_percent": (statistics.mean(tg) / stock_tg - 1) * 100,
        },
        "correctness": {
            "cells": len(rows),
            "events": sum(row["events"] for row in rows),
            "assignments": sum(row["assignments"] for row in rows),
            "failures": 0,
            "telemetry_drops": 0,
            "mode": "wire",
            "tg32_token_streams_identical": True,
            "smoke_matches_tg32_prefix": True,
        },
        "residency": {
            "worker_backend": "ggml_cpu",
            "memory_footprint_bytes": POOL_BYTES,
            "effective": "prefault",
            "partial": False,
            "cache": None,
            "p100_measurement_max_memory_mib": monitor["p100_max_memory_mib"],
            "p100_measurement_max_gpu_util_percent": monitor["p100_max_gpu_util_percent"],
            "p100_compute_processes": 0,
        },
        "network": monitor,
        "nic_counter_caveat": {
            "rx_dropped_delta_by_cell": {row["cell"]: row["worker_rx_dropped_delta"] for row in rows},
            "tx_dropped_delta_by_cell": {row["cell"]: row["worker_tx_dropped_delta"] for row in rows},
            "interpretation": "eno1 RX-drop counter rose slightly; TCP/REOP correctness remained exact and telemetry drops were zero",
        },
        "rows": rows,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    fields = [
        "cell", "kind", "throughput_tps", "prefill_ms", "decode_ms", "per_token_ms",
        "events", "assignments", "worker_rx_bytes", "worker_tx_bytes",
        "worker_rx_mbps_active", "worker_tx_mbps_active", "worker_rx_dropped_delta",
        "worker_tx_dropped_delta", "head_gpu_max_memory_mib", "head_gpu_max_util_percent",
        "worker_p100_memory_mib", "worker_p100_compute_processes", "worker_backend",
        "worker_pool_bytes", "worker_residency", "mode", "telemetry_drops", "rc",
    ]
    with (ROOT / "results.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "status": summary["status"],
        "pp512": summary["pp512"],
        "tg32": summary["tg32"],
        "events": summary["correctness"]["events"],
        "assignments": summary["correctness"]["assignments"],
        "network": summary["network"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
