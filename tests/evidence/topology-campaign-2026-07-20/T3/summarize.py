#!/usr/bin/env python3
"""Derive T3 timing, routing, and residency witnesses from raw evidence."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
STOCK_PP = 10.41
STOCK_TG = 4.96
T2_PP = 13.789133
T2_TG = 3.007026


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def parse_success(name: str, hot: dict[int, set[int]]) -> dict[str, object]:
    d = RUN / name
    err = (d / "run.err").read_text(errors="replace")
    ev = events(d / "events.jsonl")
    tokens = (d / "tokens.txt").read_text().splitlines()
    pm = re.search(r"PREFILL_MS ([0-9.]+) prompt_tokens=([0-9]+)", err)
    dm = re.search(r"DECODE_MS ([0-9.]+) n_predict=([0-9]+)", err)
    sess = re.search(r"SESSION mode=(\w+) seq_published=(\d+) drops=(\d+)", err)
    gpu_req = cpu_req = gpu_assign = cpu_assign = 0
    for event in ev:
        gpu_n = sum(expert in hot[event["layer_idx"]] for expert in event["expert_ids"])
        cpu_n = len(event["expert_ids"]) - gpu_n
        gpu_req += gpu_n > 0
        cpu_req += cpu_n > 0
        gpu_assign += gpu_n
        cpu_assign += cpu_n
    return {
        "name": name,
        "rc": int((d / "rc.txt").read_text()),
        "tokens": len(tokens),
        "events": len(ev),
        "successes": sum(event["success"] for event in ev),
        "mode": sess.group(1) if sess else None,
        "published": int(sess.group(2)) if sess else None,
        "drops": int(sess.group(3)) if sess else None,
        "prefill_ms": float(pm.group(1)) if pm else None,
        "prompt_tokens": int(pm.group(2)) if pm else None,
        "decode_ms": float(dm.group(1)) if dm else None,
        "n_predict": int(dm.group(2)) if dm else None,
        "gpu_requests": gpu_req,
        "cpu_requests": cpu_req,
        "gpu_assignments": gpu_assign,
        "cpu_assignments": cpu_assign,
        "token_prefix": ",".join(tokens[:8]),
    }


def rate(row: dict[str, object], kind: str) -> float:
    if kind == "pp":
        return int(row["prompt_tokens"]) / (float(row["prefill_ms"]) / 1000)
    return int(row["n_predict"]) / (float(row["decode_ms"]) / 1000)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def witness_count(path: Path) -> int:
    text = path.read_text(errors="replace")
    match = re.search(r'dispatch_witness=\{"mirror_count":(\d+)', text)
    if not match:
        raise RuntimeError(f"missing dispatch witness in {path}")
    return int(match.group(1))


def main() -> None:
    hot_payload = json.loads((ROOT / "hotset.json").read_text())
    hot = {int(layer): set(ids) for layer, ids in hot_payload["layers"].items()}
    names = [
        "smoke",
        *[f"pp512-ub1-r{i}" for i in range(1, 4)],
        *[f"tg32-r{i}" for i in range(1, 7)],
    ]
    rows = [parse_success(name, hot) for name in names]

    print("cell\trc\ttokens\tevents\tsuccesses\tmode\tdrops\trate_tok_s\tgpu_requests\tcpu_requests\tgpu_assignments\tcpu_assignments\ttoken_prefix")
    for row in rows:
        kind = "pp" if str(row["name"]).startswith("pp512") else "tg"
        print(
            f"{row['name']}\t{row['rc']}\t{row['tokens']}\t{row['events']}\t{row['successes']}\t"
            f"{row['mode']}\t{row['drops']}\t{rate(row, kind):.6f}\t{row['gpu_requests']}\t"
            f"{row['cpu_requests']}\t{row['gpu_assignments']}\t{row['cpu_assignments']}\t{row['token_prefix']}"
        )

    expected_gpu = sum(int(row["gpu_requests"]) for row in rows)
    expected_cpu = sum(int(row["cpu_requests"]) for row in rows)
    observed_gpu = witness_count(RUN / "gpu.log")
    observed_cpu = witness_count(RUN / "cpu.log")
    assert (expected_gpu, expected_cpu) == (observed_gpu, observed_cpu)

    pp_rows = [row for row in rows if str(row["name"]).startswith("pp512")]
    cold_tg = [row for row in rows if row["name"] in {"tg32-r1", "tg32-r2", "tg32-r3"}]
    warm_tg = [row for row in rows if row["name"] in {"tg32-r4", "tg32-r5", "tg32-r6"}]
    pp_mean, pp_sd = mean_sd([rate(row, "pp") for row in pp_rows])
    cold_mean, cold_sd = mean_sd([rate(row, "tg") for row in cold_tg])
    warm_mean, warm_sd = mean_sd([rate(row, "tg") for row in warm_tg])

    pp_gpu = sum(int(row["gpu_assignments"]) for row in pp_rows)
    pp_total = pp_gpu + sum(int(row["cpu_assignments"]) for row in pp_rows)
    tg_gpu = sum(int(row["gpu_assignments"]) for row in cold_tg + warm_tg)
    tg_total = tg_gpu + sum(int(row["cpu_assignments"]) for row in cold_tg + warm_tg)

    print("\ncomparison\tstock_tok_s\tt2_tok_s\tt3_mean_tok_s\tt3_sd\tdelta_vs_stock_percent\tdelta_vs_t2_percent")
    print(f"pp512-ub1-constrained\t{STOCK_PP:.6f}\t{T2_PP:.6f}\t{pp_mean:.6f}\t{pp_sd:.6f}\t{(pp_mean / STOCK_PP - 1) * 100:.3f}\t{(pp_mean / T2_PP - 1) * 100:.3f}")
    print(f"tg32-initial\t{STOCK_TG:.6f}\t{T2_TG:.6f}\t{cold_mean:.6f}\t{cold_sd:.6f}\t{(cold_mean / STOCK_TG - 1) * 100:.3f}\t{(cold_mean / T2_TG - 1) * 100:.3f}")
    print(f"tg32-postwarm\t{STOCK_TG:.6f}\t{T2_TG:.6f}\t{warm_mean:.6f}\t{warm_sd:.6f}\t{(warm_mean / STOCK_TG - 1) * 100:.3f}\t{(warm_mean / T2_TG - 1) * 100:.3f}")
    print(f"\nrouting_coverage\tgpu_assignments\ttotal_assignments\tpercent")
    print(f"pp512-ub1\t{pp_gpu}\t{pp_total}\t{pp_gpu / pp_total * 100:.6f}")
    print(f"tg32\t{tg_gpu}\t{tg_total}\t{tg_gpu / tg_total * 100:.6f}")
    print(f"\nmirror_reconciliation\texpected\tobserved")
    print(f"gpu\t{expected_gpu}\t{observed_gpu}")
    print(f"cpu\t{expected_cpu}\t{observed_cpu}")

    failure = RUN / "pp512-b512-failure"
    failure_err = (failure / "run.err").read_text(errors="replace")
    print("\nbatched_prefill_failure")
    print(f"rc\t{(failure / 'rc.txt').read_text().strip()}")
    print(f"events\t{len((failure / 'events.jsonl').read_text().splitlines())}")
    print(f"cpu_nonuniform_error\t{int('n_assignments=4095 not a positive multiple of n_tokens=512' in failure_err)}")
    print(f"gpu_nonuniform_error\t{int('n_assignments=1025 not a positive multiple of n_tokens=512' in (RUN / 'gpu.log').read_text(errors='replace'))}")


if __name__ == "__main__":
    main()
