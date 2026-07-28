#!/usr/bin/env python3
"""Derive T2 matched-cell rates and witnesses from preserved raw artifacts."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATCHED = ROOT / "seam" / "matched-ngl99"
DIAGNOSTIC = ROOT / "seam" / "diagnostic-ngl60"
STOCK_PP = 10.41
STOCK_TG = 4.96


def parse_run(path: Path) -> dict[str, object]:
    err = (path / "run.err").read_text(errors="replace")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    tokens = (path / "tokens.txt").read_text().splitlines()
    rc = int((path / "rc.txt").read_text())
    pm = re.search(r"PREFILL_MS ([0-9.]+) prompt_tokens=([0-9]+)", err)
    dm = re.search(r"DECODE_MS ([0-9.]+) n_predict=([0-9]+)", err)
    session = re.search(r"SESSION mode=(\w+) seq_published=(\d+) drops=(\d+)", err)
    spans_ms = [(e["intercept_end_ns"] - e["intercept_start_ns"]) / 1e6 for e in events]
    return {
        "name": path.name,
        "rc": rc,
        "tokens": len(tokens),
        "events": len(events),
        "success": sum(e["success"] for e in events),
        "prefill_ms": float(pm.group(1)) if pm else None,
        "prompt_tokens": int(pm.group(2)) if pm else None,
        "decode_ms": float(dm.group(1)) if dm else None,
        "n_predict": int(dm.group(2)) if dm else None,
        "mode": session.group(1) if session else None,
        "published": int(session.group(2)) if session else None,
        "drops": int(session.group(3)) if session else None,
        "intercept_sum_ms": sum(spans_ms),
        "intercept_mean_ms": statistics.mean(spans_ms),
        "token_prefix": ",".join(tokens[:8]),
    }


def rate(row: dict[str, object], kind: str) -> float:
    if kind == "pp":
        return int(row["prompt_tokens"]) / (float(row["prefill_ms"]) / 1000)
    return int(row["n_predict"]) / (float(row["decode_ms"]) / 1000)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    pp = [parse_run(MATCHED / f"pp512-r{i}") for i in range(1, 4)]
    tg_pre = [parse_run(MATCHED / f"tg32-r{i}") for i in range(1, 4)]
    tg_matched = [parse_run(MATCHED / f"tg32-r{i}") for i in range(4, 7)]
    profile = parse_run(MATCHED / "tg32-r7-profile")
    ngl60 = [parse_run(DIAGNOSTIC / f"tg32-r{i}") for i in range(1, 4)]

    print("cell\trep\trc\ttokens\tevents\tsuccess\tmode\tdrops\trate_tok_s\tintercept_mean_ms\tintercept_sum_ms\ttoken_prefix")
    for cell, rows, kind in [
        ("diagnostic-ngl60-tg32", ngl60, "tg"),
        ("matched-ngl99-pp512", pp, "pp"),
        ("matched-ngl99-tg32-pre-pp", tg_pre, "tg"),
        ("matched-ngl99-tg32-post-pp", tg_matched, "tg"),
        ("matched-ngl99-tg32-profile", [profile], "tg"),
    ]:
        for row in rows:
            print(
                f"{cell}\t{row['name']}\t{row['rc']}\t{row['tokens']}\t{row['events']}\t"
                f"{row['success']}\t{row['mode']}\t{row['drops']}\t{rate(row, kind):.6f}\t"
                f"{row['intercept_mean_ms']:.6f}\t{row['intercept_sum_ms']:.3f}\t{row['token_prefix']}"
            )

    pp_mean, pp_sd = mean_sd([rate(x, "pp") for x in pp])
    tg_mean, tg_sd = mean_sd([rate(x, "tg") for x in tg_matched])
    best = max(tg_matched, key=lambda x: rate(x, "tg"))
    outside_per_token = (float(best["decode_ms"]) - float(best["intercept_sum_ms"])) / int(best["n_predict"])
    print("\ncomparison\tstock_tok_s\tseam_mean_tok_s\tseam_sd\tdelta_percent")
    print(f"pp512\t{STOCK_PP:.6f}\t{pp_mean:.6f}\t{pp_sd:.6f}\t{(pp_mean / STOCK_PP - 1) * 100:.3f}")
    print(f"tg32\t{STOCK_TG:.6f}\t{tg_mean:.6f}\t{tg_sd:.6f}\t{(tg_mean / STOCK_TG - 1) * 100:.3f}")
    print(f"\nbest_post_pp_tg32\t{rate(best, 'tg'):.6f}")
    print(f"best_intercept_ms_per_token\t{float(best['intercept_sum_ms']) / int(best['n_predict']):.6f}")
    print(f"best_outside_intercept_ms_per_token\t{outside_per_token:.6f}")


if __name__ == "__main__":
    main()
