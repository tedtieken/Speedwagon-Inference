"""todo-2-3b — build the evidence packet from ab_harness raw.jsonl (plan §4b).

Reads the raw per-cell-rep records, computes per-cell load-time distributions, extracts the
2-3a engagement proof (locked bytes / VmLck / prefaulted / drop / major faults / swap), and
runs the PRE-DECLARED dispersion-ratio bootstrap CIs + claim verdicts. Writes packet.json and
a human-readable packet.md. Honest by construction: a cell with FAILED assertions or too few
successful reps is reported as such, never dropped silently; a NULL dispersion result is stated
as NULL.

    uv run python tests/todo_2_3b_analyze.py <raw.jsonl> <out_dir>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import todo_2_3b_stats as S

# The pre-declared comparisons. (candidate, baseline, purpose).
BASELINE = "cold-legacy"
RESIDENCY_CELLS = ["cold-prefault", "cold-mlock-required", "cold-mlock-required+drop"]


def load_raw(path):
    cells = defaultdict(list)      # cell -> [record dict]
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cells[row["cell"]].append(row)
    return cells


def cell_load_us(rows):
    """Successful (rc==0, load_ok) load_us reps for a cell."""
    return [r["record"]["load_us"] for r in rows
            if r["rc"] == 0 and r["record"].get("load_ok") is True]


def engagement(rows):
    """Representative engagement proof for a cell (from the first successful rep) + variation flag."""
    succ = [r["record"] for r in rows if r["rc"] == 0 and r["record"].get("load_ok")]
    if not succ:
        return None
    rec = succ[0]
    res = rec["residency"]
    locked = sorted({r["residency"]["locked_bytes"] for r in succ})
    vmlck = sorted({r["residency"]["vmlck_kb"] for r in succ})
    return {
        "requested": res["requested"],
        "effective": res["effective"],
        "eligible_bytes": res["eligible_bytes"],
        "locked_bytes": res["locked_bytes"],
        "prefaulted_bytes": res["prefaulted_bytes"],
        "vmlck_kb": res["vmlck_kb"],
        "drop_after_load_effective": res["drop_after_load_effective"],
        "drop_bytes": res["drop_bytes"],
        "residency_apply_us": res["elapsed_us"],
        "majflt_delta_range": [min(r["faults"]["majflt_delta"] for r in succ),
                               max(r["faults"]["majflt_delta"] for r in succ)],
        "minflt_delta_range": [min(r["faults"]["minflt_delta"] for r in succ),
                               max(r["faults"]["minflt_delta"] for r in succ)],
        "pswpin_delta_range": [min(r["swap"]["pswpin_delta"] for r in succ),
                               max(r["swap"]["pswpin_delta"] for r in succ)],
        "pswpout_delta_range": [min(r["swap"]["pswpout_delta"] for r in succ),
                                max(r["swap"]["pswpout_delta"] for r in succ)],
        # plan §4b smaps_rollup attestation (representative rep; -1 if the kernel lacks the file).
        "smaps_rollup_rss_kb": rec.get("smaps_rollup", {}).get("rss_kb"),
        "smaps_rollup_pss_kb": rec.get("smaps_rollup", {}).get("pss_kb"),
        "locked_bytes_distinct": locked,
        "vmlck_kb_distinct": vmlck,
        "n_success": len(succ),
    }


def build(raw_path, out_dir):
    cells = load_raw(raw_path)
    packet = {"source": raw_path, "baseline": BASELINE, "cells": {}, "comparisons": {}}

    reps_us = {}
    for cell, rows in cells.items():
        us = cell_load_us(rows)
        reps_us[cell] = us
        n_total = len(rows)
        n_fail = sum(1 for r in rows if r["rc"] != 0)
        packet["cells"][cell] = {
            "load_us": S.summarize(us),
            "raw_load_us": us,
            "n_reps_total": n_total,
            "n_reps_failed_assertion_or_load": n_fail,
            "engagement": engagement(rows),
        }

    # --- causal premise: cold-legacy vs warm-legacy location shift (does cold move LOAD time?) ---
    if reps_us.get("cold-legacy") and reps_us.get("warm-legacy"):
        cold = S.summarize(reps_us["cold-legacy"])
        warm = S.summarize(reps_us["warm-legacy"])
        packet["comparisons"]["causal_premise_cold_vs_warm"] = {
            "cold_mean_us": cold["mean"], "warm_mean_us": warm["mean"],
            "delta_mean_us": cold["mean"] - warm["mean"],
            "ratio_mean": cold["mean"] / warm["mean"] if warm["mean"] else None,
            "note": "cold-legacy vs warm-legacy: a positive delta_mean_us means cold I/O "
                    "measurably moves LOAD wall-time (the causal premise the modes act on).",
        }

    # --- the pre-declared dispersion claim rule: each residency cell vs cold-legacy baseline ---
    if reps_us.get(BASELINE) and len(reps_us[BASELINE]) >= 2:
        base = reps_us[BASELINE]
        for cand in RESIDENCY_CELLS:
            if not reps_us.get(cand) or len(reps_us[cand]) < 2:
                packet["comparisons"][f"{cand}_vs_{BASELINE}"] = {"error": "insufficient reps"}
                continue
            block = {}
            for measure in ("stdev", "variance", "mad", "cv"):
                block[measure] = S.claim_variance_reduced(reps_us[cand], base, measure)
            packet["comparisons"][f"{cand}_vs_{BASELINE}"] = block

        # --- F2: the NULL's SENSITIVITY (MDE). Self-report the minimum detectable stdev-ratio at
        #     n=len(baseline), so a NULL reads "no reduction DETECTED at this power", never "no
        #     reduction exists". Computed by the SAME claim rule via Monte-Carlo (both review lanes'
        #     power analyses land in the concordant 0.4-0.5 band). ---
        if len(base) >= 2:
            packet["sensitivity_mde"] = S.mde_stdev_ratio(base, target_power=0.80)

    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "packet.json"), "w") as f:
        json.dump(packet, f, indent=2)

    write_md(packet, os.path.join(out_dir, "packet.md"))
    return packet


def write_md(packet, path):
    L = []
    L.append("# todo-2-3b — cold/warm A/B evidence packet\n")
    L.append(f"Source: `{packet['source']}`  ·  baseline cell: `{packet['baseline']}`\n")

    L.append("## Per-cell load-time distribution (ExpertSet::load wall-clock, ms)\n")
    L.append("| cell | n | mean | stdev | CV | MAD | p50 | p95 | p99 | min | max |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for cell, c in packet["cells"].items():
        d = c["load_us"]
        if d["n"] == 0:
            L.append(f"| {cell} | 0 (all failed) | — | — | — | — | — | — | — | — | — |")
            continue
        ms = lambda v: f"{v/1000.0:.2f}"
        L.append(f"| {cell} | {d['n']} | {ms(d['mean'])} | {ms(d['stdev'])} | "
                 f"{d['cv']:.4f} | {ms(d['mad'])} | {ms(d['p50'])} | {ms(d['p95'])} | "
                 f"{ms(d['p99'])} | {ms(d['min'])} | {ms(d['max'])} |")
    L.append("")

    L.append("## Engagement proof (2-3a residency witness + kernel counters)\n")
    L.append("| cell | effective | locked bytes | VmLck kB | prefaulted | drop bytes | "
             "residency apply µs | majflt Δ | pswpin Δ |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for cell, c in packet["cells"].items():
        e = c["engagement"]
        if not e:
            L.append(f"| {cell} | (no successful load) | — | — | — | — | — | — | — |")
            continue
        L.append(f"| {cell} | {e['effective']} | {e['locked_bytes']:,} | {e['vmlck_kb']} | "
                 f"{e['prefaulted_bytes']:,} | {e['drop_bytes']:,} | {e['residency_apply_us']:.1f} | "
                 f"{e['majflt_delta_range']} | {e['pswpin_delta_range']} |")
    L.append("")

    cp = packet["comparisons"].get("causal_premise_cold_vs_warm")
    if cp:
        L.append("## Causal premise — does cold I/O move LOAD wall-time?\n")
        L.append(f"- cold-legacy mean: {cp['cold_mean_us']/1000:.2f} ms")
        L.append(f"- warm-legacy mean: {cp['warm_mean_us']/1000:.2f} ms")
        L.append(f"- **delta (cold − warm): {cp['delta_mean_us']/1000:.2f} ms** "
                 f"(ratio {cp['ratio_mean']:.2f}×)")
        L.append(f"- {cp['note']}\n")

    mde = packet.get("sensitivity_mde")
    if mde:
        L.append("## Sensitivity of the NULL — minimum detectable effect (MDE)\n")
        r = mde["mde_stdev_ratio"]
        L.append(f"- At n={mde['n']}, the pre-declared rule (upper 95% CI < 1) DETECTS a stdev-ratio "
                 f"reduction only down to **≈{r if r is not None else 'n/a'}** at "
                 f"{int(mde['target_power']*100)}% power (Monte-Carlo, seeded).")
        L.append("- A NULL therefore means **no reduction was DETECTED at this power**, NOT that no "
                 "reduction exists. A moderate 20–30% tightening (ratio 0.7–0.8) would NOT be "
                 "detected at this n. Concordant with both review lanes (~0.4–0.5 true ratio @ 80%).")
        L.append("- Power curve (true stdev-ratio → power): "
                 + ", ".join(f"{p['true_ratio']:.2f}:{p['power']:.2f}" for p in mde["power_curve"]))
        L.append("")

    L.append("## Pre-declared claim rule — dispersion ratio (candidate / cold-legacy baseline)\n")
    L.append("Rule: \"variance reduced\" ONLY IF the upper 95% bootstrap-CI bound of the "
             "dispersion ratio < 1. A CI straddling 1 is a NULL result — read as *no reduction "
             "DETECTED* (see the MDE above), never *no reduction exists*.\n")
    for key, block in packet["comparisons"].items():
        if not key.endswith(f"_vs_{packet['baseline']}"):
            continue
        L.append(f"### {key}")
        if "error" in block:
            L.append(f"- {block['error']}\n")
            continue
        L.append("| measure | ratio (point) | 95% CI | verdict |")
        L.append("|---|---|---|---|")
        for measure, r in block.items():
            L.append(f"| {measure} | {r['point']:.3f} | "
                     f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['verdict']} |")
        L.append("")

    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: todo_2_3b_analyze.py <raw.jsonl> <out_dir>", file=sys.stderr)
        sys.exit(2)
    p = build(sys.argv[1], sys.argv[2])
    print(json.dumps({"cells": list(p["cells"].keys()),
                      "comparisons": list(p["comparisons"].keys())}, indent=2))
