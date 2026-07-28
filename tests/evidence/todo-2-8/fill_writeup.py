#!/usr/bin/env python3
"""todo-2-8: fill the writeup result placeholders from the committed raw evidence.

Reads spillway/raw.jsonl (mode -> per_token_ms) and ff/<cell>/reps.txt, computes
mean +/- sample-sd over rc==0 non-warmup reps, and substitutes __PLACEHOLDER__ tokens
in the research writeup. Honest: counts only present rc==0 reps, prints n.
"""
import json, statistics as st, sys, os, re

REPO = "/path/to/speedwagon"
EV = f"{REPO}/tests/evidence/todo-2-8"
DOC = f"{REPO}/_sahltt/research/2026-07-17-todo-2-8-spillway-comparison.md"

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    mean = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return mean, sd, len(vals), 1000.0 / mean if mean else 0.0

def fmt_ms(s):
    return "NO DATA" if not s else f"{s[0]:.1f} ± {s[1]:.1f}"

def fmt_ts(s):
    return "—" if not s else f"{s[3]:.1f}"

def fmt_n(s):
    return "0" if not s else str(s[2])

# --- spillway ---
sp = {}
raw = f"{EV}/spillway/raw.jsonl"
if os.path.exists(raw):
    rows = [json.loads(l) for l in open(raw) if l.strip()]
    for m in ("local", "matched", "all40"):
        v = [r["per_token_ms"] for r in rows
             if r["mode"] == m and not r["tag"].startswith("warmup")
             and r["rc"] == 0 and r.get("per_token_ms") is not None]
        sp[m] = stats(v)

# --- ff (coresidency reps.txt: one ms/tok per line, NA allowed) ---
def ff_reps(cell):
    p = f"{EV}/ff/{cell}/reps.txt"
    if not os.path.exists(p):
        return None
    v = [float(x) for x in open(p).read().split() if x not in ("", "NA")]
    return stats(v)

ff_floor = ff_reps("B1-floor")
ff_naive = ff_reps("B0-naive")

sub = {
    "__FF_FLOOR__": fmt_ms(ff_floor), "__FF_FLOOR_TS__": fmt_ts(ff_floor), "__FF_FLOOR_N__": fmt_n(ff_floor),
    "__FF_NAIVE__": fmt_ms(ff_naive), "__FF_NAIVE_TS__": fmt_ts(ff_naive), "__FF_NAIVE_N__": fmt_n(ff_naive),
    "__SP_LOCAL__": fmt_ms(sp.get("local")), "__SP_LOCAL_TS__": fmt_ts(sp.get("local")), "__SP_LOCAL_N__": fmt_n(sp.get("local")),
    "__SP_MATCHED__": fmt_ms(sp.get("matched")), "__SP_MATCHED_TS__": fmt_ts(sp.get("matched")), "__SP_MATCHED_N__": fmt_n(sp.get("matched")),
    "__SP_ALL40__": fmt_ms(sp.get("all40")), "__SP_ALL40_TS__": fmt_ts(sp.get("all40")), "__SP_ALL40_N__": fmt_n(sp.get("all40")),
}

if "--print" in sys.argv:
    for k, v in sub.items():
        print(f"{k} = {v}")
    sys.exit(0)

doc = open(DOC).read()
for k, v in sub.items():
    doc = doc.replace(k, v)
open(DOC, "w").write(doc)
print("filled:", ", ".join(f"{k}={v}" for k, v in sub.items()))
