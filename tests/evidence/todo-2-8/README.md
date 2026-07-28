# tests/evidence/todo-2-8 — spillway comparison (FF seam vs stock llama.cpp RPC)

External-validation comparison for the era-2 T19 row. Full analysis:
`_sahltt/research/2026-07-17-todo-2-8-spillway-comparison.md`.

**The comparison.** Same-box, same model (`Qwen3.5-35B-A3B-Q4_K_M`, sha `ac15eef4…`), same quant,
same **17-token** prompt (`p4-longdecode`), n_predict 128 (127 timed decodes), threads 16, n=7,
process-restart-per-rep, 1 warmup, interleaved cycles. Decode ms/tok is the metric.

> **gap-fix-1 (2026-07-17)** re-measured the stock legs after review-1 (REJECT). Two fixes:
> (a) `-no-cnv` on every stock rep — the pass-1 cells ran WITHOUT it, so a chat template wrapped
> the prompt into conversation mode (25-tok, "interactive mode on"); `-no-cnv` restores the raw
> 17-tok completion FF sees (`cnv=0` asserted per rep). (b) no mlock on either side — the stock
> default `use_mlock=false` matches the FF transcript `use_mlock=0`; `MLOCK=0` passes NO mlock
> flag (pass-1 stock ran `--mlock`, the mismatch). A **pass-2 confirm (R1)** added the `ngl2`
> cell; a **pass-3 confirm** corrected its labeling (blk.39 + the OUTPUT layer = only one
> repeating layer) and added `ngl3` (`-ngl 3` = blk.38 + blk.39 + output — two repeating layers,
> the nearest expressible analogue by repeating-layer count; every `-ngl` tail carries the output
> layer, `llama-model.cpp:1307`). The gap-fix driver is `spillway_besteffort.sh`; evidence under
> `spillway-besteffort/`. **The pass-1 `spillway/` tree is retained as a labeled artifact** (the
> placement-bled `matched` cell, 1289 ms/tok — superseded, not deleted). Witness scope: the
> gap-fix witnesses carry rc inline; the 24 pass-1 witnesses carry argv+shas only, with per-rep
> rc in `spillway/raw.jsonl`.

- **FF leg** — the todo-2-11 shipped disjoint-pin driver (`tests/integration/coresidency_cell.sh`)
  over the gate21-ggml swarm (layers 10+25 intercepted → real `ggml_cpu` ff-worker over REOP ipc).
  `B1-floor` = disjoint-pinned (headline FF cell); `B0-naive` = unpinned (co-residency footgun).
  Evidence under `ff/` (committed pass-1; not re-run under gap-fix-1 — the fix was stock-side).
  NB: ff-head reports ms/tok = elapsed/128 but times 127 decodes → normalize ×128/127 in analysis.
- **SPILLWAY leg** — `spillway_besteffort.sh` (this dir): stock `/path/to/stock-b9867` @ `152d337f`
  (b9867), `build-rpc/` (`-DGGML_RPC=ON`), `llama-completion -no-cnv` + `ggml-rpc-server`. Modes:
  `local` (`-ngl 0`), `matched` (blocks 10+25 forced via `-ot`; best-effort `CFG` sweep), `all40`
  (whole model, `-ngl 99`), `ngl3`/`ngl2` (`-ngl 3`/`-ngl 2`, the nearest expressible tail
  shapes). Evidence under `spillway-besteffort/`.

## Files
- `spillway_besteffort.sh` — gap-fix-1 driver (`-no-cnv`, `MLOCK`/`CFG`/`TAG_OFFSET` env, cnv-guard).
- `spillway_cell.sh` — pass-1 driver (retained for provenance).
- `spillway-besteffort/raw.jsonl` — final reps, all four modes (mode, cfg, rc, per_token_ms, eval_runs, cnv).
- `spillway-besteffort/probes.jsonl` — the matched-shape config sweep (base/nkvo/noop/nkvo_noop; n=2).
- `spillway-besteffort/summary.txt` — final stats + normalization + config-sweep verdict + confounds.
- `spillway-besteffort/<mode>/<tag>/witness.txt` — per-rep: argv + binary/model shas + rc inline + tail.
- `spillway-besteffort/gate-transcript.txt` — the PN-8 gate transcript at the packet's end HEAD
  (rc + gated HEAD in the header; `gate-transcript-superseded-1c70881.txt` is the earlier pass-2
  run, retained labeled).
- `spillway/…` — pass-1 artifact (labeled, superseded).
- `ff/verdict.json`, `ff/summary.txt`, `ff/<cell>/…` — FF-leg evidence (coresidency driver, pass-1).
- `logs/` — run logs.

## Reproduce
```
# spillway leg (gap-fix-1) — long cells chunked across invocations for the bash 600s cap:
REPS=7 WARMUPS=1 MODES="local all40" CFG=base MLOCK=0 \
  bash tests/evidence/todo-2-8/spillway_besteffort.sh tests/evidence/todo-2-8/spillway-besteffort
# tail cells (nearest expressible shapes): MODES=ngl3 (or ngl2), same discipline
MODES=ngl3 REPS=7 WARMUPS=1 CFG=base MLOCK=0 bash .../spillway_besteffort.sh <out>
# matched (forced placement) in <=2-rep chunks appending to the same raw.jsonl (TAG_OFFSET numbers reps):
MODES=matched REPS=1 WARMUPS=1 TAG_OFFSET=0 CFG=base MLOCK=0 bash .../spillway_besteffort.sh <out>
MODES=matched REPS=2 WARMUPS=0 TAG_OFFSET=1 CFG=base MLOCK=0 bash .../spillway_besteffort.sh <out>  # ...rep2,3
# config sweep (why base is best-effort): CFG in {base,nkvo,noop,nkvo_noop}, MODES=matched, n=2
# FF leg (needs the gate21-ggml 21 GB split, outside git)
bash tests/integration/coresidency_cell.sh --only-cells "B0-naive B1-floor" \
  --reps 7 --warmups 1 --n-predict 128 --evidence tests/evidence/todo-2-8/ff
```
Honest-measurement: every rep (incl. crashes, rc=134) is in `raw.jsonl`/`probes.jsonl`; the summary
counts only rc==0 non-warmup reps and states n. `-ngl` cannot target non-contiguous blocks 10+25
(`llama-model.cpp:1282`; `-ngl 3`/`-ngl 2` measure the nearest expressible tail shapes instead),
so the FF 2-of-40 expert-FFN shape has no faithful stock-RPC expression.
