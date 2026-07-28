# G-FFSW — run_gate --mode real vs the productized ggml_cpu worker (todo-2-15, iteration 2)

**Executed 2026-07-12 (review-1 gap-fix action 1). Verdict as produced by the framework:
`DIVERGENT-AWAITING-ADJUDICATION` (exit 1, halt=False) — recorded honestly, NOT dressed
green. Awaiting human disposition under the T12 precedent (see below).**

## What ran

`tests/integration/run_gate.sh --mode real` — the full 8-prompt ship-gate driver — against
the **packaged Python `ff-worker` hosting the `ggml_cpu` backend** (the productized
`ff::kggml` kernel via the `libffkggml` ctypes facade). Verbatim T12/T13 knob set: gate21-ggml
split (layers 10,25 intercept, prefill-local pass 1), Reference A = `tests/reference/oracle`
(the-reference-workstation stock b9867), Reference B = `tests/evidence/t12-pass1/probe` (same-box baseline) +
probe-supplement, accumulator appended, `--intercept-timeout-ms 60000`, `--local-node
dev-worker`, quiet box. Worker locality: same-cpu (Reference B holds halt authority).

**This is the concrete retirement of T23's "run_gate NOT usable (no FFSW in cpp worker) →
run_profile only": the full gate DRIVE now works against the productized worker** — FFSW
plan-sync, 8/8 prompts to tokens, per-prompt `plan ACCEPTED` + `hello_seen` transcript
(control-transcript.yaml), 14→510 telemetry events per prompt, teardown hygiene PASS
(no leaked ipc paths).

## The comparison result (floor-0 framework: NEVER PASS on fuzz)

| prompt | B-samebox | A-canary |
|---|---|---|
| p1-basic | **MATCH** | in-envelope |
| p2-medium | in-envelope | in-envelope |
| p3-longprefill | **MATCH** | **MATCH** |
| p4-longdecode | in-envelope | in-envelope |
| p5-code | **MATCH** | in-envelope |
| p6-multilingual | in-envelope | in-envelope |
| p7-repeat | **MATCH** | **MATCH** |
| p8-bos | **MATCH** | **MATCH*** |

(*p8-bos A diverges in-envelope at position 2 — the identical row T12 recorded.)

- **Zero out-of-envelope rows. Zero halts.** All divergences in-envelope, escalated per the
  framework's deliberate vocabulary (exit 0 requires exact MATCH on BOTH references ×8 —
  never achieved by ANY real-mode gate in the project's history; A-side carries same-box vs
  the-reference-workstation platform numerics by construction).
- **Strictly at-or-better than the human-disposed T12 pytorch baseline on every row:** T12
  gate-2.1 (same split shape, same references) scored B 5/8 MATCH + A 2/8 MATCH **with 3
  out-of-envelope rows** (p4 A+B halted at 0.403/0.088, p6-B halted); this gate scores the
  identical MATCH pattern **with 0 out-of-envelope rows** (worst in-envelope margin 0.26
  p4-A vs T12's 0.40 halt).
- **Corroboration of seam fidelity:** on every B=MATCH prompt (p1/p5/p8) the A-side
  divergence rows are IDENTICAL to T12's committed rows (same first_divergent_position,
  same tokens, same margins) — i.e. the gate stream is byte-equal to the committed same-box
  probe there, and the residual A divergence is precisely the pre-existing probe-vs-oracle
  platform relationship, not the seam or the worker.
- The B in-envelope rows (p2/p4/p6) reproduce the same-prompts pattern the human already
  adjudicated as accepted numerics fuzz in `tests/evidence/t12-pass1/DISPOSITION.md`
  ("28 in-envelope / B-side divergences ... disposed SATISFIED").

## Disposition status

Per the framework (`compare_oracle.py`: "an HONEST divergence, escalated, not a FAIL") and
the T12 precedent, in-envelope gate verdicts are the human's to dispose. **Escalated: this
gate's divergent-class rows await the same disposition ruling** — the evidence here is the
input. Nothing in this record claims CLEAN-GREEN.

Files: `summary.yaml` (verdict + per-prompt metrics), `control-transcript.yaml` (G2/G5),
`run/p*/` (tokens/top5/events/latency per prompt), `rss.yaml`, `rtt.yaml`,
`session-hygiene.yaml`, `stamp.yaml`, `logs/p*.{out,err}` +
`logs/worker-dev-worker-transcript.txt` (renamed from .log per the C-5 convention).

---

## CORRECTION addendum (2026-07-12, iteration 3 — dispose from THIS section)

The narrative above predates two review corrections (`_sahltt/todos/todo-2-15/review-2.md`
§R2-F1/R2-F2 and `codex-review-1.md` MINOR-3). Per append-only discipline the original text
stands unedited; **the human should dispose on the corrected facts below**, which supersede
the specific phrasings cited:

1. **p8-bos A-side is `DIVERGENT-IN-ENVELOPE-ESCALATED`, not a MATCH.** The table row
   "**MATCH***" with its footnote is a misrendering — p8-A diverges in-envelope at
   position 2, exactly as T12's committed p8-A row does. Corrected A-canary tally is
   unchanged: 2/8 MATCH (p3, p7) + 6 in-envelope.
2. **"Strictly at-or-better than T12 on every row" holds at VERDICT-CLASS level only.**
   True: the B-MATCH set {p1,p3,p5,p7,p8} and A-MATCH set {p3,p7} are identical to T12's,
   and T12's committed summary has 3 rows classified out-of-envelope under its
   then-current framework (p4-A 0.4032, p4-B 0.0875, p6-B margin-unknowable) vs 0 here.
   Retracted: the numeric gloss comparing this gate's worst in-envelope margin (0.26)
   against T12's 0.40 halt — the envelope classifier evolved between T12 and now, so
   cross-framework numeric comparison is not valid evidence.
3. **The "Corroboration of seam fidelity" bullet is corrected to TOKEN level** (review-2
   R2-F1, the correction of record): `MATCH` is token-ID-sequence sha equality, not
   top-5-value byte equality. What the committed bytes support: on every B=MATCH prompt
   the gate's token stream equals the committed probe token stream exactly, and the A-side
   divergence *signature* reproduces T12's at token level (p1: pos 18, 4936→39978; p5:
   pos 9, 5423→44712; p8: pos 2, 29438→2610). The dist-side top-5 margins DIFFER from
   T12's rows (p1-A 0.1057 vs 0.1703 with ref_pick_dist_rank 1 vs 2; p5-A 0.0532 vs
   0.0386; p8-A 0.0950 vs 0.0959) — the top-5 values are NOT byte-equal, and byte-equality
   to the probe is unproven (the probe committed no top-5 on MATCHED prompts). The
   phrases "byte-equal to the committed same-box probe" and "same margins" are RETRACTED
   (byte-exact language is reserved for executed engine==engine comparisons). The
   disposition-relevant conclusion survives in its corrected form: the residual A
   divergence is the pre-existing probe-vs-oracle platform relationship **at token
   level**, not the seam or the worker.

Unchanged and re-verified by both reviews: verdict `DIVERGENT-AWAITING-ADJUDICATION`
(exit 1, honestly escalated, never dressed green); B 5/8 MATCH + 3 in-envelope; A 2/8
MATCH + 6 in-envelope; zero out-of-envelope rows; zero halts; hygiene PASS; produced by
the unmodified committed gate framework.
