# todo-2-15 g-ffsw — gate disposition record (human ruling 2026-07-12)

**Ruling (human, 2026-07-12, remote-control session, verbatim: "Call 1 - fuzz
acceptable"):** the `run_gate.sh --mode real` verdict
**`DIVERGENT-AWAITING-ADJUDICATION` is DISPOSED-ACCEPTED** — the productized
`ggml_cpu` worker's gate divergences are accepted numerics fuzz, per the T12
DISPOSITION precedent and on the corrected facts in this directory's
`verdict.md` **CORRECTION addendum** (the disposition basis of record; the
original narrative's retracted phrasings do not carry).

**The facts the ruling rests on** (verified independently by review-2, review-3,
and the Codex decorrelated passes — `_sahltt/todos/todo-2-15/review-3.md`,
`codex-review-2.md`):

- B-samebox **5/8 MATCH** (p1/p3/p5/p7/p8) + 3 in-envelope; A-canary **2/8
  MATCH** (p3/p7) + 6 in-envelope; **zero out-of-envelope rows; zero halts**;
  hygiene PASS; produced by the unmodified committed gate framework.
- **Verdict-class at-or-better than the disposed T12 baseline:** MATCH sets
  identical to T12 gate-2.1; T12 additionally had 3 out-of-envelope/halted rows
  (p4-A, p4-B, p6-B) vs 0 here. Cross-framework *numeric* row comparisons are
  retracted (the envelope classifier evolved between T12 and now).
- The A-side divergence signatures reproduce T12's committed rows **at token
  level** (p1: pos 18, 4936→39978; p5: pos 9, 5423→44712; p8: pos 2,
  29438→2610) — the residual divergence is the pre-existing probe-vs-oracle
  platform relationship, not the seam or the worker. Top-5 margins differ from
  T12's rows; no byte-equality claim is part of this disposition.

**Consequence:** the G-FFSW gate leg is CLOSED-ACCEPTED; the productized
`ggml_cpu` worker stands ship-gate-disposed on the same footing as the T12/T13
pytorch baseline. No framework refinement was needed (unlike T12/T13 — ADR-008
applied as-is, zero rule changes).

**Related rulings, same session:** the split40 token-level G-BYTE assert is
**deferred-attached to todo-2-1** (run when clinical profiling stages the
40-layer split; rider on the 2-1 row); **ADR-009 is RATIFIED by the human**
(install posture — see `_sahltt/adr/adr-009-source-build-two-artifact-posture.md`).
