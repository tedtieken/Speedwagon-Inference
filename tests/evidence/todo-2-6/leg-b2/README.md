# todo-2-6 leg (b) increment b-2 — DS2 VRAM residency + the matched TRIPLE K-sweep (V-b2a..d)

Substrate (re-derived at pickup, R-3): DS2 = DeepSeek-V2-Lite-Chat.Q4_K_M.gguf, sha256
`5d33e5f045c7a03351c319aafc8afdad94b69d07bb68f36dc9bb5af340b343a4` (matches the packet §6);
26 MoE layers (1..26) × 64 experts, hidden 2048, inter 1408, top_k 6, silu; Q4_K gate/up +
Q8_0 down; 1664 shards (8.9G) staged dev → the-reference-workstation `/mnt/storage/ffseam-2-6/splits/DS2-shards`.
Harness: D-158 — dev ff-head `--facts` (injected plan; prefill-LOCAL head so ONLY decode
dispatches) → one the-reference-workstation `ff-worker-cpp` over tcp :5755-57; cells differ ONLY in worker
compute. Driver: `tests/integration/run_t26_b2_sweep.sh`; derivation:
`tests/integration/derive_t26_b2.py` → `sweep-derived.json`.

## V-b2a — residency proof (whole-set-or-fail, D-b3)
`sweep/G/worker-bringup.txt` + `sweep/G/nvidia-smi-post-load.txt`:
- **1664 experts / 26 layers loaded WHOLE into CUDA0** — `nbytes_resident ≈ 9527.4 MB`
  (worker witness), nvidia-smi **9344 MiB** for the worker process (of 24576) — inside the
  packet's 9–10.5 GB estimate; **no E-b2** (no OOM). Buffer plain, `repack_available=false`,
  device echoed CUDA0 (D-b4 declared).
- Load wall (page-cached shards): ~6 s (first-ever cold load earlier in the increment:
  well under 2 min). The D-b4/issue-4 contrast in one line: the SAME set on the CPU cell
  loads `buffer=repack repack_available=true` (Q4_K gate/up repacked; DS2's Q8_0 down
  stays plain per the D-151 probe) — on the device lane the whole question vanishes.

## V-b2b — correctness before speed (K=1, C0 legs; verdicts AS PRODUCED)
Prompt p4-longdecode (18 DS2 tokens), 256 greedy tokens, per cell ×2 reps + 8 supp reps.
- **Determinism (engine==engine, byte-exact language allowed):** every cell's C0 is
  rep-to-rep **byte-identical** (G: rep1==rep2; C: rep1==rep2; N: rep1==rep2).
- **vs the committed 2-4 STOCK oracle** (`tests/evidence/todo-2-4/oracle/DS2` — a genuine
  Reference-A stock-b9867 reference, per the coordinator's F-a2 guidance; comparison run
  via compare_oracle, worker-locality remote):
  - cell G (CUDA): **A = DIVERGENT-IN-ENVELOPE-ESCALATED**, halt=False
  - cell C (CPU): **A = DIVERGENT-IN-ENVELOPE-ESCALATED**, halt=False (IDENTICAL verdict)
  - Reference-B note: `--probe` was pointed at the same stock dir (no independent same-box
    probe exists for DS2), so the B row is DEGENERATE (B==A) and its
    "OUT-OF-ENVELOPE-REPORTED" label carries no information (margin envelope collapses when
    probe==oracle); B is report-only under D-092 remote locality anyway. Labeled per
    lesson-33: ONE genuine reference class (stock oracle A).
  - Anatomy (first-divergence framing): BOTH worker cells flip at **position 7** with the
    SAME replacement token (2130 vs oracle 413; oracle token RANK-2 in the run top-5 —
    in-top5, no halt) → a SEAM-vs-STOCK near-tie flip, cell-independent — the known 2-4
    E-ORACLE class re-observed, NOT introduced by the CUDA lane. G and C then separate at
    **position 11**: a rank-1/2 swap at a near-tie (top-1 margins 0.375 / 0.115 logits;
    each cell's token in the other's top-5) — the e2e face of the E-b4 device class,
    consistent with the b-0 calibration (abs ~3e-4-scale kernel deltas flip only near-ties).
  - **No absent-from-top-5 anywhere; no STOP fired.** DIVERGENT-class rows go to human
    disposition at GATE B per ADR-008 (the G-FFSW precedent), not to a tolerance bump.
- N-cell tokens are garbage-by-design (zero compute) — DECLARED, excluded from correctness.

## V-b2c — the matched TRIPLE K-sweep (D-b7): numbers as derived
Per-intercept RTT p50 (dispatcher-side wall: dispatch + compute + recombine), pooled over
main (2 cycles) + supplementary (8 F-cycles) reps, warm (first-2 intercepts/rep dropped,
R-7); K = rows/verify-pass via `--spec-mode replay --spec-k K` against each cell's OWN C0
(forced-draft accept≡1 within-cell — matched K-shape across cells incl. null). Full table:
`sweep-derived.json`. DS2 replay TAINTS early at K>1 (B-3 batch-shape near-tie flips at
~pos 11-13, `spec-summary.txt` per rep) — F-legs are short; the supplementary cycles
restore sample depth (every sampled intercept is a true K-row intercept; taint stops the
run, it does not corrupt timing).

### Per-intercept RTT p50 (ms) vs K — pooled (n = warm intercepts in the pool)

| K | **N (null = transport)** | **C (ggml CPU, repack)** | **G (ggml CUDA0, plain)** |
|---|---|---|---|
| 1  | 1.18 (n=13256) | 1.36 (n=13256) | 1.60 (n=13256) |
| 2  | 1.85 (n=760)   | 2.23 (n=1540)  | 2.36 (n=5440)  |
| 4  | 3.17 (n=240)   | 3.86 (n=760)   | 3.60 (n=1020)  |
| 8  | 5.37 (n=240)   | 6.98 (n=500)   | 5.89 (n=500)   |
| 16 | 9.86 (n=240)   | 14.30 (n=240)  | 10.35 (n=760)  |

Fitted per-extra-row marginal b (least squares over p50 vs K):
**N = 574 µs/row, C = 859 µs/row, G = 577 µs/row.**

### The decomposition (cell − N)(K), µs at p50
| K | C − N | G − N |
|---|---|---|
| 1  | 188  | 420 |
| 2  | 371  | 508 |
| 4  | 684  | 431 |
| 8  | 1615 | 524 |
| 16 | 4439 | 486 |

**(C − N) grows ≈ linearly with K** (compute marginal ≈ **285 µs/row**; direct fit of
(C−N) vs K: 284.7, R² 0.980 — genuinely linear); **(G − N) is FLAT** (~470 µs constant,
K-independent — launch/H2D overhead; compute marginal ≈ **3 µs/row — approximately zero
at the resolution of this sweep** [codex GATE-B M3: no CI/bootstrap was computed; the
figure subtracts slopes fitted to separately pooled medians]). The GPU cell's total
marginal EQUALS the transport marginal (577 ≈ 574 µs/row). Fit quality (both GATE-B
reviews, now on record): p50-vs-K R² = 0.9991 (N) / 0.9988 (C) / 0.9989 (G);
leave-one-K-out slopes stable (N 567–595, C 800–863, G 568–606 µs/row); p95 slopes are
also transport-shaped (N 688 / C 1036 / G 672 µs/row over K≥2) — no contrary tail.

### E-b3 VERDICT: **H-REFUTED — CONFIGURATION-SCOPED** (the pre-declared headline class)
**Scope (F-R1; human caveat 2026-07-13 + GATE-B-measured facts, BINDING on all roadmap
language):** the refuted claim is "GPU-at-batch-K adds throughput **in this
configuration**", namely:
- **(a) the wire:** LAN tcp dev→the-reference-workstation, the-reference-workstation NIC **measured 2.5GbE**. At that rate the
  raw ~16 KB/row round-trip serializes in ~53 µs/row — ~10× under the measured
  574 µs/row transport marginal, i.e. the marginal is framing/marshal/stack-dominated
  (coherent with Era-1's wire-vs-framing split).
- **(b) the PCIe link:** the 3090 sits on a **measured x4 link** (device max x16;
  gen4-capable, gen down-trains at idle). Robustness note (reviewer-derived): x4-gen4
  per-row transit for the ~16 KB/row H2D+D2H ≈ **2–4 µs/row ≈ the measured (G−N)
  ~3 µs/row** — the DECOMPOSITION arithmetic is robust to link width; the scope note
  guards roadmap language, not the numbers.
- **(c) serialization:** one-intercept-in-flight (the v0 design; the human's "forced
  single thread regime"). Under serialization RTT = transport + compute — exactly why a
  flat (G−N) pins the G marginal to the transport marginal; with pipelining/overlap the
  calculus changes.

**NOT refuted (named live configurations):** faster wire (todo-2-2 NICs), x16 PCIe,
pipelined/overlapped intercepts (roadmap EVENTUALLY, ex-2-7), co-located head+GPU over
ipc (no wire).

Within that scope: the hypothesis "Era-1's batch-K marginal is compute-bound" is
REFUTED — the marginal is **TRANSPORT-DOMINATED** (N's own 574 µs/row is ~2/3 of the
CPU-cell total 859 and ≈ ALL of the GPU-cell total 577). The (C−N) compute share is real
(285 µs/row, 33% of C's marginal) and the GPU flattens it ((G−N) flat at ~470 µs,
~3 µs/row marginal) — what remains after the GPU is the wire+framing path: **in this
configuration GPU-at-batch-K buys only the compute share (measured 28% total-RTT
reduction at K=16: 14.30 → 10.35 ms; 16% at K=8), and further batch-K leverage lies in
TRANSPORT.** The H-CONFIRMED sub-clause "the GPU flattens the compute marginal" is
itself validated by the same numbers — the instrument's secondary datum (consistent with
the V-b0f isolation prediction: CUDA ~17.9 vs CPU ~127.5 µs/row/layer, committed file).

Control fidelity (T24 C0 discipline): no prior DS2-tcp-the-reference-workstation baseline exists — this IS
the first; the K=1 control's token streams are byte-identical rep-to-rep per cell (a
determinism witness) and the K1 pools are deep (n=13256/cell). Cross-era COHERENCE (not
reproduction — codex GATE-B minor): C cell K1 p50 1.36 ms vs T24's 3.5-40L 1.21 ms and
N 1.18 vs T27's ~1.3–1.6 ms estimate are plausible-consistency framings across different
models/topologies, not a strict reproduction control. N-cell K=1 per-rep p50 spread is
wide (rep-1 1313 vs rep-2 950 µs; C and G tight: 1358/1372, 1577/1619) — the pooled
1176 is honest but carries that timing spread (the noisy-host asterisk covers the
class). Honest-numbers: p50s over pooled interleaved reps; single-box single-session;
2-1 owns clinical numbers. Guard counts (30/30, 96/96) are RUN-INTEGRITY witnesses, not
statistical sample-size assurance — intercepts are nested within a handful of sessions.

### Three-number frame (R-4), C0 (K=1) per-token
per-intercept p50: N 1.18 / C 1.36 / G 1.60 ms. per-token-TESTED (256 greedy tokens,
26 intercepts/tok): N ~43–52 / C ~53 / G ~58.5–63 ms/tok (rep spread quoted). All-26-MoE
DS2 IS fully deployed for this model — TESTED == FULLY-DEPLOYED here (no extrapolation).
At K=8 the measured per-token drops to ~28–34 ms/tok on ALL cells including null — the
batch-K per-token win itself is mostly WIRE AMORTIZATION (fewer round-trips per token),
the same H-REFUTED story from the per-token angle.

### V-b2d — 3.5 split40 partial-residency secondary cell: **DECLARED-NOT-RUN**
(optional, declared-droppable per the test plan; the DS2 primary answered the instrument's
question; the 3.5-curve tie-in adds a comparability note only — deferred to the GATE-B
agenda if the human wants it.)

## Guards + layout
Main sweep: **30/30 guard_ok=1**; supplementary F-cycles: **96/96 guard_ok=1**
(`sweep/guards.jsonl` + `sweep/supp-guards.jsonl`; rc=0, zero error frames, intercepts ==
n_passes×26 exactly, spec-aware). First sweep attempt (ghost head) DISCARDED and
documented: prefill dispatched 26 prompt-length-row intercepts per rep into the K pools —
the driver now uses the prefill-local head (D-158).

Committed distillate (R-1; REPRODUCIBLE from this tree — codex GATE-B M1 discharged):
`sweep-derived.json` (the pooled derivation), per-cell bringup + nvidia-smi witnesses,
C0 rep-1 tokens/top5/latency per cell, per-rep latency+spec-summary for every leg, ALL
F-leg events.jsonl (the K>1 wire substrate), the N-cell C0 rep-1 events.jsonl (raw
sample), **and the K=1 per-intercept duration streams for every C0 rep of every cell**
(`C0/main-rep-*/rtt-us.txt` — the documented reduction: one duration per line in µs,
seq order, recipe = (intercept_end_ns − intercept_start_ns)/1000, no warm-drop at
extraction; derive_t26_b2.py reads events.jsonl or rtt-us.txt interchangeably and
accepts rep-*/main-rep-*/supp-rep-* dir names). VERIFIED: running the committed
`derive_t26_b2.py --evid <this sweep dir>` reproduces the headline EXACTLY
(N/C/G = 573.86/858.60/576.82 µs/row; C−N 284.74; G−N 2.96; K=1 pools n=13256).
Raw/bulky (full C0 events for C/G, first-attempt tree):
`/path/to/scratch/t2-6/raw-b2/` + consoles under `/path/to/scratch/t2-6/`.
PN-8 note (codex minor): ci.sh's own declared-skips counter covers STAGE skips only —
the 9 pytest device skips are named in the leg-b1 verbose evidence and were executed on
the-reference-workstation, but the gate's tally does not represent pytest skips.
