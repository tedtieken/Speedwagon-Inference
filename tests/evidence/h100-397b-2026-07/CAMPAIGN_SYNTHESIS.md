# H100 397B campaign — synthesis + predictions scorecard

**Box:** vast.ai 1×H100 80GB HBM3, Xeon Platinum 8480+ (Sapphire Rapids, 26c/52t, AVX-512, no AMX), 442 GiB DDR5, 576 GiB overlay, CUDA 13.0/sm_90. **Model:** Qwen3.5-397B-A17B Q4_K_M (byte-identical to the frozen R720 source; origin `lmstudio-community/Qwen3.5-397B-A17B-GGUF`). **Both engines built native-CUDA** (CPU ISA matched — no R720 asymmetry). Frozen prompts, greedy seed 42, n=5 + 1 warmup, authoritative rates (stock: llama-server timings; seam: ff-head PREFILL_MS/per_token_ms). All seam cells: SESSION mode=wire, drops=0, cross-impl token equality `[220]`/`[846,198,3710,…]`.

## The measured matrix (mean ± sample SD, n=5)
| Cell | Column | pp512 tok/s | tg32 tok/s |
|---|---|---|---|
| **H2** degenerate full-residency | (a) Speedwagon all-RAM (IPC) | **49.06 ± 0.70** | **9.73 ± 0.28** |
| | (c) plain stock `--n-cpu-moe 60` | 34.93 ± 0.07 | 21.48 ± 0.06 |
| | (b) distributed `-ot`+RPC | — topology not possible (single box) — | |
| **H2(c+)** stock free-peak sweep | stock `--n-cpu-moe 44` (peak; 16 layers GPU) | 44.14 ± 0.15 | 25.57 ± 0.19 |
| **H3** granularity showcase | (a) Speedwagon expert-ID (9,600 exp, 68 GiB VRAM) | **61.29 ± 0.43** | **10.49 ± 0.13** |
| | (b) stock whole-layer (= c+ N=44, 16 layers, ~27% cap) | 44.14 ± 0.15 | 25.57 ± 0.19 |
| | (c) stock no-tier (= H2c) | 34.93 ± 0.07 | 21.48 ± 0.06 |

## The two headline findings (honest, split)
1. **Speedwagon wins PREFILL everywhere, including vs stock's free-peak.** Seam pp512: H2(a) 49.06, H3(a) **61.29** — both beat stock's best swept prefill (44.14). Expert-ID tiering adds **+38.9% pp over stock whole-layer** (H3 a vs b). Mechanism: batched prefill amortizes the 60-intercept toll over 512 tokens; the seam's parallel expert dispatch + finer HBM3 capture then dominate.
2. **Stock wins DECODE everywhere; the granularity dividend is ERASED on decode by the unfixed seam toll.** Seam tg32: H2(a) 9.73, H3(a) 10.49 — moving ~80% of assignments into HBM3 (H3a) barely beat all-RAM (H2a), because per-token decode is **toll-bound** (~60 Python intercepts/token), not expert-serve-bound. Stock (no toll) decodes at 21.48 (no-tier) → 25.57 (free-peak), **+144% over the best seam decode**. The human accepted the toll unfixed precisely so this shows; it is shown, not buried.

## Pre-registered predictions scorecard (§3, locked before cell 1)
| Prediction | Predicted | Measured | Verdict |
|---|---|---|---|
| **#1 Granularity dividend survives but compresses** (H3 a vs b: +20–30% tg / +25–50% pp) | +25–50% pp, +20–30% tg | **pp +38.9% ✓**, **tg −59% ✗** | **SPLIT**: survives on prefill (in-band), REVERSED on decode. Model under-weighted the toll's decode dominance. |
| **#2 Stock wins degenerate full-residency decode (H2)** (stock +40–55% tg) | H2c ~19 / H2a ~13 tg (stock +40–55%) | H2c 21.48 / H2a 9.73 (**stock +121%**) | **DIRECTION ✓, magnitude larger** — the unfixed toll is heavier than the 0.3 ms/intercept model (decode ≈ toll-dominated). |
| **#3 Datacenter NVMe collapses capacity penalty (H6)** | H6 ≈ H2(a) resident (~9–13 tg) | NOT RUN (see below) | pending |
| RAM-serve was the binding decode term | RAM co-dominant | **toll dominant** (H3a≈H2a decode despite 80% VRAM capture) | model correction: on this DDR5 box the seam **toll**, not RAM serve, binds decode |
| pp512 magnitudes | seam ~18–55 | seam 49–61 | above band (datacenter prefill faster than modeled) |

**Net model correction (paper-worthy):** at datacenter decode rates the per-intercept **Python-serve toll** — not RAM bandwidth and not expert-placement granularity — is the dominant decode term. The dividend is a **prefill** phenomenon here. This directly motivates todo-3-1 (toll fix) as the lever that would let the decode dividend appear.

## What this CAN / CANNOT claim
- CAN: datacenter three-column rows (H2, H3) with n=5; the prefill dividend (+38.9%, expressiveness-quantified: stock cannot place by expert-ID); the honest decode loss shown against stock's *free-peak*; "same physics, faster silicon" (both engines lift ~3–5× over R720, story shape invariant).
- CANNOT: no blanket winner (preliminary, one box/model/quant/trace); no resident-floor claim from any capacity cell; H3 capture is in-sample (c2-trace calibrated); cross-impl token equality recorded not gated; cut-container NOT byte-identical to R720 (v2→v3) — comparisons at weight level only; ISA matched this campaign (not a confounder direction).

## Provenance & integrity
Source: 7/7 parts byte-exact (per-part + both whole-source aggregates reproduced; `provenance/`). Cut: 30,720 shards + head, SPLIT_EXIT=0 (manifest v3; head/content ids differ from R720 by schema, source weights identical). Builds: stock `llama-server 3036b77b…`, seam `ff-head a339d763…` / `libffkggml b6da8ace…`. Lab harness D-h100-1 skipped only a redundant per-rep bank re-hash (banks verified by worker prefault + create-meta-package; ff-head compute/wire untouched).

## GPU-hours (running tally)
Box first accessed 2026-07-25 17:57 UTC. Campaign phases: preflight+download ~0.3h, builds ~0.5h (parallel), cut ~0.6h, H2 group (incl. seam ~23min loads) ~1.2h, H2(c+) sweep ~0.5h, H3 group (meta-pkg ~13min + worker load ~25min + reps) ~1.2h. **Elapsed to end of H3 ≈ 5.5 GPU-hours.** Load/repack phases dominate wall-clock (issue-14 datum); measured compute is a small fraction.
