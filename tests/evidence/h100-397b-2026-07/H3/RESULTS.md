# H3 cell group — the granularity-dividend showcase (expert-ID vs whole-layer tiering)

**Date:** 2026-07-25 · H100 box · frozen prompts · greedy seed 42 · n=5 + 1 warmup · authoritative rates.

## The three columns
| Column | realization | VRAM tier | granularity | pp512 tok/s | tg32 tok/s |
|---|---|---|---|---|---|
| **(a) Speedwagon expert-ID** | hottest ~160/512 experts **by ID within every layer** in H100 VRAM (9,600 experts, resident **73,138,176,000 B ≈ 68.1 GiB** on CUDA0 — placement witness); RAM tail on same-box CPU worker | **expert-ID within layer** (all 60 layers tiered) | fine | **61.29 ± 0.43** | **10.49 ± 0.13** |
| **(b) stock whole-layer** (`--n-cpu-moe 44`, = H2(c+) free-peak) | hottest **16 whole layers** (all 512 experts each) to VRAM (~69.5 GiB), rest CPU | whole-layer | coarse | **44.14 ± 0.15** | **25.57 ± 0.19** |
| **(c) stock no-tier** (`--n-cpu-moe 60`, = H2(c)) | 0 experts on GPU | none | — | **34.93 ± 0.07** | **21.48 ± 0.06** |

All: first tokens `[220]` / `[846,198,3710,…]` (cross-impl equality), SESSION mode=wire seq_published=60(pp)/1920(tg), **drops=0**.

## The dividend test (a vs b) — SPLIT RESULT, stated honestly
- **Prefill: the expert-ID granularity dividend SURVIVES — (a) 61.29 vs (b) 44.14 = +38.9%** (inside the pre-registered +25–50% band, prediction #1). Batched prefill amortizes the 60-intercept seam toll over 512 tokens, so the finer capture (hottest experts across ALL 60 layers into HBM3) beats whole-layer placement that "wastes" VRAM on an entire layer's 512 experts to get its hot handful.
- **Decode: the dividend does NOT survive — (a) 10.49 vs (b) 25.57 = −59%.** Per-token decode is **toll-bound**: the unfixed ~60 Python intercepts/token dominate the budget regardless of where experts live (cf. H2(a) all-RAM decode 9.73 → H3(a) expert-ID decode only 10.49, i.e. moving ~80% of assignments into fast HBM3 barely moved decode, because expert-serve was never the decode bottleneck — the toll is). Stock carries no per-intercept toll, so its whole-layer decode is fast.

**This is the sharpest, most honest finding of the campaign:** on datacenter silicon the granularity dividend is a **prefill** phenomenon (toll amortized) and is **erased on decode** by the unfixed seam toll (the human accepted the toll unfixed precisely so this shows). The README must present the split, not average it away.

## Capture / calibration caveat (spec §5)
The hot roster was calibrated from the retained profiling **c2-heatmap** (sparse: 6,356 nonzero (layer,expert) entries of 30,720), hottest-160/512-per-layer with expert-ID ascending tie-break. Design-target assignment-capture ~75–85%; this is **in-sample** (calibrated and evaluated on the same routing family) — no out-of-sample placement-quality claim is made. The VRAM residency (9,600 experts, 68.1 GiB) is the hard placement proof; the assignment-capture fraction for THIS run's tokens is not separately re-measured here.

## Granularity expressiveness (the qualitative claim, quantified)
Stock **cannot express** expert-ID placement: `-ot`/`--n-cpu-moe` are whole-tensor/whole-layer only. (a) tiers 9,600 hottest experts spread across all 60 layers into 68 GiB; (b) can only put 16 entire layers (16×512 experts) into ~69 GiB for the same budget — a strictly coarser use of identical VRAM. That expressiveness gap is real and is what buys the prefill dividend; it cannot buy back the decode toll. True distributed `-ot`+RPC = topology not possible (single box).

## Load-phase timing (issue-14)
H3(a) worker startup: cpu RAM-tail (~154 GiB) prefault ~7 min + repack ~13 min; gpu tier read ~67 GiB + VRAM load (`nbytes_resident=73138176000`, residency mode=legacy on the ggml_cuda lane) ~5 min; total ~25 min. Per-rep bank re-hash skipped via D-h100-1 (bank verified by both workers' loads + create-meta-package).
