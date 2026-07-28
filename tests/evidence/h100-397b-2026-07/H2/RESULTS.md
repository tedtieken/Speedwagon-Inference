# H2 cell group — degenerate full-residency (all experts resident)

**Date:** 2026-07-25 · H100 box · frozen prompts (pp512 `d601ce0d`, tg `[27]` `670671cd`) · greedy seed 42 · n=5 measured + 1 excluded warmup · authoritative rates (server `timings` for stock; ff-head `PREFILL_MS`/`per_token_ms` for seam).

## Results (mean ± sample SD, n=5)
| Column | pp512 tok/s | tg32 tok/s | first tokens | wire/witness |
|---|---|---|---|---|
| **(a) Speedwagon** all-RAM (same-box IPC, prefault, cache-off) | **49.06 ± 0.70** | **9.73 ± 0.28** | pp `[220]`, tg `[846,198,3710,…]` | SESSION mode=wire, seq_published=60 (pp)/1920 (tg), **drops=0** |
| **(c) plain stock** `--n-cpu-moe 60` | **34.93 ± 0.07** | **21.48 ± 0.06** | pp `[220]`, tg `[846,198,3710,…]` | llama-server authoritative timings |
| (b) distributed `-ot`+RPC | — | — | — | **topology not possible (single box)** |

## Reading
- **Prefill (pp512): Speedwagon WINS +40.5%** (49.06 vs 34.93). Batched prefill dispatches all experts to the same-box CPU worker (repacked q4_K_8x8, 26 threads) in parallel with the head's GPU dense/attn — faster than stock's inline expert compute on this DDR5/Sapphire box.
- **Decode (tg32): stock WINS +120.8%** (21.48 vs 9.73). This is the **predicted honest loss (#2)**: full residency gives the seam no capture advantage to pay for its per-intercept toll, and at datacenter decode rates the 60-intercept toll is a large fraction of a small decode budget. Shown, not buried. (The measured gap is *larger* than the pre-registered ~+40–55%: the unfixed Python-serve toll is heavier than the 0.3 ms/intercept model — an input for the toll re-estimate, not a config error.)
- **Correctness:** cross-implementation token equality (seam == stock) on BOTH the pp512 first token `[220]` and the full tg decode stream `[846,198,3710,…]` — recorded, not a silent gate (backend arithmetic can differ, but here it matches).

## Cross-R720 comparability caveat
Weight-level comparable to R720 T2/T2-s (identical source bytes); NOT cut-container comparable (manifest v2→v3, see `provenance/cut.md`). R720 anchors: T2-s stock pp512 10.51 / tg32 5.00; T2 seam pp512 13.79 / tg32 3.01. Datacenter lifts both engines ~3–5× on the same physics shape.

## Load-phase timing datum (issue-14; per-cell first-class)
Seam (a) worker startup on the H100 box (Sapphire Rapids, AVX-512):
- **prefault read** ~8 min (~475–500 MB/s from the overlay; 234,042,163,200 B routed-expert bank into page cache; residency witness `prefaulted_bytes=234042163200`, `effective=prefault`, `elapsed_us≈1.06e6` for the madvise/prefault marking itself).
- **repack** ~15 min (q4_K → q4_K_8x8 CPU layout, 150 tensor repacks across 60 layers, single-threaded).
- **total worker startup ≈ 23 min** (one-time per cell; does NOT affect the measured tok/s). Stock (c) llama-server load ≈ 204 s (mmap, no repack of routed experts to a CPU-fused layout in the same way; GPU dense load).
Config note: repack ON is our honest CPU-serve speed (physics-peak); stock keeps its native path — both engines at their own peak. Skip-flag D-h100-1 removed a redundant per-rep bank re-hash (NOT part of load; see the decision entry).

## Provenance
- Stock: `provenance/builds.md` (llama-server `3036b77b…`). Seam: ff-head `a339d763…`, libffkggml `b6da8ace…`; swarm `swarm-h2a.yaml` (all-cpu, n_shared=1); meta-package `pkg-h2a`. Per-rep bank re-hash skipped via D-h100-1 (bank verified by worker prefault + create-meta-package).
