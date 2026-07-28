# H2(c+) — stock `--n-cpu-moe` free-peak mini-sweep

**Date:** 2026-07-25 · Purpose (human + physics-peak law): H2(c) all-CPU is stock's BASELINE, not its peak — with ~70 GB free HBM stock's own optimum is a partial GPU offload. This sweep finds the strongest-stock bar a skeptic would find, so the README cites stock at its best (T3-s lesson: never cite a rival's sub-peak as their floor).

Stock native-CUDA, `-ngl 99 --fit off --mmap -b 512 -ub 512 -np 1 -t 26 -tb 26`, frozen prompts, greedy. `--n-cpu-moe N` keeps N layers' routed experts on CPU; the other (60−N) go to H100 VRAM. Bracket = single measured rep; peak re-run at n=5. Per-point VRAM residency = placement witness.

## Sweep (single rep + n=5 at peak)
| --n-cpu-moe | layers on GPU | pp512 tok/s | tg32 tok/s | VRAM (MiB) | note |
|---|---|---|---|---|---|
| 60 (=H2c baseline, n=5) | 0 | 34.93 ± 0.07 | 21.48 ± 0.06 | ~8,400 | all experts CPU |
| 52 | 8 | 39.11 | 22.24 | 40,275 | |
| 48 | 12 | 41.87 | 22.46 | 55,187 | |
| **44 (PEAK, n=5)** | **16** | **44.14 ± 0.15** | **25.57 ± 0.19** | **69,505** | **stock free-peak** |
| 40 | 20 | OOM (rc=1) | OOM | — | VRAM guard tripped (~78 GB experts + head > 80 GB) |

## Peak: `--n-cpu-moe 44` (n=5)
- **pp512: 44.14 ± 0.15 tok/s**, **tg32: 25.57 ± 0.19 tok/s**, VRAM ~69.5 GB (16 GPU expert layers + dense head + KV), first tokens `[220]` / `[846,198,3710,…]`.

## Reading vs the H2 seam column
- Even stock's **best prefill (44.14)** is **below the Speedwagon all-RAM prefill (49.06)** — the seam prefill advantage survives against stock's free-peak.
- Stock free-peak **decode (25.57)** beats the Speedwagon all-RAM decode (9.73) by **+163%** — the honest full-residency decode loss is *wider* against stock's best config (as expected: stock uses the free HBM the degenerate seam cell does not).
- This is the "stock, best swept config" bar the README table cites (skeptic-proof). The capacity-matched stock `-ot` comparison (placement matched to our tier bytes — the granularity comparison) is the H3 group.

VRAM guard honesty: N=40 OOM'd on load (recorded, not fiddled); the peak N=44 is the deepest offload that fits.
