# H100 397B campaign — pre-registered predictions

**Timestamped:** 2026-07-25 (UTC), **BEFORE cell 1** (physics-discipline: predict then score).
**Source:** spec §3 (`_sahltt/todos/todo-2-47/h100-397b-campaign-spec.md`). These are locked; the CAMPAIGN_SYNTHESIS scorecard scores measured-vs-predicted against exactly these numbers.

## Equation (single H100 box, no hops)
`t_token = t_dense + t_gpu_experts + t_ram_misses + t_seam_toll` [ms]

## H100 constants (central; range)
| Term | H100 central | Basis |
|---|---|---|
| HBM3 GPU expert serve | ~2.35 TB/s eff (3.35 TB/s ×0.7) | vendor × GEMV-eff |
| VRAM | 80 GB | H100 spec |
| **RAM serve (effective)** | **~90 GB/s (50–150)** | DDR5 8–12ch × R720 ~30% STREAM-eff — **biggest uncertainty; measurement #1 resolves it** |
| **Seam toll / intercept** | **~0.3 ms (0.15–0.6)** | zmq-tax scout the-reference-workstation-class floor; UNFIXED (human ruling) |
| Per-expert bytes | 7.2 MB | frozen Q4_K_M |
| Expert reads/token | ~4.3 GB (60L×10×7.2MB) | top-10 × 60 layers |
| Toll/token | ~18 ms (60×0.3) | 60 MoE intercepts |

## Predicted cells (central; ranges track RAM 50–150 GB/s, toll 0.15–0.6 ms)
| Cell / column | pp512 tok/s | tg32 tok/s | Binding term | Honest call |
|---|---|---|---|---|
| H2 (a) Speedwagon all-RAM | ~18–30 | **~11–15** (c~13; RAM48+toll18+dense10≈76ms) | RAM ~ toll | competitive pp; **loses decode to (c)** |
| H2 (c) plain stock `--n-cpu-moe` | ~15–25 | **~17–22** (c~19; RAM48+fused5≈53ms) | RAM | **WINS decode** (+40–55% tg) |
| H3 (a) Speedwagon expert-ID (~80% cap) | ~30–55 | **~26–33** (c~29; gpuE1.5+RAM9.5+toll18+dense5≈34ms) | **toll binds** | **WINS decode vs (b)** |
| H3 (b) stock `-ot` whole-layer (~28% cap) | ~22–35 | **~21–26** (c~23; gpuE0.5+RAM34+dense5≈43ms) | RAM (72% CPU) | loses to (a); DDR5 keeps close |
| H3 (c) plain stock no-tier | =H2(c) | ~19 | RAM | no-tier floor |
| H6 (a) Speedwagon NVMe spill | sweep peak (ub≈32–64) | **~9–13** (≈H2(a), NOT R720's 2.26) | NVMe read (cheap) | fast NVMe ≈ resident |

## The three headline predictions (each halves a model error bar)
1. **Granularity dividend SURVIVES but COMPRESSES.** R720 T5b was +86% pp / +54% tg over whole-layer stock. Predict **H3 (a) vs (b) ≈ +20–30% tg / +25–50% pp** — smaller because DDR5 shrinks stock's RAM penalty. Survives because ~80% HBM3 capture vs ~28% whole-layer still outweighs the (now-cheap) 18 ms toll. Sensitivity risk: flat capture skew or high per-expert bytes → margin compresses toward a tie.
2. **Stock WINS the degenerate full-residency decode (H2).** Predict H2 (c) stock ~19 tg vs H2 (a) ~13 tg (**stock +40–55%**). Unfixed 18 ms/token toll is pure loss and now a large fraction (18 of ~76 ms) of a DDR5-shrunk budget. The cell that proves we don't cherry-pick.
3. **Datacenter NVMe collapses the capacity penalty (H6).** Predict H6 (a) ≈ near H2(a) resident (~9–13 tok/s), NOT R720's 2.26 — gen5 NVMe serves the cold tail ~55× faster. ubatch optimum slides above T6b's ub=12 (toward ub≈32–64).

## Where stock might win (stated up front)
- H2 decode (prediction #2) — stock wins clean.
- H3 (b) decode could tie (a) if Qwen router capture is flatter than the T3 anchor (in-sample risk) or if stock's CPU path beats the 90 GB/s calibration.
- Any cell where the box is big enough that the capacity play doesn't bind — distribution costs decode; Speedwagon is the best *way to distribute*, not a free lunch.

## Measurements that resolve the model (run first)
1. Effective CPU RAM serve on this DDR5 (NUMA single-node here) — sets the whole decode budget. Predict 50–150 GB/s.
2. Seam toll at 397B-shaped activations, UNFIXED Python shell. Predict 0.15–0.6 ms/intercept. If ≥1 ms, H3 dividend narrows + H2 loss widens.
3. Routing capture curve — fraction of top-10 captured by hottest ~160/512. Predict 65–85% (t3-fit); flat-router risk ~56%. Out-of-sample honesty caveat (calibrated on R720 T2/T3 trace).
