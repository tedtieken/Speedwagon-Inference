# Speedwagon — Era 1 results

> **Evidence-path note (public tree).** Citations beginning `_sahltt/` refer to the evidence record of the private development repository (this public repo ships a curated subset under `tests/evidence/`; the full raw record — lab notes, research writeups, per-run telemetry — stays in the dev repo per the release's dual-repo split). The headline byte-exact rung transcripts and summaries cited below that ship here do so under `tests/evidence/`.


**machine written, not yet human edited**

**"The ggml-extracted routed-expert backend runs broadly on remote CPUs."**

This is a plain-language overview of what Era 1 measured and where its edges are. It is
*post-v0* work: everything here was built behind the existing v0 contracts with **zero fork
edits across the whole arc** (`git diff cpp/ff_llama.cpp/` empty at every gate). All numbers
below are quoted from committed artifacts, cited by path, and reported as **ranges / mean ±
stdev** — the dev box also runs the agent sessions, so same-box timings carry ambient-variance
risk. Where a number is a projection or upper bound, it says so.

### The headline (take the win)

The result that matters: a **naive fp32-PyTorch remote worker extrapolated to ~1.8 tok/s**
(all-experts-remote) — unusable — was replaced by the head's **own ggml-Q4 kernel run
remotely**, landing all-40-layers-remote seam decode at **~8–11 tok/s ≈ 5× overall (up to
~6×)** (8/1.8 = 4.4×, combined 8.6/1.8 = 4.8×, 11/1.8 = 6.1×). Not great, but
**borderline-usable throughput demonstrated end-to-end**, and off a ~2.5 GB head-resident
footprint for a ~21 GB model. That ~5× is the story; the seam tok/s numbers below serve it.

> ⚠ **Measured via the profiling-harness worker (Era 1).** These numbers come from
> `ff-worker-cpp` running the head's ggml-Q4 kernel (`ff::kggml`), a profiling apparatus.
> *Updated 2026-07-12 (todo-2-15):* the same kernel is now selectable through the Python
> `ff-worker` as the `ggml_cpu` backend (source-build required — the wheel does not yet
> ship the native library; see the README *Using* flow and §4). The Era-1 numbers below
> were measured on the harness path; the productized path is proven value-identical
> per-layer with a within-noise marshal tax (todo-2-15 evidence).

> ***\*\*\* Early numbers. The seam decode was measured in a noisy shared-host + network
> environment (concurrent video calls, tailscale / network variability, page-cache-sensitive
> shards). Treat the seam tok/s as an honest spread, not a clinical point estimate — definitive
> isolated-network profiling is Era-2. \*\*\****

---

## 1. What Era 1 is

The Head Box runs the inference hot path — attention, KV cache, routing, dense layers,
sampling — and **dispatches only the routed-expert FFN compute** of intercepted MoE layers over
the REOP wire to remote CPU workers. The novel piece is that those workers run the **head's own
ggml kernel** (`ff::kggml`): a RAW-quantized shard assembly plus an executed `build_moe_ffn`
mirror graph that delegates to stock `ggml_mul_mat_id` on `ggml_backend_cpu`. There is no second
*kernel* implementation to keep in sync — the numeric primitives are stock ggml; the MoE graph
*composition* is mirrored and must stay in sync with the head (the Era-2 FFN-generalization
item). The remote expert is the same math the head would have run locally. Era 1 (todos
T23→T27) proved that backend end-to-end and measured its cost.

---

## 2. High-level measured results

The through-line, per-token, three-number discipline:

- **Local decode ≈ 19–20 tok/s** on both reference models. 3.5: 48.55 ms/tok ≈ **20.6 tok/s**
  (`_sahltt/research/2026-07-06-t21-profiling-decomposition.md`, P0 all-decline). 3.6:
  52.16 ms/tok ≈ **19.17 tok/s** stock-local, 54.01 ms/tok ≈ **18.52 tok/s** ff-resident-but-declining
  (`_sahltt/research/2026-07-07-t26-3.6-local-decomposition.md`). The hybrid-recurrent 3.6 is only
  ~7–11 % slower than 3.5 — the model is *not* the bottleneck.

- **All-experts-remote seam ≈ 8.6 tok/s (combined), range 6–11 — about half of local.**
  Aggregated across all measurements (committed `t23` / `inc-2` + cold and warm re-measures,
  n=7 per model): **3.5 ≈ 9.3 ± 1.6 tok/s**, **3.6 ≈ 7.9 ± 0.9 tok/s**
  (`_sahltt/research/2026-07-06-t23-q4-worker.md`,
  `_sahltt/research/2026-07-07-t27-profiling-capstone-chart.md`,
  `tests/evidence/t27-requant-check/` cold + `.../warmup/` warm). The 3.5-vs-3.6 gap is **within
  the noise — do NOT read a model gap into it yet.**
  ***\*\*\* Noisy shared-host + network environment (video calls, tailscale variability,
  page-cache-sensitive shards); definitive isolated-network numbers are Era-2. \*\*\****
  These are **TESTED == FULLY-DEPLOYED** (all 40 layers intercepted; no extrapolation). This is a
  **CAPACITY play, not a speed play**: you trade ~2× decode latency to run a ~21 GB model off a
  ~2.5 GB head-resident footprint. You do not buy speed. The T26 decomposition pins the mechanism —
  model-cost ~7 %, seam-residency ~3.5 %, and **distribution ~2.1× (≈52 % of the per-token budget)**.

- **MTP (single-head speculative decode) is a real but modest ~1.15–1.25× lever.** The model's own
  trained NextN/MTP head, peaking at K=2: 90.1 ms/tok ≈ **11.1 tok/s** on 3.6 vs the 8.86 baseline
  (`_sahltt/research/2026-07-07-t24-inc2-real-mtp-accept-rate.md`). It *saturates and then loses*
  past K=2 (K=8 → 6.85 tok/s), because the local MTP-block draft cost grows with K faster than the
  accept-rate (E[A] 0.78 → 1.50 → 1.90). The forced accept≡1 **ceiling** (17–24 tok/s) is the upper
  bound MTP could approach if drafting were perfect — the real head captures ~73 % of it at K=2.

- **External validation (Era 2, todo-2-8): the floor and the gap are both reproduced against
  unforked stock llama.cpp** at the same pin/model/quant/box (n=7/cell, mean ± sd, same-box,
  17-token prompt, n_predict 128, stock run `-no-cnv`; no mlock either side — stock default
  `use_mlock=false`, FF transcript `use_mlock=0`). The **~20 tok/s same-box floor sits in one band
  across three independent measurements**: stock local **47.8 ± 1.3 ms/tok (20.9 tok/s)**, stock
  RPC offloading the *whole model* (its design envelope) **50.0 ± 1.0**, and the FF seam floor
  (disjoint-pinned, `ggml_cpu` worker over REOP ipc) **55.5 ± 0.8** — the floor is not a fork
  artifact. Seam cost for FF's 2-layer distribution vs the undistributed floor: **+16% raw / +17%
  per-decode-normalized** — observed, not an upper bound, with both confounds inline: the FF leg
  ran repack-off (stock keeps its faster default CPU_REPACK kernels), which *inflates* the delta;
  and FF computes on 15+5 disjoint-pinned cores vs stock's 16 unpinned threads on 20, not cleanly
  signed. The nearest analogue stock RPC *can* express — `-ngl 3`, which places the contiguous
  tail **blk.38 + blk.39 + the output layer** remote (two repeating layers, whole-layer; `-ngl N`
  always takes the last N map entries *including the output layer*, `llama-model.cpp:1282/:1307`)
  — costs **60.1 ± 3.2 (+26%)**; `-ngl 2` (= blk.39 + output, one repeating layer) is 60.7 ± 2.1
  (+27%). Nearest by repeating-layer count; the output-layer rider is a structural difference
  favoring neither side cleanly. FF's actual shape — routed-expert FFN of **2 of 40** layers — is
  **not expressible in stock RPC**: forced approximations decode at **1314 ± 26 ms/tok** (~24× the
  seam) and the KV-on-CPU fix that would un-bleed the placement *crashes* the RPC backend.
  RPC ships whole layers; the seam ships routed expert-FFN only — that capability gap is the finding
  (`_sahltt/research/2026-07-17-todo-2-8-spillway-comparison.md`, `tests/evidence/todo-2-8/`).

### Where the distribution cost actually lives (the load-bearing measurement)

At **batch-1**, the per-intercept round-trip (~1.3 ms) was measured against a null worker
(full REOP marshal, zero expert compute) at the exact all-40-remote topology
(`_sahltt/research/2026-07-07-t27-profiling-capstone-chart.md`, Part 2):

- **transport + framing ≈ 1.3–1.6 ms/intercept — the DOMINANT term** (wire ~0.76 ms 8 KB LAN RTT
  + framing/zmq-marshal/seam-crossing ~0.68 ms).
- **worker Q4 compute ≤ ~0.30 ms/intercept — the SMALL term** (unresolvable at the median; surfaces
  only at the min-floor, matching the ~0.28–0.33 ms/layer isolation bench).

So **at batch-1 the lever is the WIRE** — RDMA / lower-latency transport, and above all *fewer
round-trips* (the 40 serial round-trips/token is the structural cost). **GPU-at-batch-1 is not the
lever** — it only attacks the small compute term (corroborated by T20's naive fp32 GPU worker
measuring *slower* than the CPU worker at batch-1). Measured cleanly here is only the **K=1**
split (transport-bound). At **batch-K** the marginal is **HYPOTHESIZED compute-bound** — the
inc-1 RTT-growth data is consistent with it, but it is unproven (T27 ran no matched null-worker
K-sweep to decompose it), so **GPU-at-batch-K** is the *candidate* lever the GPU-at-batch-K
experiment tests. Two regimes, two levers — one measured, one hypothesized.

### The consolidated chart (key configs)

Per-intercepted-layer (LOCAL rows = the local ggml kernel the seam replaces, ms/layer; SEAM rows =
per-intercept round-trip RTT p50, ms). Pulled from the T27 capstone; every row cited.

| Config | per-layer (ms) | per-token (ms) | tok/s | source |
|---|---|---|---|---|
| 3.5 local P0 (all-decline) | K_ggml 0.33/layer | 48.55 (47.7–48.8) | **20.6** | t21 §2 P0 |
| 3.6 stock-local | K_ggml 0.28/layer | 52.16 (51.3–53.9) | **19.17** | T26 |
| 3.6 ff-decline-all (resident, no dispatch) | 0.28/layer | 54.01 (53.6–55.0) | 18.52 | T26 |
| **3.5 seam all-40 remote Q4** \*\*\* | RTT p50 1.27 | 92.2 (single run) | **9.3 ± 1.6** (n=7) | T23 C-40 + requant-check |
| **3.6 seam all-40 remote Q4** \*\*\* | RTT p50 1.31 (null 1.44) | 112.8 (single run) | **7.9 ± 0.9** (n=7) | inc-2 C0 + requant-check |
| 3.6 real-MTP K=2 (E[A] 0.78) | RTT p50 1.95 | 90.1 (85.9–92.8) | **11.1** | inc-2 M2 |
| 3.6 real-MTP K=8 (E[A] 1.90) | RTT p50 6.41 | 145.9 (144.4–186.5) | 6.85 | inc-2 M8 |
| 3.5 MTP forced ceiling K=8 (accept≡1, UPPER bound) | RTT p50 5.89 | 42.3 (42.0–42.6) | 23.6 | inc-1 F8 |
| 3.6 MTP forced ceiling K=8 (accept≡1, UPPER bound) | RTT p50 6.98 | 57.5 (57.5–63.7) | 17.4 | inc-2 F8 |

\*\*\* ***Seam tok/s reported as mean ± stdev over all measurements (n=7/model): committed
`t23`/`inc-2` + cold + warm re-measures. Combined ≈ 8.6 tok/s, range 6–11. The 3.5-vs-3.6
difference is within the noise — not yet a model gap. Noisy shared-host + network environment
(video calls, tailscale, page-cache-sensitive shards); clinical isolated-network profiling is
Era-2.*** The single-run per-token ms columns are the original committed point measurements,
kept for provenance.

*(Full chart, all configs including the fp32-PyTorch and GPU comparators, in the T27 writeup.)*

---

## 3. Reach / extensibility

Because the worker delegates to **stock `ggml_mul_mat_id` + `ggml_backend_cpu`**, its coverage
tracks llama.cpp's own **by construction** — any quant stock `ggml_mul_mat_id` supports, any ISA
ggml-cpu builds for. This is an *architectural reach* claim (established from the `kggml.cpp`
code review, ERA 1 CLOSEOUT), **verified empirically on Q4_K/Q5_K/Q6_K** via the two Qwen
models; other quants/ISAs are expected to work by construction but are **not** an empirically
verified matrix:

- **Quant coverage — any ggml quant** stock `ggml_mul_mat_id` supports (all K-quants, legacy
  quants, IQ types, F16/BF16). Four types (Q4_0 / Q4_K / Q8_0 / IQ4_NL) get the repack
  performance **fast-path**; every other type runs on the plain buffer. Empirically exercised:
  **Q4_K/Q5_K/Q6_K** (3.6-UD's per-layer Q5_K/Q6_K down-experts loaded and computed unchanged —
  T24 inc-2 finding #2); the rest is architectural reach, not a measured matrix.
- **CPU coverage — any ISA ggml-cpu builds for** — x86 AVX/AVX-512/AMX, ARM NEON. The repack
  fast-path is an x86/AArch64 bonus with graceful plain fallback everywhere else. Empirically
  exercised on the dev + the-reference-workstation x86 boxes; other ISAs are by-construction, not measured.

---

## 4. Limitations (the honest part)

- **The Era-1 headline was measured on the profiling-harness worker.** The ~8–11 tok/s
  numbers were produced by `ff-worker-cpp` running the head's ggml-Q4 kernel (`ff::kggml`)
  — an end-to-end profiling apparatus. *Resolved 2026-07-12 (todo-2-15):* the kernel is now
  registered as the `ggml_cpu` backend in the Python `ff-worker` (facade proven
  value-identical to direct compute; marshal tax within noise), so the measured backend
  **is selectable through the product worker** — with one remaining gap: the Python wheel
  neither ships nor builds `libffkggml.so`, so the path is **source-build-only** (README
  *Using* step 0) until release packaging lands (todo-2-10 rider). The Era-1 numbers were
  not re-measured on the productized path; per-layer equivalence + a 2-layer end-to-end
  run (todo-2-15 evidence) are the bridge.

- **The expert-FFN graph is currently fixed to the SwiGLU-MoE shape.** The mirror graph is
  hardcoded to: separate gate/up projections → SwiGLU → down projection → routing-weighted top-k
  sum (`kggml.cpp`). That is the general shape Mixtral / Qwen-MoE / DeepSeek-routed / Llama-4-MoE
  share, and **routing is head-side** — the worker receives *final* expert-ids + weights over the
  wire, so routing *schemes* cannot break it. The real breakage surface is small and specific:
  a **non-SwiGLU activation**, a **fused gate+up tensor**, or wanting to **remote a model's
  shared/always-on experts** (shared experts currently stay local — a scope choice, not a wrong
  result). It is **correct and proven for the qwen family; untested on other architectures.**
  → *Era-2:* derive the graph from the model's MoE config instead of hardcoding, and verify
  across the family.

- **Per-expert quant-type uniformity is NOT a limitation — it is a resolved non-issue.** Research
  (`_sahltt/research/2026-07-07-per-expert-quant-uniformity.md`) confirmed it is **structurally
  impossible for a GGUF model to violate**: the tensor-info record carries exactly one `ggml_type`
  per named tensor (no sub-tensor type field), and every MoE conversion path stacks experts into one
  merged `_exps` tensor of a single type. Per-layer / per-role variation (e.g. UD's Q4_K gate/up +
  Q5_K down) is the *allowed* case the loader already handles. No reader needs to worry about it; the
  in-code assert is safe as written.

- **Requires `.gguf_ff` shards** (the ff-split output format with `frankenfence.*` metadata), not
  arbitrary GGUFs. Fine for now. → *Era-2:* live-loading a regular `.gguf` is a roadmap item.

- **Honest performance caveats.** Some quants run on the **unoptimized plain path** (no repack).
  Distributed decode is a **capacity, not a speed, play** (~2× latency to shed the expert tier).
  The MTP gain is **modest and single-head** — multi-head "deep-branched" MTP is unproven/future.
  All numbers are on **Qwen3.5 / 3.6-A3B on the specific dev + the-reference-workstation hardware** — quote them as
  ranges / mean ± stdev, not guarantees. The seam tok/s especially were taken on a **noisy
  shared host + network** (video calls, tailscale, page-cache-sensitive shards).
  → *Era-2:* **pristine clinical profiling on isolated-network servers** (definitive seam
  tok/s), **40–56 Gbps NIC testing** (the transport lever the batch-1 transport-bound T27 result
  points at), and **cache-control** (shard pin / pre-warm / LRU) to kill the page-cache
  sensitivity.

---

## 5. Pointers (the evidence)

- **The consolidated chart + the transport-vs-compute split:**
  `_sahltt/research/2026-07-07-t27-profiling-capstone-chart.md`
- **Local decode decomposition (model vs residency vs distribution):**
  `_sahltt/research/2026-07-07-t26-3.6-local-decomposition.md`
- **Real trained-MTP-head accept-rate:**
  `_sahltt/research/2026-07-07-t24-inc2-real-mtp-accept-rate.md`
- **Batch-K amortization / MTP ceiling:**
  `_sahltt/research/2026-07-07-t24-inc1-batch-amortization.md`
- **The Q4 ggml remote worker (the 49× kernel collapse):**
  `_sahltt/research/2026-07-06-t23-q4-worker.md`
- **The viability synthesis (both cases, the human's call):**
  `_sahltt/research/2026-07-07-decode-viability-synthesis.md`
- **Per-expert quant uniformity (the MOOT verdict):**
  `_sahltt/research/2026-07-07-per-expert-quant-uniformity.md`
- **Arc / merge overview:** `_sahltt/MERGE-SUMMARY-2026-07-07.md`
- **Era framing + narrowness dispositions:** `_sahltt/parkinglot.md` → "ERA 1 CLOSEOUT"

*The viability verdict — whether distributed decode at these numbers (~6–11 tok/s measured
all-experts-remote; real-MTP best ~11.1 tok/s; the forced-draft/within-model ceiling ~17–24
tok/s is an accept≡1 upper bound, not a realistic figure) is "liveable" for the intended
workloads — is the human's. This document reports the data.*
</content>
</invoke>
