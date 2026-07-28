# todo-2-6 leg (c) — Strix Halo Vulkan (V-c0..V-c2) + the GATE-B rider discharges

Narrow scope per both GATE-B reviews: the D-b1 one-code-path validation + the row-ordered
iGPU measurement (isolation + (V−N) marginal + unified-memory residency) + the third
arithmetic class. NO deep Vulkan optimization regardless of outcome.

## V-c0 — toolchain + build + smoke (the D-b1 "build flag + device string" bet)
- **Toolchain (OQ-3 user-space default, no root):** the shaderc release-tarball route
  404'd (its badge URL serves XML); fallback = `apt-get download` (rootless) of
  `glslc` + `libshaderc1` + `spirv-headers`, `dpkg -x` into `~/ffseam-2-6/vulkan/deb/`,
  a glslc wrapper exporting LD_LIBRARY_PATH (shaderc 2026.1-1); Vulkan headers copied
  from the probed `/mnt/storage/Vulkan-Headers`; `libvulkan.so` symlink to the in-distro
  loader (1.4.355); RADV ICD in-distro. Build knobs: `GGML_VULKAN=ON` +
  `Vulkan_{INCLUDE_DIR,LIBRARY,GLSLC_EXECUTABLE}` + `SPIRV-Headers_DIR` + one
  `-isystem` for the spirv headers (upstream expects them on the system path).
  All 435 Vulkan shaders compiled; `BUILD_RC=0` (`build-vulkan/`, same pin).
- **The D-b1 bet VALIDATED:** zero new kggml/facade/handler code for the new device
  family — the Vulkan lane is literally the b-1 binaries rebuilt with a flag + the
  device string `"Vulkan1"`. (Python: a 7-line `GgmlVulkanBackend` sibling, kind per
  OQ-6 default.)
- **Registry (`c0-registry.txt`):** with both ICDs present ggml enumerates
  **Vulkan0 = the RTX 3090 (NVIDIA ICD)** and **Vulkan1 = Radeon 8060S (RADV
  STRIX_HALO, uma:1, KHR_coopmat, 96986 MiB unified pool)** — a REGISTRY-INDEX
  finding: `device_id` is the registry index, not a fixed marketing mapping; operators
  read it off `ff-dev-probe registry`. The leg-(c) target is **Vulkan1**.
- **Op probe (`c0-ops-probe.txt`):** ALL-SUPPORTED — every mirror op × {3.5 Q4_K/Q6_K,
  DS2 Q4_K/Q8_0, fp32} × {silu,gelu,relu} on RADV. **No E-c1.**
- **Third arithmetic class (`c0-parity-determinism.txt`), recorded not gated:**
  CPU-vs-Vulkan1 on real Q4 shards: rel-err p50 ≈ 1.7–1.8e-2 (near-zero-inflated, same
  class shape as CUDA's E-b4 record); **fp32 CONTROL tight** (ULP p50=1 / p95≤16 /
  max=256, rel max 1.8e-5 — device-fp32 class; assembly/H2D/graph correct on RADV);
  **5× determinism byte-identical PASS on Vulkan1** (no E-a2-class finding — RADV
  deterministic on repeat).
- **Isolation K-sweep (`c0-isolation-ksweep.txt`):** K1 138.4 → K16 1834.9 µs;
  per-row marginal ≈ **113 µs/row** — CPU-class (CPU 127.5), nowhere near the discrete
  GPU (17.9): the first face of the iGPU heuristic.

## V-c2 — unified-memory residency (GTT observation) + the matched V/N sweep
- **Residency (`sweep/V/amdgpu-meminfo-{pre,post}-load.txt`):** the 9.5 GB DS2 set
  lands in the UMA **device-local carve-out** (`vram_used` 280 MB → 9807 MB of a
  64 GiB pool; `gtt_used` unchanged ~39 MB), **load wall ~4 s** — no PCIe crossing,
  one DRAM copy. Measured, not assumed (the row's explicit ask).
- **The matched V/N K-sweep** (same driver/derivation as b-2; N re-run same-session
  for matched-ness): see the table + `sweep-derived.json`.

### Per-intercept RTT p50 (ms) vs K — pooled main(2cyc)+supp(8 F-cyc), warm
| K | **N (null, same-session re-run)** | **V (ggml Vulkan1 / 8060S, plain)** |
|---|---|---|
| 1  | 1.23 (n=13256) | 1.25 (n=13256) |
| 2  | 1.92 (n=760)   | 2.30 (n=2580)  |
| 4  | 3.30 (n=240)   | 4.07 (n=1020)  |
| 8  | 5.78 (n=240)   | 6.74 (n=500)   |
| 16 | 9.97 (n=240)   | 13.98 (n=240)  |

Marginals (p50-vs-K fit): **N = 581 µs/row** (b-2 same cell measured 574 — session-
coherent), **V = 834 µs/row**; **(V−N) compute marginal = 253 µs/row**, GROWING with K
(18 → 4015 µs) — the CPU shape (C−N was 285 µs/row), NOT the discrete-GPU shape
(G−N ≈ 3 µs/row flat). Guards: main 20/20 + supp 64/64 `guard_ok=1`
(`sweep/guards.jsonl`, `sweep/supp-guards.jsonl`); committed tree replays through
`derive_t26_b2.py` (F-leg events + C0 rtt-us reductions, the M1 pattern).

### The axis-completion synthesis (one table; configuration: 2.5GbE tcp, one-in-flight; DECODE regime K≤16)
| cell | e2e marginal µs/row | compute marginal (cell−N) | isolation µs/row/layer | regime note |
|---|---|---|---|---|
| N (transport) | 574–581 | — | — | |
| C (the-reference-workstation CPU, repack) | 859 | 285 (linear) | 127.5 | |
| **G (3090 CUDA, x4 PCIe)** | 577 | **≈3 (flat ~470 µs const)** | 17.9 | |
| **V (8060S Vulkan, UMA)** | 834 | **253 (linear)** | 113 | *(decode-class K≤16 only — F-C2)* |

### iGPU-heuristic VERDICT (the row's explicit ask): **MEASURED-CONFIRMED — DECODE-SCOPED**
**Regime scope (F-C2, second human caveat 2026-07-13, BINDING): iGPU ≈ CPU for
decode-class (bandwidth-bound) batches, K≤16 measured; prefill/large-batch regime
UNTESTED — expected to favor the GPU (human caveat, 2026-07-13).** The instrument is
decode-only BY DESIGN (D-158 prefill-local head; K capped at 16), and at decode-class K
the expert FFN is memory-bandwidth-bound (weight streaming, low arithmetic intensity)
while the 8060S shares the LPDDR5X controller with the CPU — so **(V−N) 253 ≈ (C−N)
285 µs/row is the EXPECTED shared-bandwidth result, and the measurement's own datum is
that decode is bandwidth-bound on this box** (coherent with the whole H-REFUTED story).
Within that scope the unified-memory iGPU behaves **CPU-class** at the seam's batch-K
marginal (isolation 113 ≈ CPU 127.5 µs/row/layer) and nothing like the discrete GPU
(3 / 17.9). Arithmetic intensity grows with batch width: prefill / wide-batch dispatch
is the regime where the iGPU is expected to pull ahead of the CPU — unmeasured here.
"iGPU ≈ CPU bandwidth ⇒ skip" as an UNSCOPED rule would over-steer hardware decisions;
the measured rule is decode-scoped. Residency nuance unchanged: the UMA carve-out gives
the iGPU a 64 GiB device-local pool and ~4 s loads (a capacity story without PCIe).
Same F-R1 configuration scope as leg (b).

## F-2 / codex-M2 discharges (the sixth + seventh vocabulary consumers)
- Swarm yamls: `tests/integration/t2-6_swarms/ds2-gcuda-{dev,the-reference-workstation}.yaml` — committed,
  **Builder-validated** (backend `ggml_cuda`, `device_id: 0` accepted; layer-0 dense +
  all-26 intercept placement). Head split baked with the dev yaml
  (sha `9f1087bc…` MATCH — the F-a1 pattern applied).
- Control-plane e2e datapoint: **RUN, verdicts AS PRODUCED** (`f2-e2e/`): `ff run` over
  the committed ds2-gcuda swarm — Builder validate + describe 9.8 cross-check
  (backend_kind `ggml_cuda` round-trips), plan-sync sha MATCH, **256 tokens / 6630
  intercepts / 0 error frames** through the python `GgmlCudaBackend` on the 3090
  (worker witness: `device=CUDA0 nbytes_resident=9527361536`). Comparison vs the stock
  DS2 oracle: **A = DIVERGENT-IN-ENVELOPE-ESCALATED, halt=False** (the identical class
  as the b-2 worker cells; B degenerate probe==oracle, labeled). **The F2 token stream
  is BYTE-IDENTICAL to the b-2 cpp cell-G stream** (engine==engine same-device — the
  python lane and native lane produce the same bytes). Warm RTT p50 2.86 ms/intercept
  (python-worker path; confirmation datapoint, not a campaign), cold first 68.6 ms
  (R-7 floor cleared), hygiene PASS.
- handlers.cpp describe now reports the TRUE kind (`backend_kind_for_device`; tested in
  test-ff-null-handler M2 cells) — a native `--device CUDA0` worker no longer
  masquerades as `ggml_cpu`.

## GATE-C gap-fix (REJECT-narrow discharge; review-gate-c.md + codex-review-gate-c.md)
- **F-C1:** the four V-c0 files (`c0-registry.txt`, `c0-ops-probe.txt`,
  `c0-parity-determinism.txt`, `c0-isolation-ksweep.txt`) now COMMITTED — byte-identical
  to the reviewer's read-only the-reference-workstation verification (sha256 match the pins in
  review-gate-c.md: 00e1c2f0… / 22dbf227… / 84384303… / abd5c7b4…).
- **Codex M1 (V-c1 re-instantiated on real RADV):** `the-reference-workstation-ggml-vulkan-pytest.txt` —
  the four VULKAN-required cells run ON the 8060S (`FF_GGML_VULKAN_DEVICE_ID=1`,
  GGML_VULKAN facade): **17 passed / 4 declared CUDA skips** — load/describe/footprint
  (resident witness `device=Vulkan1 nbytes_resident=32636928`), compute parity vs
  GgmlCpuBackend in envelope vocabulary (**V-c1 RECORD: abs max 2.3–2.6e-4, cosine
  0.999877/0.999894** — the same device class as CUDA's E-b4), **5× determinism
  byte-exact on RADV**, and the D-148 (ggml_cpu handle lifecycle) fail-fast set.
- **Codex M1 e2e:** `vk-e2e/` — the `ds2-gvulkan-{dev,the-reference-workstation}.yaml` pair (committed,
  Builder-validated, `device_id: 1` = the 8060S per the two-ICD finding) driven through
  the FULL control plane: **256 tokens / 6630 intercepts / 0 error frames** on the
  python `GgmlVulkanBackend` (worker witness `device=Vulkan1
  nbytes_resident=9527361536`); verdict AS PRODUCED **A = DIVERGENT-IN-ENVELOPE-
  ESCALATED, halt=False** (the known seam-vs-stock class; B degenerate probe==oracle,
  labeled); **the e2e token stream is BYTE-IDENTICAL to the native cell-V stream**
  (engine==engine same-device — python lane == native lane on Vulkan, mirroring the
  CUDA F2 result). Warm RTT p50 1.76 ms/intercept, cold first 18.5 ms, per-token
  80.7 ms (confirmation datapoint, not a campaign). Hygiene PASS.
- **Codex M2:** the public README Using section now lists all five backends with
  posture labels + the `device_id` REGISTRY-INDEX semantics and the two-ICD footgun
  (enumerate first, pin explicitly).
- **F-C2:** the iGPU verdict decode-scoped at all sites (above + handoff + a status
  event). **M-1/M-2/N-1/N-3** wording fixes applied in place.

## The co-located ipc rider (OPTIONAL, coordinator-sanctioned)
**RUN** (`ipc-rider/` + `ipc-rider-derived.json`; driver
`tests/integration/run_t26_ipc_rider.sh`). Head + worker BOTH on the-reference-workstation over `ipc://`
(ff-head built on the-reference-workstation in `build-cuda`, same pin; DS2 prefill-local head staged
the-reference-workstation-local; cells G + N, K{1,2,4,8,16}, 2 cycles; 20/20 rows rc=0; every cell's
telemetry captured on-box). **LABELED: the co-located datum — NOT the deployment
topology** (the head normally lives on the dev box; the-reference-workstation-local ff-head run solely to
remove the wire).

| K | N (null, ipc) p50 ms | G (CUDA0, ipc) p50 ms |
|---|---|---|
| 1  | 0.047 (n=13256) | 0.151 (n=13256) |
| 2  | 0.072 | 0.221 |
| 4  | 0.073 | 0.314 |
| 8  | 0.114 | 0.487 |
| 16 | 0.144 | 0.684 |

Marginals: **N = 6.1 µs/row** (the tcp N was 574 — the LAN/tcp stack is ~94× the ipc
floor; the K=1 intercept floor drops 1.18 ms → 47 µs), **G = 34.8 µs/row**, **(G−N) =
28.7 µs/row** — coherent with the V-b0f isolation prediction (~17.9 µs/row/layer +
launch/H2D). **In the co-located configuration the marginal is COMPUTE-dominated
(28.7 of 34.8 µs/row = 82%)** — the exact configuration-dependence the F-R1 scope note
names: remove the wire and the GPU's flat-compute advantage becomes the live term.
Per-token (labeled, single-session, thin K≥2 N-samples from early taint): G C0
**15.062/15.009 ms/tok** co-located (vs 58.5–63.3 over tcp) and **~5.0–5.8 ms/tok on
the K=16 forced-replay leg (the "F16" leg name = spec-K 16 on quantized Q4_K_M — NOT
fp16 precision; G cell, two runs of 28 generated tokens each — a forced-accept
throughput proxy, not free-running decode)** — the "GPU may still add throughput" half
of the human caveat, measured same-day with the instruments already built. Not a
roadmap claim: a co-located datum for the 2-2/pipelining discussions. Run provenance
(N-1): the FIRST rider attempt was wiped and relaunched — its remote telemetry capture
died entirely (PYTHONPATH/ModuleNotFoundError, zero timing data captured); the
discarded attempt's wall-clock per-token (C0 14.957/14.843) was consistent with — if
anything slightly FASTER than — the kept run, so the wipe discarded no unfavorable
data (retained in dev scratch `ipc-rider.console`; reviewer-verified).
