# todo-2-6 leg (b) increment b-0 — the-reference-workstation CUDA build + device smoke + isolation (V-b0a..f)

All facts re-derived on the box (lesson-36). Zero fork edits: the flag-on CUDA build takes
cmake -D flags only; every new source lives in `cpp/ff/` (kggml/facade/probe tool).

## V-b0a — build proof (`b0-build-proof.txt`)
- Strix-local checkout `~/ffseam-2-6/repo/cpp/ff_llama.cpp` (rsync of the dev fork):
  HEAD `64bf7a99d` = pin `152d337f` (b9867, verified via `git rev-parse b9867^{commit}`)
  + the single ff-fork.patch commit — identical to dev's ci stage-1 posture.
- `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86`, `LLAMA_FRANKENFENCE=ON`, Ninja.
- Toolchain per the **OQ-1 human ruling**: the CUDA toolkit was COPIED from `/mnt/storage/cuda`
  to the-reference-workstation-local `~/ffseam-2-6/cuda/` (11G) and the build compiles against the copy —
  never against the mount. nvcc 13.2.78 + host gcc 15.2 (accepted, no
  -allow-unsupported-compiler needed). cmake 4.4 + ninja staged user-space in
  `~/ffseam-2-6/tools` (pip); `CMAKE_POLICY_VERSION_MINIMUM=3.5` needed for libzmq's old
  cmake_minimum (FetchContent sources rsync'd from dev — no network fetch at configure).
- Link fix recorded: downstream targets need the toolkit lib dir on the link path
  (`-L/-rpath/-rpath-link ~/ffseam-2-6/cuda/lib64`); ldd shows cudart/cublas resolving
  from the LOCAL copy, ggml libs from the build dir.
- Products: `libffkggml.so` (with the additive `_dev` ABI: `ffkggml_load_dev`,
  `ffkggml_ctx_new_dev`, `ffkggml_device`) + `ff-dev-probe`. Dev's ci.sh untouched.

## V-b0b — registry smoke (`b0-registry.txt`)
`ggml_backend_dev_count/get`: **CUDA0 enumerated** — "NVIDIA GeForce RTX 3090",
compute capability 8.6, VMM yes, 24126 MiB (free 23847) — plus the CPU device.

## V-b0c — op-support probe (`b0-ops-probe.txt`) — the E-b1 gate
The D-b2 probe (per-node `ggml_backend_dev_supports_op` over the ACTUAL mirror graph),
standalone, on CUDA0: **ALL-SUPPORTED for every cell** of
{3.5 (Q4_K,Q4_K,Q6_K), DS2 (Q4_K,Q4_K,Q8_0), fp32} × {silu, gelu, relu}
(mul_mat_id, swiglu/geglu/reglu_split, mul, view-add, cont). **No E-b1** — the leg proceeds.
The same probe also runs INSIDE every device-lane load (kggml.cpp, D-b2 fail-fast).

## V-b0d — toy parity, the NEW arithmetic class (E-b4 FINDING, recorded not gated)
(`b0-parity-determinism.txt`; abs/cosine frame in `../leg-b1/the-reference-workstation-ggml-cuda-pytest.txt`)
- Real gate22 Q4_K/Q6_K shards (layer 10, 64 experts, k=8), CPU(plain) vs CUDA0:
  per-element **rel-err p50 ≈ 1.7e-2, p95 ≈ 0.19–0.24, max inflates on near-zero
  outputs**; the honest scale frame: **abs max ≈ 3.3e-4** on O(1e-2)-scale outputs,
  **cosine 0.99986** (n_tokens=1) / 0.99988 (n_tokens=8).
- **fp32 CONTROL discriminates kernel-class vs assembly-bug:** the same loader/H2D/graph
  path on f32 shards gives **ULP p50=0 / p95≤4 / max=128, rel-err max 9.2e-6** — squarely
  the 2-13 Leg-6 fp32 device class. So shard assembly, slot mapping, H2D, and the mirror
  graph on CUDA are CORRECT; the Q4 gap is the KERNEL arithmetic class (CUDA MMQ/MMVQ
  quantizes activations q8_1-style vs the CPU's q8_K dot kernels) — exactly what E-b4
  pre-declared ("the Leg-6 fp32 prior does NOT bound them"). This measurement now
  CALIBRATES the b-2 e2e envelope expectation; the e2e fuzzy canary owns the verdict.

## V-b0e — on-device determinism
**5× repeat on CUDA0 byte-identical PASS** (both the probe run and the pytest cell).

## V-b0f — isolation K-sweep (`b0-isolation-ksweep.txt`) — the prediction substrate
`compute_request` per-call wall time, no wire, gate22 layer-10 ×64 experts, k=8/token,
200 reps warm (R-7 warmup dropped), K ∈ {1,2,4,8,16}:

| K | CPU (the-reference-workstation, repack, 8thr) p50 µs | CUDA0 (3090, plain) p50 µs |
|---|---|---|
| 1 | 113.6 | 71.6 |
| 2 | 213.7 | 94.6 |
| 4 | 604.7 | 141.5 |
| 8 | 1406.5 | 224.2 |
| 16 | 2026.2 | 339.8 |

(Table = the committed `b0-isolation-ksweep.txt` verbatim — GATE-B F-1: an earlier
un-retained run's numbers previously stood here; the committed file is the evidence.)
Fitted per-extra-row marginal (K=1→16): **CPU ≈ 127.5 µs/row vs CUDA ≈ 17.9 µs/row** —
the device amortizes ~7× better per row, and is faster even isolated at K=1. This is the
pure compute(K) curve the V-b2c e2e cells land on (hypothesis-labeled until the wire cells
run; noisy-host asterisk does not apply — the-reference-workstation was idle, but single-box single-session).

## Boundary note
The D-b1 kggml device parametrization + D-b5 facade `_dev` ABI were implemented AT b-0
(the b-0 parity/sweep cells require compute_request to run on the device — a probe-only
b-0 would have duplicated the mirror graph standalone, the drift the packet's D-b1
explicitly rejects). b-1 adds the Python tier + vocabulary roll-call + unit tiers on top.
