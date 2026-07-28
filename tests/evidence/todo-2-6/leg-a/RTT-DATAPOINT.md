# leg (a) a-2 — fresh at-HEAD dispatch datapoint (V-a2c/d/e)

Live distributed e2e at HEAD: **dev ff-head → the-reference-workstation RTX 3090 `pytorch_cuda` worker over
REOP tcp**, gate22 topology (40 layers, MoE experts intercepted at layers 10 + 25, all
256 experts → `lane-cuda` on device 0), prompt p1-basic, n_predict 32, prefill-local
(pass 1). Worker launched from HEAD code under the banked cu130 venv
(`/mnt/storage/ffseam-t20/venv/bin/python`, pid witnessed in nvidia-smi). OQ-2 default
LIGHT: single-rep confirmation; G1 cited for the Era-1 trend; 2-1 owns clinical numbers.

Provenance: head binary `build-ff-on/bin/ff-head`; head split baked
`swarm_yaml_sha256 = a252a37a…` == sha256(gate22-cuda-dev.yaml) (plan-sync MATCH);
model Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf; the-reference-workstation banked gate22 shards (512, READ-ONLY);
driver 595.71.05, torch 2.12.1+cu130.

## Dispatch witness (V-a2c)  — REAL intercepts happened on the placed layers
- `p1-basic OK (32 tokens; tel=62)` — full token count, **62 telemetry intercept events**
  (31 decode tokens × 2 intercepted layers), **0 error frames**, seq accounting complete.
- Comparison verdict **AS PRODUCED** (framework, never bare "PASS"): gate22-cuda
  **CLEAN-GREEN**; p1-basic **A-canary = MATCH**, **B-samebox = MATCH** (neither halts).
  Reference caveat (F-a2): `--oracle` = the t12 gate-2.2 CPU-worker outputs, `--probe` =
  the t12 `probe/` set — so this is a **device-arithmetic CUDA-vs-t12-CPU-worker** MATCH
  (the E-a1 in-envelope class), NOT vs a stock 3.5 oracle (that oracle is absent at HEAD).

## VRAM residency (V-a2d)  — the capacity story holds
`nvidia-smi-during-serve.txt`: **6439 MiB resident** on the 3090 (compute-app = the
banked-venv python), 37 W idle-between-tokens / ~131 W under dispatch (captured earlier),
~0–2% util. Exactly the G1 M-3 datum (512 experts × 12.58 MB fp32 = 6.44 GB of 24 GB).

## Per-intercept RTT (V-a2e)  — the G1 method (warm, cold first-two dropped)
Dispatcher-side intercept wall time (dispatch + H2D + GPU compute + D2H + recombine),
from telemetry `intercept_start_ns/end_ns`, n=62:
- **warm p50 = 11.11 ms/intercept** (mean 11.14, min 9.51, max 12.86; n=60 warm)
- cold first intercept = **180.8 ms** (one-time CUDA context / first-kernel init; G1 saw
  37–157 ms — R-7 timeout floor of 20 s cleared it).

Comparison (transport-dominated at batch-1, as the packet frames — a GPU worker does NOT
win batch-1 latency):
| lane | per-intercept RTT | source |
|---|---|---|
| **gate22-cuda (3090, at HEAD)** | **~11.11 ms** | this run |
| G1 gate21-cuda (3090, T20) | ~10.9 ms | RESULTS.md / G1-SUMMARY |
| t12 gate-2.2 (the-reference-workstation CPU, tcp) | ~11.49 ms | t12 rtt-supplement |

## Three-number frame (R-4)
1. **per-intercept (measured):** 11.11 ms warm p50.
2. **per-token-TESTED (measured):** **109.53 ms/tok** (gate22 = 2 of 40 MoE layers
   intercepted; the other 38 MoE layers + attention/dense run locally on the head;
   prefill 840.8 ms, decode 3505.0 ms / 32 tok).
3. **per-token-FULLY-DEPLOYED (EXTRAPOLATION, labeled):** all 40 MoE layers intercepted
   → 40 intercepts/tok × ~11.1 ms ≈ **~444 ms/tok of dispatch alone** (vs ~22 ms of
   dispatch inside the TESTED figure) — dispatch dominates at full deployment, consistent
   with G1's launch/transport-bound finding. Not a measured number; a planning bound.

## Findings (carried to GATE A)
- **F-a1** head-split swarm-sha binding (provisioned this dispatch; see README).
- **F-a2** 3.5 stock oracle absent at HEAD → CPU-worker-reference reading used (caveat above).
- **F-a3** `fanout_join.py` (the auto RTT writer) does `json.load` on the swarm, so it
  requires a **JSON** swarm file; the block-YAML gate22-cuda swarm crashed it
  (`rtt.yaml` not auto-written) — decode + comparison were unaffected; RTT was extracted
  directly from `events.jsonl` (above). Minor tooling finding; a JSON swarm copy or a
  YAML-tolerant loader in fanout_join fixes it. (Non-blocking; reported per std. dir. 8.)

Clean teardown: hygiene PASS, comparison rc=0, teardown rc=0, the-reference-workstation tcp ports 5755-57
closed (verified). Strix left clean (held-ssh worker reaped by logind).
