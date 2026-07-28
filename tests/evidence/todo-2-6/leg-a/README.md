# todo-2-6 leg (a) — pytorch_cuda closure increment (a-1 + a-2)

Dispatch scope: increments **a-1** and **a-2** through **GATE A**. Legs (b)/(c) deferred.
Start commit `42ec4ac`. Verdict discipline: device-arithmetic regime → fuzzy-canary
framework vocabulary (E-a1); byte-exact language ONLY on on-device determinism repeats.
All external-artifact facts re-derived at pickup (lesson-36 / R-3).

## Re-derived ground truth (the-reference-workstation, user@expert-box.example, 2026-07-12)
- RTX 3090, 24576 MiB (24112 free), driver **595.71.05**. `nvidia-smi` clean.
- Banked cu130 venv ALIVE, READ-ONLY: `/mnt/storage/ffseam-t20/venv` → torch **2.12.1+cu130**,
  `cuda.is_available()==True`, sees the 3090. Deps present: pytest 9.1.1, numpy 2.5.1,
  pyzmq 27.1.0, gguf (T20-era editable — used only for the f32 toy shard path, stable).
- gate22 shards banked at `/mnt/storage/ffseam-t12/gate22/shards` (512 experts, READ-ONLY).
- Work staged to NEW the-reference-workstation-local area `~/ffseam-2-6/` (repo/python = rsync of dev HEAD;
  evidence/). The banked `ffseam-t20/repo` is a partial rsync copy, NOT a checkout —
  HEAD code was refreshed onto the-reference-workstation, the copy was not trusted.

## a-1 — unit tier at HEAD on the 3090 (V-a1)  → GREEN
`python/tests/test_pytorch_cuda.py` run on the 3090 via the banked cu130 venv against
dev sahltt-dev HEAD code (`the-reference-workstation-3090-pytest-at-head.txt`). **14 passed, 1 skipped.**
- Unit naming re-derived: the file is **U-0..U-6** (packet said "U-1..U-5"). U-0 =
  registration/validation (device-independent), U-1 = CPU-only load-guard (auto-SKIPs
  under CUDA — correct), **U-2..U-6 = CUDA-required, all PASSED on the 3090**:
  - U-2 load/describe/footprint PASS
  - **U-3 golden-vs-CPU** (rtol 1e-5 / atol 1e-6) PASS — in-envelope (E-a1; the Leg-6
    prior p95 rel-err 5.4e-6 sits under the tolerance).
  - **U-4 on-device 5× determinism** PASS — byte-exact (the only byte-exact cell in leg a).
  - U-5 buffer discipline PASS, U-6 pass-blindness batch1/batch64 PASS.
- Env-alive witness recorded in the transcript header.

## a-2 — the deferred gate-2.2-cuda e2e rider (V-a2)
Discharged VERBATIM from the T20 row (parkinglot GPU-RESUME RIDER):

### V-a2a — gate22-cuda swarm yamls written FIRST  → DONE
`tests/integration/t2-6_swarms/gate22-cuda-{dev,the-reference-workstation}.yaml` (gate21-cuda copy-edit
template pointed at the gate22 topology + a `pytorch_cuda` / `device_id: 0` lane on the
3090; tcp :5755-57; placement layers 10,25 intercept experts 0-255). **Both VALIDATE
through the HEAD swarm validator** (backend=pytorch_cuda, device_id=0 accepted).

### FINDING F-a1 (surfaced at GATE A) — the head split is swarm-sha-bound
The ff seam plan-sync binds the head split's baked `frankenfence.swarm_yaml_sha256` to
the swarm-yaml bytes (ff_seam_wire §3.2; the codebase states this itself at
`rehearse_toy.sh:156`). The banked gate22 head split
(`/path/to/scratch/splits/gate22/head.gguf_ff`) bakes sha **`75920b44…`** =
sha256 of the ORIGINAL CPU-worker gate22 swarm (exact match, proven at pickup) — so a
`pytorch_cuda`-lane swarm is REJECTED (`[ffsw_sha_mismatch]`). Neither banked head split
(gate21 nor gate22) matches its `-cuda` swarm variant. **Consequence:** the packet §6
assumption "reuse the banked t12 gate22 split + refs" does not hold for a device-lane
swarm — a gate22-cuda head must be provisioned with the CUDA swarm first (one `ff split`).
This dispatch did that (minimal honest workaround): head baked with
sha `a252a37a…` = sha256(gate22-cuda-dev.yaml). *(This is a scope finding, not a bug.)*

### FINDING F-a2 (surfaced at GATE A) — the 3.5 Reference-A oracle is absent at HEAD
`run_gate.sh --mode real` needs `--oracle <dir>/<name>/{tokens.txt,top5.jsonl}` (stock
Reference-A) + `--probe` (Reference-B). At HEAD the only structured oracle dirs are
`oracle-3.6` and `todo-2-4/oracle/DS2` — **wrong model**; the 3.5 stock oracle appears
pruned (consistent with tech-debt I-4 / era-boundary evidence pruning). The t12
gate-2.2 CPU-worker outputs (`tests/evidence/t12-pass1/gate-2.2/run/<name>/`) + the flat
`probe/` jsonls survive. **Judgment call surfaced, not silently made:** this run used the
t12 gate-2.2 CPU-worker outputs as `--oracle` and the `probe/` set as `--probe`, so the
comparison is **CUDA-worker-vs-t12-CPU-worker** (a legitimate device-arithmetic E-a1
comparison), NOT vs a stock oracle. The stock-oracle comparison is a GATE-A disposition
item (regenerate the 3.5 oracle, or ratify the CPU-worker-reference reading).

### V-a2c/d/e — dispatch witness, VRAM residency, fresh RTT datapoint
The full distributed e2e came up at HEAD: dev ff-head → the-reference-workstation 3090 `pytorch_cuda`
worker (banked cu130 venv, launched from HEAD code) over REOP tcp.
- **VRAM residency (V-a2d):** `nvidia-smi-during-serve.txt` — **6439 MiB resident** on
  the 3090 (compute-app = the banked-venv python, pid witnessed), 131 W during dispatch,
  ~0-2% util. Exactly the G1 M-3 datum (512 experts × 12.58 MB fp32 = 6.44 GB / 24 GB).
- **Dispatch witness / RTT (V-a2c/e):** see `RTT-DATAPOINT.md` (filled from the live run).

### Result AS PRODUCED
The live e2e completed at HEAD: **32 tokens decoded, 62 telemetry intercepts, 0 error
frames**; framework verdict **CLEAN-GREEN** (p1-basic A-canary=MATCH, B-samebox=MATCH,
neither halts) — the GPU worker reproduced the t12 reference token stream in-envelope
(E-a1). VRAM residency 6439 MiB. Warm per-intercept RTT p50 = 11.11 ms. Clean teardown
(hygiene PASS, the-reference-workstation ports closed). Full numbers + the three-number frame: `RTT-DATAPOINT.md`.

## GATE A
Expected verdict class (E-a1) obtained: PASS-in-envelope / MATCH, report-only. Three
findings carried for human disposition before leg (b) effort is spent:
- **F-a1** the head split is swarm-sha-bound (ff_seam_wire §3.2) — the packet §6 "reuse
  the banked gate22 split" assumption fails for a device-lane swarm; a gate22-cuda head was
  provisioned this dispatch (one `ff split`, minimal honest workaround). Ratify the pattern
  (per-swarm head split) for leg (b)'s device lanes.
- **F-a2** the 3.5 stock Reference-A oracle is absent at HEAD (pruned) — this run used the
  t12 CPU-worker outputs as the reference (device-arithmetic reading). Regenerate the 3.5
  oracle, or ratify the CPU-worker-reference reading, for the stock-oracle comparison.
- **F-a3** `fanout_join.py` requires a JSON swarm (`json.load`); the block-YAML swarm
  crashed the auto RTT writer (RTT extracted from telemetry instead). Minor tooling fix.

None is a STOP-class escalation (no E-0 fork pressure; no absent-from-top-5; no
determinism failure). Recommendation: continue to leg (b) with leg (a) filed as closure.
