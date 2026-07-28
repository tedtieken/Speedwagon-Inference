<!-- HARVEST PROVENANCE
     Source: /path/to/spillway-rpc/397-topology-spillway-brief.md (local spillway-rpc checkout)
     Harvested verbatim (byte-for-byte below this comment) into mainline: 2026-07-22
     Harvester: evidence-harvest lane, sahltt-dev. Body is unmodified from source.
-->

# Qwen3.5-397B topology comparison: Spillway/stock-RPC Phase-1 brief

**Prepared:** 2026-07-22
**Phase:** 1 only — design and read-only preflight. No build, weight fetch, RPC server, model load, or benchmark has run.
**Gate:** execute one approved cell at a time; append its raw receipt here, tear everything down, report, and wait before the next cell.

## Goal, suffix, and nonclaims

The goal is to measure the stock llama.cpp/RPC ownership patterns that can honestly be compared with Frankenfence Speedwagon cells T2, T3, T4, T5-A, and T5-B on the same Qwen3.5-397B-A17B Q4_K_M bytes and R720/worker-box hardware.

`-s` means **stock Spillway substrate**: stock llama.cpp at upstream b9867, a full multipart GGUF on the controller, and stock RPC buffer placement where applicable. It does **not** mean arithmetic-equivalent to Frankenfence, nor necessarily launched by the current Spillway planner. Controlled forced placements require direct, recorded stock commands because `swarm.yaml` exposes capabilities and the planner chooses its own predicted-best placement; it has no “force this exact campaign cell” field.

This is preliminary low-bound/topology characterization. It is not a leaderboard, high-bound claim, blanket seam-vs-stock verdict, or proof of out-of-sample expert-hotness quality.

## Authoritative anchors

- Frankenfence campaign inventory and caveats: `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/MANIFEST.txt`
- Campaign synthesis: `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/CAMPAIGN_SYNTHESIS.txt`
- Combined packet: `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/397b-combined-results-2026-07-21/RESULTS_PACKET.md`
- Cell command/manifests: the `COMMANDS.txt` and `MANIFEST.txt` files under `T2/`, `T3/`, `T4/`, `T5/`, and `T5B/` in that campaign root.
- Source-part hashes/content identity: `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/profiling-qwen397b/split/manifest-header.yaml`
- Spillway placement/runtime implementation: `/path/to/spillway-rpc/spillway/plan.py`, `/path/to/spillway-rpc/spillway/regexgen.py`, and `/path/to/spillway-rpc/spillway/launch.py`

## What stock RPC and Spillway can actually express

Qwen3.5 stores a layer’s 512 routed experts in three **fused tensors**:

```text
blk.N.ffn_gate_exps.weight
blk.N.ffn_up_exps.weight
blk.N.ffn_down_exps.weight
```

`-ot/--override-tensor` assigns a whole named tensor to one buffer type. It cannot select expert IDs inside those fused tensors. `--n-cpu-moe N` selects whole layers’ MoE weights. Default `--split-mode layer`/`--tensor-split` is a coarser pipeline/layer placement; row splitting is tensor parallelism, not hot-expert selection.

Therefore:

- **Expert-ID granularity:** impossible in stock llama.cpp RPC and in the current Spillway planner.
- **Tensor granularity:** expressible with `-ot`; for routed experts this is three whole fused expert tensors per layer.
- **Layer granularity:** expressible as whole routed-expert tensors for chosen layers, or as whole-layer Segment ranges.
- **Current public Spillway planner:** can choose layer/class assignments, CPU Satellites, and contiguous whole-layer Segments. It cannot force an arbitrary benchmark lock from `swarm.yaml`, separately place controller GPU1 as a hot-expert lane, or reproduce a per-layer 16/28/234/234 expert roster.

Speedwagon uses a ghost head plus 30,720 per-expert `.gguf_ff` shards and REOP dispatch. The proposed stock cells open the seven-part full GGUF on the R720 and place fused GGUF tensors; a remote `rpc-server` receives tensor buffers over the wire and does not consume Frankenfence shards. The existing worker-box FF shard set is irrelevant to stock RPC.

## Cell feasibility matrix

| Requested cell | Verdict | Honest stock realization | Why / mismatch |
|---|---|---|---|
| **T2-s** all routed experts local CPU | **EXACT** ownership/topology | R720 GPU0 dense/attention/KV; `--n-cpu-moe 60`; GPU1 hidden | Same coarse ownership as T2. Stock fused kernels/full GGUF/server harness still differ from REOP/shards. |
| **T3-s** VRAM-hot tier plus local-RAM complement | **APPROXIMATION**, capacity-matched apples-to-apples | Assign closest feasible whole layers to GPU1 versus local CPU RAM | Speedwagon tiers expert IDs within every layer; stock tiers whole layers. Target/achieved bytes and signed tier deltas are mandatory. |
| **T4-s** all routed experts remote CPU on worker-box | **EXACT** ownership/topology | All 180 fused expert tensors `=RPC0[expert-box.example:50052]`; dense/attention/KV on R720 GPU0; P100 hidden | Same all-remote ownership, but stock RPC fused-op arithmetic/protocol differ from expert-shard REOP. |
| **T5a-s** two HBM2 tiers plus alternating local/remote RAM remainder | **APPROXIMATION**, capacity-matched apples-to-apples | Whole layers assigned to closest GPU0/GPU1 byte targets; remaining layer-hotness ranks alternate local/remote | Same source hotness evidence and controlled capacities; granularity is the factual difference. |
| **T5b-s** two HBM2 tiers plus contiguous warm-local/cold-remote remainder | **APPROXIMATION**, capacity-matched apples-to-apples | Whole layers assigned to closest GPU0/GPU1 byte targets; remaining layer-hotness ranks split contiguously warm/cold | Same source hotness evidence and controlled capacities; granularity is the factual difference. |

**Approved sequence:** T2-s, T3-s, T4-s, T5a-s, T5b-s, one cell per explicit resume. This Phase-2 run stops after T2-s.

## Verified model, hosts, network, and installed builds

### Model and prompt bytes

- Model: Qwen3.5-397B-A17B Q4_K_M, `qwen35moe`, 60 layers, 512 routed experts/layer, top-10, hidden 4096, FFN 1024.
- Current full-GGUF path on R720: `/home/user/overnight-campaign/model/Qwen3.5-397B-A17B-Q4_K_M-00001-of-00007.gguf` plus six siblings.
- Current seven part names and sizes match the authoritative 240,590,681,792-byte source set.
- Authoritative source union SHA-256: `579a61677f391168fd43726751d7fc59018219351ac61a31b4adc3eee45c5852`.
- Authoritative split content ID: `sha256:b1f960cb78555b5d511a168f18c8774315c45d7e70eea2686bf9da9dd2a8dc88`.
- Full per-part hashes are in `manifest-header.yaml`; Phase 1 size-checked but did not reread/hash 240.6 GB. Hash verification is a mandatory pre-cell gate.
- Original upstream download repository is **not stamped** in the authoritative packet; only NAS staging path plus content hashes are retained. Do not invent an origin. Recommendation: record the original quant repository in provenance before publication, but use the existing byte hashes as the execution gate.
- Exact prompt files on R720:
  - `pp1.txt`: one token `[27]`, SHA-256 `670671cd97404156226e507973f2ab8330d3022ca96e0c93bdbdb320c41adcaf`.
  - `pp512.txt`: 512 comma-separated token IDs, SHA-256 `d601ce0ddd3aab7e11a0b3cf88e77d5f75ba999e7f9665b8083df5e41a52bc9b`.
- Numeric-array `/completion` requests preserve those token IDs exactly; b9867 does not insert BOS for an array of numbers.

### Hardware and capacity, read-only preflight

| Host | CPU/RAM | GPU | Disk relevant to campaign |
|---|---|---|---|
| R720 `user@expert-box.example` (`a-second-box`) | 2× Xeon E5-2660, 16 cores/32 threads; 247 GiB total, 242 GiB available | 2× Tesla V100 PCIe 16 GB; 16,140 MiB free each | `/` 80 GiB free; `/mnt/storage` 190 GiB free; full GGUF already present (231 GiB apparent) |
| worker-box `user@expert-box.example` (`worker-box`) | 2× Xeon E5-2670, 16 cores/32 threads; 247 GiB total, 244 GiB available | Tesla P100 16 GB, to be hidden | `/` only **2.4 GB free**; FF shards already consume 219 GB |

The direct route is `eno1` in both directions, 1000 Mb/s full duplex, link detected. Current R720→worker-box ping was 0% loss and 0.352 ms mean (0.220–0.519 ms). Every remote measurement still owes its own pre/post RTT receipt and is rejected/tainted if either exceeds 2 ms.

Capacity arithmetic:

- T2-s local full model: previously demonstrated on this 247 GiB R720; require at least 235 GiB available and both swap/major-fault counters recorded.
- T3-s future cell: choose the closest feasible GPU1/local-RAM whole-layer partition by the deterministic objective below; do not assume a fixed three-layer allocation.
- T4-s: about 234,042,163,200 routed-expert tensor bytes (~218 GiB) remote; worker-box’s current 244 GiB available leaves ~26 GiB margin.
- T5a-s/T5b-s future cells: choose the closest feasible four-tier whole-layer partition by measured tensor bytes; do not infer layer counts from expert counts.
- The worker-box cannot hold a disk RPC cache or another full GGUF. Use **wire/no-cache** `rpc-server` (omit `-c` and `LLAMA_CACHE`); only a small binary bundle and logs may be added.

### Existing build reality

- R720 `/home/user/llama.cpp`: clean stock b9596 (`18ef86ece...`), with `llama-server` and `rpc-server`; wrong commit for this campaign.
- R720 `/home/user/src/llama.cpp`: clean b9173 (`49d1701b...`), unrelated newer stock server and no built RPC server; wrong commit.
- R720 `/home/user/overnight-campaign/build-cuda`: build 9868/b9867 lineage but configured `LLAMA_FRANKENFENCE=ON` from the fork and contains `llama-bench`, not a clean stock server/RPC pair.
- worker-box: no stock `rpc-server` exists; only the earlier FF CPU worker build and a fork-lineage `llama-bench` are present.

**Resolved in Phase 2:** an isolated matching clean-stock b9867 (`152d337fadb93c2a099653c4072d5512c92c5bfd`) pair is provisioned and hash-attested under `/home/user/spillway397/`; see the appended receipt. The CUDA head was built on the R720, and only the 2.4 MB portable CPU RPC runtime bundle was copied to the worker-box. The installed b9596/b9173 builds remain untouched.

## Exact proposed execution shape

These are the commands to materialize **after** the b9867 bundle exists. Proposed paths are isolated from existing builds:

```bash
# R720
MODEL=/home/user/overnight-campaign/model/Qwen3.5-397B-A17B-Q4_K_M-00001-of-00007.gguf
CUDA_BIN=/home/user/spillway397/b9867-cuda/bin
CPU_BIN=/home/user/spillway397/b9867-cpu/bin
PROMPTS=/home/user/qwen397b-run/prompts
PORT=8097
RPC=expert-box.example:50052
COMMON=(-m "$MODEL" -ngl 99 --fit off -t 16 -tb 16 -b 512 -ub 512 \
        -np 1 --host 127.0.0.1 --port "$PORT")
```

Run pp and tg as separate load sessions to preserve `ctx=640` for pp512 and `ctx=512` for tg32. For each session, send one excluded warmup followed by the source cell’s measured count: T2/T4 `n=3`; T3/T5 `n=5`.

Request body generation (exact token arrays, no prompt-cache reuse):

```bash
python3 - "$PROMPTS/pp512.txt" 1 > request.json <<'PY'
import json, re, sys
ids = [int(x) for x in re.findall(r'-?\d+', open(sys.argv[1]).read())]
json.dump({"prompt": ids, "n_predict": int(sys.argv[2]), "cache_prompt": False,
           "return_tokens": True, "stream": False, "seed": 42,
           "temperature": 0, "top_k": 1}, sys.stdout)
PY
curl --fail-with-body -sS -H 'Content-Type: application/json' \
  --data-binary @request.json "http://127.0.0.1:$PORT/completion" > response.json
```

Use `pp512.txt, n_predict=1` for pp512 and `pp1.txt, n_predict=32` for tg32. Accept server-reported `timings.prompt_per_second` / `timings.predicted_per_second`, never wall-clock throughput.

### T2-s — exact local CPU ownership

```bash
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$CUDA_BIN" \
  "$CUDA_BIN/llama-server" "${COMMON[@]}" -c 640 --n-cpu-moe 60 \
  > t2-s-pp.server.log 2>&1
# repeat as a fresh tg session with: -c 512 --n-cpu-moe 60
```

GPU1 must remain hidden/idle. This fresh server/API run is recommended instead of merely relabeling the retained T2 llama-bench aggregate, whose individual repetitions and exact Speedwagon token prompts are absent.

### T4-s — exact all-remote CPU ownership

On worker-box, with no cache and P100 hidden:

```bash
CUDA_VISIBLE_DEVICES='' LD_LIBRARY_PATH=/home/user/spillway397/b9867-cpu/bin \
  /home/user/spillway397/b9867-cpu/bin/ggml-rpc-server \
  -H expert-box.example -p 50052 -d CPU -t 16 > t4-s.rpc.log 2>&1
```

On R720:

```bash
EXPS='^blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight$=RPC0[expert-box.example:50052]'
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$CUDA_BIN" \
  "$CUDA_BIN/llama-server" "${COMMON[@]}" -c 640 \
  --rpc "$RPC" --device CUDA0,RPC0 --tensor-split 1,0 \
  -ot "$EXPS" > t4-s-pp.server.log 2>&1
# repeat as a fresh tg session with -c 512 and the same placement
```

### Future capacity-matched whole-layer cells — approved, but not part of this resume

For T3-s/T5a-s/T5b-s, first read each layer’s three fused expert-tensor byte totals from the authoritative GGUF and derive layer hotness from the retained T2 routing evidence. Use the same calibration trace and expert-ID ascending tie-break as Speedwagon. T3-s ranks layers first by captured-assignment mass of each layer’s fitted top-28 experts, then by the complete descending expert-frequency vector, then by lower expert IDs and lower layer ID. T5a-s/T5b-s use top-16 mass, then top-44 mass, then the same complete-vector/expert-ID/layer-ID tie-break.

Choose the feasible whole-layer tier partition with this deterministic lexicographic objective:

1. minimize the sum of absolute per-tier resident-byte errors;
2. minimize the maximum absolute per-tier byte error;
3. minimize the ordered vector of absolute tier errors (GPU0, GPU1, R720 RAM, worker-box tier);
4. maximize hotness assigned to faster tiers using the key above;
5. choose the lexicographically smallest layer-ID ownership map.

There is no hard “less than one layer” residual gate. For every cell report, in bytes and GB, **target, achieved, and signed delta** for GPU0 HBM2, GPU1 HBM2, R720 local CPU RAM, and worker-box remote CPU/GPU tier; assert total-byte conservation and explain the directional performance bias of each residual.

- **T3-s:** optimize the GPU1/local-RAM partition against T3’s actual resident tier bytes; GPU0 remains the dense head.
- **T5a-s:** optimize GPU0/GPU1 tier bytes, then alternate the non-VRAM layers in layer-hotness-rank order between R720 RAM and worker-box RAM while minimizing the same byte objective.
- **T5b-s:** optimize GPU0/GPU1 tier bytes, then assign the warmer contiguous layer-hotness prefix locally and colder suffix remotely while minimizing the same byte objective.

Each non-default group becomes an anchored rule of the form:

```text
^blk\.(LAYER_ALTERNATION)\.ffn_(gate|up|down)_exps\.weight$=CUDA1|CPU|RPC0[expert-box.example:50052]
```

Before launch, enumerate all 180 fused expert tensor names from the GGUF and assert exactly one owner per tensor, no gaps/overlap, byte conservation, and fit against live RAM/VRAM. The factual granularity difference must remain prominent: Speedwagon places expert IDs within layers; stock/RPC places whole layers.

## Controlled variables and unavoidable differences

Hold fixed where physically possible: exact seven model parts, exact numeric token prompts, pp512/tg32 lengths, per-source-cell repetition count, one excluded warmup, greedy seed 42, batch/ubatch 512, head GPU0, `-ngl 99`, `-t/-tb 16`, one server slot, and direct eno1 for remote cells.

Record rather than conceal:

- Full fused GGUF tensor compute vs Frankenfence per-expert shards/ghost tensors.
- Stock RPC protocol/graph scheduling vs REOP intercepts.
- Stock `llama-server` request timings vs `ff run` timing extraction.
- Stock server warmup and mmap behavior; use default mmap to match the retained T2 stock path and record page faults/swap.
- T4 CPU generation/RAM subsystem differs from R720, so T2-s→T4-s is not a pure network ablation.
- T3-s/T5a-s/T5b-s hold source quant, head offload, compute-backend class, prompts, repetitions, fabric, and process settings controlled while changing the placement unit from Speedwagon expert IDs within layers to stock whole layers. Tier-byte residuals are measured confounders: report their signed direction and expected performance bias rather than excluding the cell from direct comparison.

## Per-cell acceptance, witnesses, and cleanup

Before every cell:

1. Confirm exact b9867 source and matching server/RPC hashes; reject mixed commits/protocols.
2. Verify all seven GGUF part sizes and SHA-256 values and prompt hashes.
3. Record `free`, `df`, both GPUs, process list, route, eno1 counters, and (remote cells) pre-run ping; abort if RTT >2 ms.
4. Reject stale `llama-server`/`rpc-server`; bind only the intended ports.
5. For T3-s/T5a-s/T5b-s, validate the 180-tensor ownership map, deterministic objective receipt, target/achieved/signed-delta table, conservation, and live byte budgets before load.

Accept each request only if HTTP succeeds, prompt count is exactly 512 or 1 as intended, generated token count is exactly 1 or 32, `return_tokens` is nonempty, timings are finite/positive, and tokens are stable within the measured group. Cross-implementation token equality is recorded but not silently made a pass gate because backend arithmetic differs.

Additional real-placement witnesses:

- **T2-s:** GPU0 head activity; GPU1 unchanged; R720 RAM/RSS/page-fault delta consistent with local expert residency; no RPC socket/process.
- **T4-s:** established R720↔worker-box RPC socket; worker-box RAM delta near the described remote tensor bytes; eno1 byte delta in both directions; R720 GPU0 head activity; worker-box P100 remains baseline; server placement inventory names all 180 expert tensors on the RPC buffer. Resource deltas are asserted; log parsing alone is informational.
- Preserve raw request/response JSON, stdout/stderr, pids, binary/model hashes, RAM/VRAM/network before/after, and validation result.

After **each** cell/session: TERM the controller first, then the RPC worker; wait with timeout and KILL only if needed; prove ports closed, no matching processes, R720 V100s back near 5 MiB baseline, worker-box P100 unchanged, and RAM restored. Do not delete shared model bytes or Frankenfence shards. Append the raw result block below and return to the user before any next cell.

## Append-only update template

```markdown
### YYYY-MM-DD — CELL — PASS / FAIL / TAINTED
- Approval scope:
- Exact source/binary/model/prompt hashes:
- Exact commands and environment:
- Preflight: RAM/VRAM/disk/processes/route/RTT/interface counters:
- Placement witness: tensor counts and byte/resource deltas:
- Warmup result (excluded):
- Measured raw responses: pp/tg timings, tokens, rc/status:
- Mean ± sample SD (derived, never substituted for raw rows):
- Correctness/RPC/network witness:
- Comparison and arithmetic/topology caveats:
- Cleanup proof:
- Next-cell gate: STOPPED, awaiting approval
```

## Ambiguities and recommendations for the human gate

1. **Launch path — RESOLVED.** `-s` means the clean pinned stock llama/RPC substrate; direct recorded commands force the controlled cells because the current planner has no arbitrary-placement field.
2. **Whole-layer cells — RESOLVED.** T3-s/T5a-s/T5b-s are approved capacity-matched apples-to-apples comparators. Use the deterministic byte-error/hotness objective above, retain the requested names, report all tier residuals and directional biases, and state the factual expert-ID-versus-whole-layer granularity difference.
3. **Stock b9867 pair — APPROVED.** Provision and hash-attest an isolated matching build before T2-s; never mix the installed b9596/b9173 binaries.
4. **T2 baseline reuse?** Recommendation: rerun T2-s with exact token arrays and raw per-repetition receipts rather than reuse the aggregate-only llama-bench row.
5. **Remote cache/disk.** Recommendation: wire/no-cache only on worker-box; do not delete its FF shards merely to manufacture RPC cache space.
6. **Repetitions — RESOLVED.** Preserve source-cell counts (T2/T4 three; T3/T5 five), with one excluded warmup per group, rather than homogenize post hoc.
7. **Source origin gap.** Recommendation: treat the retained per-part hashes/content ID as authoritative for execution; separately recover and record the original quant repository before publishing provenance claims.

## Campaign-owner RTT acceptance ruling — 2026-07-22

For T5a-s and T5b-s on the dedicated-switch R720↔worker-box topology, RTT is an informational environmental witness, not a throughput/correctness acceptance criterion. This ruling supersedes the earlier automatic rejection/taint language tied to a missing or `>2 ms` RTT receipt. T5a-s is accepted on its substantive retained evidence despite its explicitly preserved historical RTT absence; no RTT-sensitive T5a claim is permitted. T5b-s must still capture pre-run and post-run RTT for both pp512 and tg32 for completeness, but RTT alone does not fail or taint the cell.

## Phase-2 provisioning receipt — 2026-07-22

**Status: PASS.** No pre-existing build or unrelated source was modified.

- Clean detached shared clone: `/home/user/spillway397/source-stock-b9867`
- Source commit: `152d337fadb93c2a099653c4072d5512c92c5bfd` (`b9867`); source status rows: `0`.
- CUDA build: Release, `GGML_RPC=ON`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, sm_70, native R720 CPU; `/home/user/spillway397/b9867-cuda/bin/llama-server`.
- Portable CPU RPC build: Release, `GGML_RPC=ON`, CUDA/native/AVX2/FMA/BMI2 off, AVX on; `/home/user/spillway397/b9867-cpu/bin/ggml-rpc-server`.
- CUDA `llama-server` SHA-256: `10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200`; runtime version `9867 (152d337fa)`.
- CPU `ggml-rpc-server` SHA-256: `adba4b54c5d0c5eade3ac37571761ae25ee34a113832c8b87d771dd54c46540e`; identical after deployment to worker-box.
- The b9867 target is named `ggml-rpc-server`, not the older `rpc-server`. The first attempted target lookup failed before compilation and is preserved in `/home/user/spillway397/evidence/build-attempt-1.txt`; both corrected targets then built successfully.
- worker-box received only the 2.4 MB CPU runtime bundle under `/home/user/spillway397/b9867-cpu/bin`; no model/weight/cache copy. Free disk remained 2.4 GB. Future remote launches omit `-c`/`LLAMA_CACHE` and hide the P100.
- Full configure/build/ldd/hash receipts: `/home/user/spillway397/evidence/` on the R720.

### Original quant verification

A fresh single streaming pass read all 240,590,681,792 bytes in 2,408.9 seconds. Every current part matched the authoritative size and SHA-256:

| Part | Bytes | SHA-256 | Result |
|---|---:|---|---|
| 00001 | 38,737,563,232 | `4ae82c0459d8ca039a738f922222a27211b5daaafcf17a9524875ea281aaa168` | PASS |
| 00002 | 39,320,725,216 | `09f77641e454535bf77bfe68c3b9e4c542e511d56155994c241da05f508fb708` | PASS |
| 00003 | 39,950,899,456 | `a931b33c0a4ca8b203833cdf382ad6f389f1a104f46cf5f6c388ab6376e28eaa` | PASS |
| 00004 | 39,319,643,872 | `a1b677f45ab2aa5e3b0e962a32b6861a6a2ef585c4df51285884e357e128c712` | PASS |
| 00005 | 39,958,223,232 | `6c5eabcce9efd6cd5796fbba5f7984f4fc1cb2973b2877d90caff9da4a0adea1` | PASS |
| 00006 | 39,109,518,656 | `9f13bb2364e31763bd40689780a59057db661612535d3e86a0d0e5aa358f9fc0` | PASS |
| 00007 | 4,194,108,128 | `bdaeeb2f4e40ef7c1eea0e93e8ef38a3b8af8905c38fe992bb46d0bd5e43baea` | PASS |

The campaign b438 algorithm (`sha256` over ordered `name:part_sha256\n` lines) recomputed source-set SHA-256 `579a61677f391168fd43726751d7fc59018219351ac61a31b4adc3eee45c5852`, exactly matching the authoritative manifest. Raw-byte concatenation SHA-256 was independently recorded as `54c78e77b5042bc82056df796c1c4abfe132df1404e93113af10f1612e8b0968`; it is a different, additional digest, not the campaign source-set algorithm. Receipt: `/home/user/spillway397/evidence/model-provenance.json`.

No original download repository record was found beside the local or NAS source. Provenance is therefore stamped `origin unavailable`; no repository was inferred. The verified bytes, model/quant, part identities, source-set hash, and prior content ID remain bound.

## T2-s execution receipt — 2026-07-22

**Status: PASS.** `-s` is the clean pinned stock llama.cpp/Spillway substrate. T2-s is the direct-stock, no-RPC cell: GPU0 owns dense/attention/KV and all 60 layers’ MoE weights are forced to local CPU by `--n-cpu-moe 60`; physical GPU1 is hidden by `CUDA_VISIBLE_DEVICES=0`.

### Controls and exact command shape

- Model/source set: verified above; full seven-part GGUF on R720 local storage.
- Prompts: pp512 SHA-256 `d601ce0ddd3aab7e11a0b3cf88e77d5f75ba999e7f9665b8083df5e41a52bc9b`; tg prompt `[27]`, SHA-256 `670671cd97404156226e507973f2ab8330d3022ca96e0c93bdbdb320c41adcaf`.
- Server: hash-attested b9867 binary above; `-ngl 99 --n-cpu-moe 60 --fit off --mmap -t 16 -tb 16 -b 512 -ub 512 -np 1`.
- pp session: `ctx=640`, one excluded warmup, three measured requests, 512 prompt tokens, one predicted token.
- tg session: `ctx=512`, one excluded warmup, three measured requests, one prompt token, 32 predicted tokens.
- Request controls: numeric token array, `cache_prompt=false`, `return_tokens=true`, `seed=42`, `temperature=0`, `top_k=1`. Fixed-length tg uses `ignore_eos=true`, matching the campaign’s exact `n_predict=32` control.
- Exact per-session command, request, response, validation, resource, server-log, and cleanup files: `/home/user/spillway397/evidence/T2-s/{pp,tg}/`.

### Honest harness correction

The first tg warmup (excluded, no measured rows) honored EOS after 13 tokens and failed the exact-32 gate. It shut down with server rc 0, closed port 8097, and returned both V100s to 5 MiB. It is preserved at `/home/user/spillway397/evidence/T2-s/tg-attempt1-eos/`. The harness then added explicit `ignore_eos=true`; updated harness SHA-256 `c4cf89a866eb1b00473a05fd11db9c32788c4696aa032c40a3e0d2e41078430a`.

### Raw accepted timings and tokens

| Group | Rep | Prompt n/cache n | Predicted n | Authoritative rate (tok/s) | Tokens |
|---|---:|---:|---:|---:|---|
| pp512 | warmup, excluded | 512/0 | 1 | 1.9001716 pp | `[220]` |
| pp512 | 1 | 512/0 | 1 | 8.9276267 pp | `[220]` |
| pp512 | 2 | 512/0 | 1 | 11.2811773 pp | `[220]` |
| pp512 | 3 | 512/0 | 1 | 11.3349317 pp | `[220]` |
| tg32 | warmup, excluded | 1/0 | 32 | 4.8368105 tg | stable 32-token stream below |
| tg32 | 1 | 1/0 | 32 | 5.0401686 tg | stable 32-token stream below |
| tg32 | 2 | 1/0 | 32 | 5.0322963 tg | stable 32-token stream below |
| tg32 | 3 | 1/0 | 32 | 4.9174740 tg | stable 32-token stream below |

Accepted tg32 token IDs, identical in warmup and all three measured repetitions:

```text
846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614
```

Derived measured results, retaining every accepted repetition:

- **pp512:** `10.5145786 ± 1.3746034 tok/s` mean ± sample SD, n=3.
- **tg32:** `4.9966463 ± 0.0686781 tok/s` mean ± sample SD, n=3.
- Versus the retained aggregate-only T2 stock row (10.41 pp / 4.96 tg), this fresh exact-prompt reproduction is +1.00% pp and +0.74% tg.
- Versus Speedwagon T2 local-CPU means (13.7891 pp / 3.0070 tg), descriptive deltas are −23.75% pp and +66.17% tg. These are preliminary cell results, not a high-bound or universal substrate verdict.

### Placement, resources, correctness, and cleanup

- Direct-stock/no-RPC path proved by the exact `--n-cpu-moe 60` command, no `--rpc`, no RPC process/socket, and physical GPU1 fixed at 5 MiB throughout.
- GPU0 model/compute residency: 8,209 MiB after pp warmup/measured work; 8,057 MiB at tg final snapshot. The 240.6 GB model therefore cannot be hidden on GPU.
- Local CPU/file residency: pp final server RSS/PSS 176.70/176.69 GiB; tg final RSS/PSS 223.55/223.54 GiB, with tg `VmSwap=0`. This and the GPU ceiling are parser-independent resource witnesses for local CPU-backed MoE placement.
- pp’s cold-to-warm path was retained, not discarded: system `pgmajfault +65,632`, `pswpin +17,972` pages, `pswpout +50,706` pages; final server `VmSwap=46,124 kB`. tg after warm residency recorded `pgmajfault +4,247`, `pswpin +36`, `pswpout +0` pages.
- All accepted HTTP/curl calls succeeded; exact prompt/predicted counts passed; cache n remained zero; pp token and full tg token stream were stable; fatal/error scans were empty.
- Both accepted sessions exited on SIGTERM with `server_wait_rc=0`; port 8097 was closed; no llama/RPC process remained; both V100s returned to 5 MiB used / 16,140 MiB free.

**Cell gate (historical):** T2-s completed before the explicit T3-s resume.

## T3-s execution receipt — 2026-07-22

**Status: PASS.** T3-s is the approved capacity-matched apples-to-apples stock comparator at whole-layer granularity. It is not silently relabeled expert-ID placement: Speedwagon distributes selected experts within every layer; T3-s assigns complete fused expert tensors for selected layers while holding source quant, GPU/CPU backend classes, prompts, repetitions, head placement, and process controls fixed.

### Deterministic placement derivation

- Source layer bytes came directly from the verified seven-part GGUF. The 60 routed-expert layers comprise 30 layers of 4,177,526,784 bytes and 30 of 3,623,878,656 bytes; total 234,042,163,200 bytes.
- Speedwagon T3 runtime targets: GPU1 HBM2 12,799,180,800 bytes; R720 local CPU RAM 221,242,982,400 bytes.
- Calibration/hotness input: retained T2 tg32-r1 trace, 1,920 events / 19,200 assignments, SHA-256 `e58333062d956ab10a110b6b3538f405a0ae4a82b3815f3216f1281be2428e63`.
- Objective, in order: minimize sum absolute tier-byte error; minimize maximum tier error; minimize ordered `(GPU1, CPU)` absolute errors; maximize fitted top-28 captured-assignment mass; maximize complete descending expert-frequency vectors with expert-ID ascending ties; choose lexicographically smallest layer IDs.
- An initial brute-force subset formulation timed out after 120 seconds without producing a placement or launching a model. The exact optimizer was reformulated over the two observed byte classes; for each class count it chooses the deterministic hottest prefix, preserving the same objective over all possible subsets.
- Closest byte class is three large layers. Hotness/tie-break selected GPU1 layers **3, 27, 39**, whose top-28 captured masses were 219, 224, and 222 assignments respectively.
- Planning receipts: `/home/user/spillway397/evidence/T3-s/{layer-bytes.json,placement.json,tensor-ownership.json}`. Placement SHA-256 `26195a649a607e4c658b35ba3b42ce461df6c761a678fac76b5cb59d0071b5ab`; ownership SHA-256 `c8aeb54f71b72f926ce29527bc58f5b7dd2baf4d26c469eef4135a785f17b56e`.

| Routed-expert tier | Target bytes | Achieved bytes | Signed delta | Delta vs target |
|---|---:|---:|---:|---:|
| GPU0 HBM2 (head; no routed-expert target) | 0 | 0 | 0 | n/a |
| GPU1 HBM2 | 12,799,180,800 | 12,532,580,352 | **−266,600,448** | −2.08295% |
| R720 local CPU RAM | 221,242,982,400 | 221,509,582,848 | **+266,600,448** | +0.12050% |
| **Conserved total** | **234,042,163,200** | **234,042,163,200** | **0** | exact |

Directional bias: T3-s places 0.266600448 GB less routed-expert weight in fast GPU1 HBM2 and the same amount more in slower local CPU RAM. This biases T3-s slower, conservatively against stock. The residual is measured and directional; it is not used to post-hoc “correct” throughput and cannot by itself be claimed to explain the full timing delta.

### Ownership and controls

- Exact ownership: 9 fused tensors / 12,532,580,352 bytes on CUDA1; 171 fused tensors / 221,509,582,848 bytes on CPU; 180/180 unique tensors, gaps=0, overlaps=0.
- CUDA1 rule: `^blk\.(3|27|39)\.ffn_(gate|up|down)_exps\.weight$=CUDA1`; the complementary 57-layer anchored rule targets CPU.
- Runtime: attested clean-stock b9867 `llama-server` SHA-256 `10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200`.
- Placement controls: `CUDA_VISIBLE_DEVICES=0,1`, `-ngl 99 --fit off --mmap --device CUDA0,CUDA1 --tensor-split 1,0`, the two disjoint `-ot` rules, `-t 16 -tb 16 -b 512 -ub 512 -np 1`.
- pp: ctx 640; tg: ctx 512. Both use one excluded warmup plus **five** measured repetitions, as required by the brief for T3.
- Requests use exact numeric prompt arrays, `cache_prompt=false`, `return_tokens=true`, `seed=42`, greedy temperature 0/top-k 1, and `ignore_eos=true` for fixed length.
- Harness SHA-256: `51e0f5b3b93c6b5711c46b788ca167fa5533a819fccb220a2c0e41bad0cd9e8d`.

### Raw accepted timings and tokens

| Group | Rep | Prompt n/cache n | Predicted n | Authoritative rate (tok/s) | Tokens |
|---|---:|---:|---:|---:|---|
| pp512 | warmup, excluded | 512/0 | 1 | 7.7325730 pp | `[220]` |
| pp512 | 1 | 512/0 | 1 | 7.6324555 pp | `[220]` |
| pp512 | 2 | 512/0 | 1 | 7.5892561 pp | `[220]` |
| pp512 | 3 | 512/0 | 1 | 7.6256498 pp | `[220]` |
| pp512 | 4 | 512/0 | 1 | 7.5742018 pp | `[220]` |
| pp512 | 5 | 512/0 | 1 | 7.5702400 pp | `[220]` |
| tg32 | warmup, excluded | 1/0 | 32 | 4.9734194 tg | stable 32-token stream below |
| tg32 | 1 | 1/0 | 32 | 4.9343378 tg | stable 32-token stream below |
| tg32 | 2 | 1/0 | 32 | 5.0171107 tg | stable 32-token stream below |
| tg32 | 3 | 1/0 | 32 | 4.6309086 tg | stable 32-token stream below |
| tg32 | 4 | 1/0 | 32 | 4.7763996 tg | stable 32-token stream below |
| tg32 | 5 | 1/0 | 32 | 4.8789100 tg | stable 32-token stream below |

Accepted tg32 token IDs, identical in warmup and all five measured repetitions:

```text
846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614
```

Derived results, retaining every accepted repetition:

- **T3-s pp512:** `7.5983606 ± 0.0290021 tok/s`, n=5.
- **T3-s tg32:** `4.8475334 ± 0.1493840 tok/s`, n=5.
- Versus Speedwagon T3 current-native (15.5340 pp / 4.9098 tg), descriptive capacity-matched deltas are **−51.09% pp** and **−1.27% tg**.
- Versus T2-s all-local-CPU (10.5146 pp / 4.9966 tg), moving the closest feasible whole-layer capacity to GPU1 changed pp by **−27.73%** and tg by **−2.98%** on this route.
- These are preliminary topology/granularity results, not a high-bound or categorical stock/seam verdict. The pp and tg responses differ sharply; neither may stand in for the other.

### Runtime placement, resources, errors, and cleanup

- The b9867 loader independently reports `CUDA1 model buffer size = 11952.00 MiB`, byte-exact with 12,532,580,352 planned bytes, plus a 149.02 MiB CUDA1 compute buffer. GPU0 dense model buffer is 5,689.03 MiB and contains no routed-expert target tensors.
- Parser-independent GPU snapshots: pp loaded/final GPU1 12,459/12,581 MiB and GPU0 8,065/8,209 MiB; tg final GPU1 12,459 MiB and GPU0 8,057 MiB.
- Local mapped residency: pp final RSS/PSS 219.88/219.87 GiB; tg final 219.77/219.77 GiB; both `VmSwap=0`.
- Warm cache/page-pressure witnesses: pp `pgmajfault +139`, `pswpin +51`, `pswpout +0` pages; tg `pgmajfault +5`, `pswpin +5`, `pswpout +0`.
- Readiness: pp 16 seconds; tg 18 seconds. All accepted HTTP calls succeeded, counts and expected tokens passed, cache n stayed zero, and both fatal/error scans were empty.
- Both sessions terminated with `server_wait_rc=0`; port 8097 closed; no llama/RPC process remained; both V100s returned to 5 MiB used / 16,140 MiB free.
- Raw session evidence: `/home/user/spillway397/evidence/T3-s/{pp,tg}/`.

**Cell gate (historical):** T3-s completed before the explicit exact T4-s resume.

## T4-s execution receipt — 2026-07-22

**Status: PASS.** T4-s is the exact stock ownership comparator: R720 physical GPU0 owns head/dense/attention/KV; all 180 routed-expert fused tensors are resident and computed on the worker-box CPU over direct eno1 1 GbE. Physical GPU1 and the worker P100 are excluded. Stock RPC/full-GGUF arithmetic and protocol still differ from Speedwagon REOP/expert shards; this remains a preliminary topology cell, not a high-bound claim.

### Exact ownership, binaries, and controls

- Ownership map: 180/180 unique routed-expert tensors, 234,042,163,200 bytes, all targeted to `RPC0[expert-box.example:50052]`; gaps=0, overlaps=0.
- Override: `^blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight$=RPC0[expert-box.example:50052]`.
- R720 head: clean-stock b9867 `llama-server`, SHA-256 `10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200`; `CUDA_VISIBLE_DEVICES=0`, `-ngl 99 --fit off --mmap --rpc expert-box.example:50052 --device CUDA0,RPC0 --tensor-split 1,0`, `-t 16 -tb 16 -b 512 -ub 512 -np 1`.
- worker-box: portable CPU-only b9867 `ggml-rpc-server`, SHA-256 `adba4b54c5d0c5eade3ac37571761ae25ee34a113832c8b87d771dd54c46540e`; `CUDA_VISIBLE_DEVICES=''`, `-H expert-box.example -p 50052 -d CPU -t 16`; no `-c`, no `LLAMA_CACHE`, no model/weight copy.
- RPC discovery exposed only `RPC0: expert-box.example:50052 (253535 MiB free)`. The CPU-only worker linkage contains no CUDA library.
- Prompts and request controls match T2-s/T3-s: exact numeric pp512 and `[27]` tg prompts, fixed `ctx=640/512`, `cache_prompt=false`, greedy seed 42/top-k 1, `ignore_eos=true`, one excluded warmup, and the brief-locked **n=3** measured repetitions.
- Ownership SHA-256: `236fb264625a561ebcff037704bca1af3162e8bf5db2b80c12a52466e3af47ac`; head harness SHA-256 `a5778951e98fe0b04735ee917fc8aaa06b2a8afffbb2dccca71f81f8841ad149`.
- Final worker harness hashes: sampler `ce67dd594870c7ac310f705aa44f87ddcfdf188536ddadfe0ddd2c30e30cff82`; start `e199f550c80bcbdcd0a988a5c072ffc04da397bb84cab830230c204e3a814392`; stop `e18760437f4cbd82b112279506a90dfc59c0cdd69e4a2d169bf51d992815d770`; wrapper `a6f713a10c0998034c88a8a50076b09f45c8dfbaef0285a6e159b611e4bd3091`.

### Honest no-disk-fallback correction

- pp remained resident with worker `VmSwap=0` in every sample and is accepted as run.
- The first tg attempt passed its initial top-level timing gates but was rejected during the final residency audit: worker `VmSwap` was 4.60 GB at readiness and 3.09 GB during measured repetitions 1–2, reaching zero only by repetition 3. Its 3.2641 tok/s mean is **tainted and excluded**, not a campaign result. Raw evidence is preserved as `tg-attempt1-swap/` on both hosts.
- Passwordless sudo was unavailable, so no host-wide swap setting was changed. A tested unprivileged cgroup-v2 user service was used for the final tg worker with `MemorySwapMax=0`.
- Accepted tg ran under `/user.slice/user-1000.slice/user@1000.service/app.slice/t4-rpc-tg.service`; `memory.swap.max=0`, live/final `memory.swap.current=0`, and all **1,456** final RPC process samples had `VmSwap=0`.
- Both accepted worker logs report `local cache : n/a`. No file over 100 MB exists under `/home/user/spillway397` on worker-box; the CPU bundle is 2.4 MB and T4 evidence is small. Disk remained about 2.3 GB free. Thus accepted pp/tg used resident RAM, not RPC disk cache or worker model files.

### Initial tensor transfer/load — separate from steady requests

The server did not issue a prompt until after readiness. Loader attribution was byte-exact in both accepted sessions:

```text
RPC0[expert-box.example:50052] model buffer size = 223200.00 MiB
223200 MiB × 2^20 = 234,042,163,200 bytes
```

| Session | Load elapsed | R720 TX | R720 RX | Worker RX (aligned sampler) | Worker max RSS | Worker CPU ticks | RX drops head/worker | RX/TX errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pp | 2,840.802 s | 244.728890 GB | 2.138544 GB | 245.380280 GB | 218.233 GiB | 122,919 | 1,448 / 1,449 | 0 / 0 |
| tg, accepted no-swap | 2,826.845 s | 244.727716 GB | 2.064959 GB | 245.372870 GB | 217.976 GiB | 125,819 | 1,462 / 1,461 | 0 / 0 |

R720 transmit exceeds described tensor bytes by about 10.687 GB per load (RPC framing/metadata/protocol traffic). That overhead is reported, not folded into steady inference. Worker samples are aligned to head phase timestamps within about one second; head NIC counters are the authoritative exact phase boundaries. `rx_dropped` increases are retained as a link caveat, while protocol requests, tokens, and error counters remain exact.

### Raw accepted steady timings, traffic, and worker work

| Group | Rep | Rate (tok/s) | R720 TX | R720 RX | Worker CPU ticks (aligned) | Prompt/cache/predicted |
|---|---:|---:|---:|---:|---:|---|
| pp512 | warmup, excluded | 9.9405622 pp | 599.856 MB | 531.259 MB | 62,673 | 512/0/1 |
| pp512 | 1 | 9.9576316 pp | 599.851 MB | 531.115 MB | 63,319 | 512/0/1 |
| pp512 | 2 | 10.6727561 pp | 599.852 MB | 531.181 MB | 57,636 | 512/0/1 |
| pp512 | 3 | 10.6798777 pp | 599.851 MB | 531.232 MB | 57,512 | 512/0/1 |
| tg32 | warmup, excluded | 2.9576816 tg | 59.238 MB | 34.167 MB | 16,462 | 1/0/32 |
| tg32 | 1 | 3.6448707 tg | 59.271 MB | 34.176 MB | 13,796 | 1/0/32 |
| tg32 | 2 | 3.3842021 tg | 59.316 MB | 34.225 MB | 14,108 | 1/0/32 |
| tg32 | 3 | 3.2471292 tg | 59.261 MB | 34.184 MB | 14,084 | 1/0/32 |

Every pp output was `[220]`. Accepted tg warmup and all three measured repetitions produced the same fixed 32-token stream:

```text
846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614
```

Derived accepted results, retaining every measured repetition:

- **T4-s pp512:** `10.4367552 ± 0.4149484 tok/s`, n=3.
- **T4-s tg32:** `3.4254007 ± 0.2020460 tok/s`, n=3, enforced zero-swap.
- Versus exact-ownership Speedwagon T4 (10.9571 pp / 2.1311 tg), descriptive deltas are **−4.75% pp** and **+60.73% tg**.
- Versus T2-s local CPU (10.5146 pp / 4.9966 tg), moving all routed experts over direct 1 GbE changed pp by **−0.74%** and tg by **−31.45%**.
- These are cell-specific preliminary results. Different protocol/arithmetic remains a factual implementation difference; the deltas do not establish a universal high bound or blanket winner.

### Placement, correctness, network, and cleanup witnesses

- Actual placement: exact 223,200 MiB RPC model buffer; head final GPU0 was 6,489 MiB pp / 6,341 MiB tg; physical GPU1 stayed 5 MiB. Head RSS was only about 1.2–1.3 GB after load, while the worker held the 218 GiB-class pool.
- No worker GPU: CPU-only binary and `-d CPU`, P100 5 MiB baseline/final and 0% utilization throughout accepted samples. The accepted tg sampler showed only `0, 5, 16265, 0`.
- Real remote compute: worker CPU ticks increased by 57,512–63,319 per measured pp and 13,796–14,108 per measured tg, alongside bidirectional per-request network traffic.
- Every accepted HTTP call succeeded; prompt/cache/predicted counts were exact; tokens were stable; head fatal/RPC error scans were empty; interface rx/tx errors were zero. Per-request `rx_dropped` increments were 24–28 for pp and 5 for tg and remain explicit caveats.
- Direct-link RTT passed before and after: 0.258 ms pre-run and 0.300 ms post-run mean, both below 2 ms.
- Both head sessions exited with `server_wait_rc=0`. CPU RPC has no graceful signal handler; controlled TERM therefore records expected worker rc 143. All ports closed, worker RAM returned to 244 GiB available, both V100s and P100 returned to 5 MiB, and no llama/RPC process or transient cgroup unit remained.
- Machine summary SHA-256 `5e389d7556ce1c0be96546592275f1ae61d0b8543281364e28abcb6654ce0e61`: `/home/user/spillway397/evidence/T4-s/final-summary.json`.
- Raw head evidence: `/home/user/spillway397/evidence/T4-s/{pp,tg}/` on R720. Raw worker evidence uses the same path on worker-box. Excluded tg evidence is under `tg-attempt1-swap/`.

**Cell gate (historical):** T4-s completed before the explicit T5a-s resume.

## T5a-s execution receipt — 2026-07-22

**Status: PASS (accepted under the campaign-owner RTT ruling).** Both planned sessions completed and their retained timing, placement, resource, token, and cleanup evidence is internally consistent. Neither the pp512 nor tg32 evidence contains a pre-run or post-run RTT measurement; that historical absence is preserved and no latency is inferred after the fact. On this dedicated-switch R720↔worker-box topology, RTT is an informational environmental witness rather than a throughput/correctness acceptance criterion. T5a-s therefore passes on its substantive evidence, but it does not support an RTT-sensitive claim or a claim about the link’s exact latency during those sessions.

T5a-s is the approved capacity-matched **whole-layer approximation** of Speedwagon T5-A, not expert-ID-equivalent placement. The stock head assigns complete fused routed-expert tensors to two V100 HBM2 tiers, then alternates the remaining non-VRAM layers local-first between R720 RAM and worker-box RAM in deterministic layer-hotness order. Stock RPC/full-GGUF arithmetic and protocol remain different from REOP/expert shards.

### Deterministic placement and byte receipt

- Calibration input: retained T2 tg32-r1 trace, 1,920 events / 19,200 assignments, SHA-256 `e58333062d956ab10a110b6b3538f405a0ae4a82b3815f3216f1281be2428e63`.
- Hotness key: top-16 captured-assignment mass, then top-44 mass, then the complete descending expert-frequency vector, expert-ID ascending ties, and layer ID ascending.
- Optimizer: deterministic dynamic program over the two measured whole-layer byte classes, using the brief's four-tier byte-error objective and local-first alternating remainder rule. The retained bound proves that placements outside the searched GPU layer-count bounds cannot beat the selected absolute-error sum.
- Planning evidence: R720 `/home/user/spillway397/evidence/T5a-s/placement.json` SHA-256 `e53d7e888335857bc19f6a240f45ab221ba2532f22c84dd6a3357e8cbe2a1c88`; `/home/user/spillway397/evidence/T5a-s/tensor-ownership.json` SHA-256 `72197b2f71617936267cea8e8e72d618e22dedd6f6dee6d504b217974ea4bd90`.

| Routed-expert tier | Whole layers | Fused tensors | Target bytes (GB) | Achieved bytes (GB) | Signed delta |
|---|---|---:|---:|---:|---:|
| GPU0 HBM2 | 29, 38 | 6 | 7,313,817,600 (7.313817600) | 7,247,757,312 (7.247757312) | **−66,060,288 bytes** (−0.066060288 GB) |
| GPU1 HBM2 | 3, 27, 57 | 9 | 12,799,180,800 (12.799180800) | 12,532,580,352 (12.532580352) | **−266,600,448 bytes** (−0.266600448 GB) |
| R720 local CPU RAM | 2, 4, 5, 7, 8, 10, 11, 12, 15, 16, 17, 20, 21, 24, 25, 28, 30, 31, 32, 33, 37, 40, 41, 43, 44, 46, 50, 51 | 84 | 106,964,582,400 (106.964582400) | 107,005,083,648 (107.005083648) | **+40,501,248 bytes** (+0.040501248 GB) |
| worker-box remote CPU RAM | 0, 1, 6, 9, 13, 14, 18, 19, 22, 23, 26, 34, 35, 36, 39, 42, 45, 47, 48, 49, 52, 53, 54, 55, 56, 58, 59 | 81 | 106,964,582,400 (106.964582400) | 107,256,741,888 (107.256741888) | **+292,159,488 bytes** (+0.292159488 GB) |
| **Conserved total** | **60** | **180** | **234,042,163,200** | **234,042,163,200** | **0** |

Coverage is 180/180 unique fused expert tensors, with zero gaps and zero overlaps. Directional bias is conservative against speed: both HBM2 tiers are under target, while slower RAM is over target; in particular, the remote tier is 292,159,488 bytes over target. The 40,501,248-byte local-RAM excess is locally faster than remote RAM, but it does not offset the two HBM2 deficits or the larger remote excess. No throughput correction is applied.

### Exact controls, commands, and runtime buffers

- Source and binaries: clean stock b9867 commit `152d337fadb93c2a099653c4072d5512c92c5bfd`; R720 `llama-server` SHA-256 `10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200`; worker-box CPU-only `ggml-rpc-server` SHA-256 `adba4b54c5d0c5eade3ac37571761ae25ee34a113832c8b87d771dd54c46540e`.
- Model provenance receipt SHA-256: `34f4d48b3e8f5ec8f5787ea87b785641bb793a910fea523bf928bbdf9cd9f711`; it binds the seven already-verified source parts documented above.
- Prompts: pp512 SHA-256 `d601ce0ddd3aab7e11a0b3cf88e77d5f75ba999e7f9665b8083df5e41a52bc9b`; tg `[27]` SHA-256 `670671cd97404156226e507973f2ab8330d3022ca96e0c93bdb320c41adcaf`.
- Head controls: `CUDA_VISIBLE_DEVICES=0,1`, `-ngl 99 --fit off --mmap --rpc expert-box.example:50052 --device CUDA0,CUDA1,RPC0 --tensor-split 1,0,0`, four disjoint anchored `-ot` rules, `-t 16 -tb 16 -b 512 -ub 512 -np 1`; pp `ctx=640`, tg `ctx=512`.
- Worker controls: `CUDA_VISIBLE_DEVICES=''`, `ggml-rpc-server -H expert-box.example -p 50052 -d CPU -t 16`; no `-c`, no `LLAMA_CACHE`, `memory.swap.max=0` in dedicated `t5a-rpc-{pp,tg}.service` cgroups.
- Requests: exact numeric arrays, `cache_prompt=false`, `return_tokens=true`, greedy seed 42 / temperature 0 / top-k 1, and `ignore_eos=true`; one excluded warmup plus five measured repetitions per group.
- Exact commands: R720 `/home/user/spillway397/evidence/T5a-s/{pp,tg}/command.txt`; worker-box `/home/user/spillway397/evidence/T5a-s/{pp,tg}/rpc-command.txt`.
- Loader model buffers, identical across sessions: `CUDA0 = 12,601.03 MiB` total model buffer (includes the dense head plus its 7,247,757,312 routed-expert bytes), `CUDA1 = 11,952.00 MiB` (byte-exact 12,532,580,352 routed-expert bytes), and `RPC0 = 102,288.00 MiB` (byte-exact 107,256,741,888 routed-expert bytes).
- pp compute/runtime buffers: CUDA0 KV 22.50 MiB, recurrent-state 186.33 MiB, compute 1,804.79 MiB; CUDA1 compute 149.02 MiB; RPC0 compute 149.02 MiB; CUDA host 16.77 MiB.
- tg compute/runtime buffers: CUDA0 KV 15.00 MiB, recurrent-state 186.33 MiB, compute 1,804.54 MiB; CUDA1 compute 149.02 MiB; RPC0 compute 149.02 MiB; CUDA host 16.52 MiB.

### Load, network, and resource witnesses

The head phase receipts span launch through API readiness; the shorter readiness-poll counters were 1,276 seconds pp and 1,272 seconds tg.

| Session | Head launch→ready | Head TX / RX | Aligned worker RX / TX | Worker CPU ticks | Worker max RSS |
|---|---:|---:|---:|---:|---:|
| pp | 1,290.624396 s | 112,154,222,951 / 985,043,649 bytes | 112,451,592,164 / 1,043,853,198 bytes | 47,347 | 100.0598 GiB |
| tg | 1,287.630571 s | 112,156,771,665 / 961,600,677 bytes | 112,454,247,544 / 1,018,907,132 bytes | 55,268 | 99.8982 GiB |

- Direct route and link were recorded on both hosts as `eno1`, 1,000 Mb/s, full duplex, link detected. RPC sockets were established from R720 to `expert-box.example:50052` and the loader independently reported the exact remote buffer above.
- Interface RX/TX errors remained zero. Load-phase `rx_dropped` increased by 657 pp and 652 tg on the head; measured requests added 22–24 drops each pp and 6–7 each tg. These retained drops are a network caveat, not omitted telemetry.
- Measured pp requests moved 272,315,040–272,321,392 head-TX bytes and 239,104,860–239,306,323 head-RX bytes each. Measured tg requests moved 26,565,038–26,642,019 head-TX bytes and 15,263,604–15,319,493 head-RX bytes each.
- Aligned worker CPU deltas were 22,818–30,026 ticks per measured pp request and 8,358–9,689 per measured tg request, independently witnessing remote work alongside bidirectional traffic.
- R720 final process RSS was 166,607,560 kB pp and 166,492,744 kB tg; process `VmSwap` was 0 kB in every retained loaded/warmup/repetition/final snapshot. Final GPU snapshots were CUDA0/CUDA1 15,121/12,581 MiB pp and 14,969/12,459 MiB tg.
- The worker-box worker sampler retained 805 pp samples and 704 tg samples; maximum `VmSwap` was 0 kB throughout. The P100 sample was invariant at `0% utilization, 5 MiB used, 16,265 MiB free, 0% memory utilization`, proving it was unused.
- RPC logs report `local cache : n/a`. The worker disk remained at approximately 2.467 GB available; no model or disk-cache bytes were placed there.
- **Historically absent informational witness:** searches of the complete T5a-s evidence trees on both hosts found no pre-run ping, post-run ping, or RTT statistic for pp or tg. Link speed, traffic, socket, and error counters do not reconstruct those values. Under the campaign-owner ruling for this dedicated-switch topology, RTT is informational and non-blocking; this absence is retained as a limitation, and no RTT-sensitive claim is made.

### Raw timings, tokens, and cache behavior

| Group | Rep | Prompt/cache/predicted n | Authoritative rate (tok/s) | Tokens |
|---|---:|---:|---:|---|
| pp512 | warmup, excluded | 512/0/1 | 11.4237097 pp | `[220]` |
| pp512 | 1 | 512/0/1 | 10.5662180 pp | `[220]` |
| pp512 | 2 | 512/0/1 | 11.0275984 pp | `[220]` |
| pp512 | 3 | 512/0/1 | 11.6129875 pp | `[220]` |
| pp512 | 4 | 512/0/1 | 10.6085247 pp | `[220]` |
| pp512 | 5 | 512/0/1 | 11.1712740 pp | `[220]` |
| tg32 | warmup, excluded | 1/0/32 | 2.8539370 tg | stable 32-token stream below |
| tg32 | 1 | 1/0/32 | 2.9193572 tg | stable 32-token stream below |
| tg32 | 2 | 1/0/32 | 2.8705017 tg | stable 32-token stream below |
| tg32 | 3 | 1/0/32 | 2.9031197 tg | stable 32-token stream below |
| tg32 | 4 | 1/0/32 | 2.8763686 tg | stable 32-token stream below |
| tg32 | 5 | 1/0/32 | 2.8148705 tg | stable 32-token stream below |

The tg32 token IDs were identical in the excluded warmup and all five measured repetitions:

```text
846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614
```

Derived measured summaries, retaining all five repetitions:

- **T5a-s pp512: `10.9973205 ± 0.4322135 tok/s`, n=5.**
- **T5a-s tg32: `2.8768436 ± 0.0399342 tok/s`, n=5.**
- Every warmup and measured response passed its exact prompt/predicted count checks; pp tokens and the full tg token stream were stable; `cache_n=0` throughout; all validation error arrays and server fatal/error scans were empty.
- These rates are accepted topology observations under the campaign-owner RTT ruling. The historical RTT absence remains explicit, so they must not be used for an RTT-sensitive comparison.

### Return codes, cleanup, and evidence locations

- Both head sessions terminated controller-first with `server_wait_rc=0`; port 8097 closed and both V100s returned to 5 MiB used / 16,140 MiB free.
- The CPU RPC server has no graceful signal handler. After each head stopped, controlled worker TERM produced the expected `rpc_exit=143`; port 50052 closed, worker RAM returned to about 262.37 GB available, the P100 remained at its 5 MiB baseline, and no RPC socket remained.
- Worker available disk after cleanup was 2,467,315,712 bytes pp and 2,466,643,968 bytes tg. The dedicated no-swap worker had no model/cache footprint to remove.
- R720 raw evidence: `/home/user/spillway397/evidence/T5a-s/`, especially `{pp,tg}/{summary.json,head-phases.jsonl,resource-*.txt,server.log,cleanup.txt}` and `pp/combined-worker-head.json`.
- worker-box raw evidence at the same absolute root: `/home/user/spillway397/evidence/T5a-s/`, especially `{pp,tg}/{worker-sampler.jsonl,no-swap-cgroup.txt,rpc.log,rpc-exit.txt,worker-cleanup.txt}`.

**Acceptance verdict: PASS under the campaign-owner RTT ruling.** Placement, timing, token, cache, resource, no-swap, P100, return-code, and cleanup witnesses pass. Historical pre/post RTT is absent for both sessions and cannot be reconstructed; RTT is informational and non-blocking on this dedicated-switch topology, and no RTT-sensitive claim is made. Per human decision, do not rerun T5a-s.

**Cell gate:** STOPPED. T5b-s was not started or configured and remains blocked pending a separate explicit resume.

## T5b-s pp512 durable checkpoint — 2026-07-22

**Checkpoint status: PASS; tg32 not yet started.** The exact T5b-s whole-layer map covers 180/180 routed-expert tensors with no gaps/overlap and conserves 234,042,163,200 bytes. Re-attestation passed all seven model part SHA-256 values and the source-set digest. Signed tier deltas are GPU0 **+487,587,840 B**, GPU1 **−266,600,448 B**, R720 local RAM **+594,149,376 B**, and worker-box remote RAM **−815,136,768 B**.

- Accepted pp512: one excluded warmup plus five measured requests; rates `8.7467634, 10.3413803, 9.3903025, 9.8844376, 10.5685086 tok/s`.
- Mean ± sample SD: **`9.7862785 ± 0.7360444 tok/s`, n=5**. All outputs were stable `[220]`, prompt/cache/predicted counts were 512/0/1, and validation/error scans passed.
- Head launch→ready: `1,292.971388 s`. Runtime model buffers: CUDA0 `13,129.03 MiB`, CUDA1 `11,952.00 MiB`, RPC0 `101,232.00 MiB` = byte-exact `106,149,445,632 B` remote.
- RTT was captured as required: `0.301 ms` pre-run and `0.311 ms` post-run mean, 0% loss. RTT remains informational/non-blocking under the campaign-owner ruling.
- No-swap/no-cache/P100 controls passed: head and worker max `VmSwap=0`; worker cgroup `memory.swap.max=0`; RPC `local cache : n/a`; P100 stayed at 5 MiB/0%. Head rc 0 and expected CPU RPC TERM rc 143 were recorded; ports closed and both V100s returned to 5 MiB.
- Versus Speedwagon T5-B pp512 (`18.1906603 tok/s`), the descriptive whole-layer stock/RPC delta is **−46.20%**. This is a capacity-matched topology comparison, not expert-ID-equivalent placement or a categorical substrate bound.
- Accepted checkpoint: `/home/user/spillway397/evidence/T5b-s/pp/checkpoint.json` (SHA-256 `d391b0dc3511ad270705d7361d51753de7963384d2050c5dff71ca6feeb789a5`). Raw head evidence is under `/home/user/spillway397/evidence/T5b-s/pp/` on R720; raw worker evidence is under the same absolute root on worker-box and copied into the R720 `worker-copy/` subdirectory.
- Excluded pre-load harness attempt: `/home/user/spillway397/evidence/T5b-s/pp-attempt1-rtt-shell/`; an RTT helper shell declaration failed before RPC discovery or model launch, and clean teardown is proved. It contributes no timing row.

**Checkpoint gate:** durable pp evidence and this brief update were written before tg32. Proceed only with the already approved T5b-s tg32 session; do not start another cell or model.

## T5b-s final execution receipt — 2026-07-22

**Status: PASS.** T5b-s is the approved capacity-matched whole-layer stock/RPC approximation of Speedwagon T5-B: complete routed-expert tensors for selected layers occupy two V100 HBM2 tiers, the warmer contiguous non-HBM layer prefix is local on R720 CPU RAM, and the colder suffix is remote on worker-box CPU RAM. It is not expert-ID-equivalent placement. All substantive acceptance gates passed, including four informational RTT receipts; no other cell or model was started.

### Identity, deterministic placement, and signed byte receipt

- Clean stock source remained at b9867 commit `152d337fadb93c2a099653c4072d5512c92c5bfd`, source status clean. R720 `llama-server` SHA-256: `10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200`. worker-box CPU-only `ggml-rpc-server` SHA-256: `adba4b54c5d0c5eade3ac37571761ae25ee34a113832c8b87d771dd54c46540e`.
- A fresh full-byte pass rehashed all seven GGUF parts: 7/7 exact, 240,590,681,792 bytes, source-set SHA-256 `579a61677f391168fd43726751d7fc59018219351ac61a31b4adc3eee45c5852`, content ID `sha256:b1f960cb78555b5d511a168f18c8774315c45d7e70eea2686bf9da9dd2a8dc88`. The original quant repository remains unavailable; no origin was invented.
- Direct GGUF enumeration independently matched all 180 routed-expert tensor names/bytes, three per layer, total 234,042,163,200 bytes. Coverage is 180/180 unique, gaps 0, overlaps 0, and conservation exact.
- Calibration trace and complete hotness key match T5a-s/Speedwagon T5-B. The exact dynamic program enforced one local hotness prefix followed by one remote suffix after removing HBM layers. Placement SHA-256: `f85600e41737cdf614e76971899a942b0000b67e59c23fc4139daf2f2652d1b2`; ownership SHA-256: `3279dbfeb447173db8a7142cdfbffd39a3aace77fd73ed2f22554aa10cf8c845`.

| Routed-expert tier | Whole layers | Tensors | Target bytes (GB) | Achieved bytes (GB) | Signed delta |
|---|---|---:|---:|---:|---:|
| GPU0 HBM2 | 3, 41 | 6 | 7,313,817,600 (7.313817600) | 7,801,405,440 (7.801405440) | **+487,587,840 B** (+0.487587840 GB) |
| GPU1 HBM2 | 24, 27, 36 | 9 | 12,799,180,800 (12.799180800) | 12,532,580,352 (12.532580352) | **−266,600,448 B** (−0.266600448 GB) |
| R720 local CPU RAM | 2, 20–23, 25–26, 28–35, 37–40, 42, 45–46, 49–50, 52, 55–57 | 84 | 106,964,582,400 (106.964582400) | 107,558,731,776 (107.558731776) | **+594,149,376 B** (+0.594149376 GB) |
| worker-box remote CPU RAM | 0–1, 4–19, 43–44, 47–48, 51, 53–54, 58–59 | 81 | 106,964,582,400 (106.964582400) | 106,149,445,632 (106.149445632) | **−815,136,768 B** (−0.815136768 GB) |
| **Conserved total** | **60** | **180** | **234,042,163,200** | **234,042,163,200** | **0** |

The residual direction is mixed: extra GPU0 and local-RAM bytes plus fewer remote bytes favor stock, while the GPU1 deficit disfavors it. No post-hoc throughput correction is applied. The 28 non-HBM warmer layers are one local prefix and the remaining 27 are one colder remote suffix in the deterministic hotness order.

### Exact controls, runtime placement, and load witnesses

- Head controls in both sessions: `CUDA_VISIBLE_DEVICES=0,1`, `-ngl 99 --fit off --mmap --rpc expert-box.example:50052 --device CUDA0,CUDA1,RPC0 --tensor-split 1,0,0`, four disjoint anchored `-ot` rules, `-t 16 -tb 16 -b 512 -ub 512 -np 1`; pp ctx 640, tg ctx 512. Final head-harness SHA-256: `fefada7e9377cdf9f7cecc0e262fb96f77b6963595431f779d97703fb14de9ba`.
- Worker controls: P100 hidden, CPU-only `ggml-rpc-server -H expert-box.example -p 50052 -d CPU -t 16`, no `-c`, no `LLAMA_CACHE`, dedicated `MemorySwapMax=0` cgroups. Start/stop/wrapper hashes are recorded under the worker evidence root.
- Requests used exact numeric token arrays, `cache_prompt=false`, `return_tokens=true`, `stream=false`, seed 42, temperature 0, top-k 1, and `ignore_eos=true`; each session used one excluded warmup plus five measured requests.
- Loader attribution was identical in both sessions: CUDA0 model buffer `13,129.03 MiB`, CUDA1 `11,952.00 MiB`, RPC0 `101,232.00 MiB`, with RPC0 byte-exact at 106,149,445,632 B. pp head launch→ready was `1,292.971388 s`; tg was `1,295.591114 s`.
- pp load moved 110.996893 GB head TX / 0.950016 GB RX; tg moved 110.996746 GB TX / 0.980570 GB RX. Interface RX/TX errors remained zero. Load-phase head `rx_dropped` increased by 663 pp and 648 tg and remains an explicit link caveat.
- Worker maximum RSS was 99.445 GiB pp / 98.867 GiB tg. Every worker sample and every retained head resource snapshot had `VmSwap=0`; both cgroups had `memory.swap.max=0` and `memory.swap.current=0`. RPC reported `local cache    : n/a`; no worker file over 100 MB existed. Default mmap was retained: pp vmstat deltas were pgmajfault +22, pswpin +28, pswpout +0 pages; tg was +40/+4/+0. API `cache_n` was zero throughout, so no prompt-cache reuse occurred.
- The P100 stayed at 5 MiB/0% in all samples. Final in-session pp GPU usage was CUDA0/CUDA1 15,649/12,581 MiB; tg 15,497/12,459 MiB, within live budgets.

### Raw accepted rates, full-output stability, RTT, and return codes

| Group | Rep | Prompt/cache/predicted n | Authoritative rate (tok/s) |
|---|---:|---:|---:|
| pp512 | warmup, excluded | 512/0/1 | 10.2758667 pp |
| pp512 | 1 | 512/0/1 | 8.7467634 pp |
| pp512 | 2 | 512/0/1 | 10.3413803 pp |
| pp512 | 3 | 512/0/1 | 9.3903025 pp |
| pp512 | 4 | 512/0/1 | 9.8844376 pp |
| pp512 | 5 | 512/0/1 | 10.5685086 pp |
| tg32 | warmup, excluded | 1/0/32 | 3.2644577 tg |
| tg32 | 1 | 1/0/32 | 2.9804663 tg |
| tg32 | 2 | 1/0/32 | 3.0560733 tg |
| tg32 | 3 | 1/0/32 | 3.0653261 tg |
| tg32 | 4 | 1/0/32 | 3.2187612 tg |
| tg32 | 5 | 1/0/32 | 3.2206871 tg |

- **T5b-s pp512: `9.7862785 ± 0.7360444 tok/s`, n=5.** Every output was `[220]`.
- **T5b-s tg32: `3.1082628 ± 0.1069443 tok/s`, n=5.** The excluded warmup and all five repetitions produced this identical full token stream:

```text
846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614
```

- All HTTP/curl calls, finite-positive timing checks, exact prompt/cache/predicted counts, token-count checks, full-output stability checks, and fatal/error scans passed.
- pp RTT mean: `0.301 ms` pre-run / `0.311 ms` post-run; tg: `0.313 ms` / `0.316 ms`; all four used ten packets with 0% loss. RTT is informational/non-blocking under the campaign-owner ruling.
- Both head sessions terminated controller-first with `server_wait_rc=0`. The CPU RPC process has no graceful signal handler, so controlled TERM produced expected rc 143 after each head stopped.

### Comparisons, interpretation, limitations, and cleanup

- Versus Speedwagon T5-B (`18.1906603 pp / 4.7822283 tg`), descriptive stock whole-layer deltas are **−46.20% pp512** and **−35.00% tg32**.
- Versus accepted stock T5a-s (`10.9973205 pp / 2.8768436 tg`), T5b-s changed pp by **−11.01%** and tg by **+8.04%**.
- tg32 is the primary topology endpoint: stock’s remote whole layers execute every decoded token, while Speedwagon T5-B’s cold remote expert tier received 276 of 115,200 warmup-plus-measured tg assignments (`0.239583%`). pp512 remains independently strong evidence and is not substituted for decode.
- These are preliminary low-bound/topology observations, not a high-bound claim or categorical seam-versus-stock verdict. Stock RPC/full-GGUF arithmetic and protocol differ from REOP/expert shards; most importantly, whole-layer placement cannot reproduce expert-ID hotness within every layer.
- Final live cleanup passed: no llama/RPC process, ports 8097/50052 closed, both V100s and the P100 back at 5 MiB, RAM restored above 252 GB available on both hosts, worker disk retained about 2.46 GB free, and no transient T5b cgroup remained.
- One excluded pre-load attempt is retained at `/home/user/spillway397/evidence/T5b-s/pp-attempt1-rtt-shell/`: the initial RTT helper declaration failed before RPC discovery/model launch, then cleanly stopped the worker. It contributes no timing row. The corrected accepted sessions did not rerun another campaign cell.

### Evidence

- R720 authoritative cell root: `/home/user/spillway397/evidence/T5b-s/`.
- worker-box worker root: `/home/user/spillway397/evidence/T5b-s/`; accepted worker files are also copied under R720 `{pp,tg}/worker-copy/`.
- Final machine summary: `/home/user/spillway397/evidence/T5b-s/final-summary.json`, SHA-256 `c5fd6afd9ccff2ee0c0800c20e9487d2059127a4c89b9435f7e0774988a35915`.
- tg checkpoint: `/home/user/spillway397/evidence/T5b-s/tg/checkpoint.json`, SHA-256 `0944ee833ff3eed4d8da7584a27c7195f4d67b0e58df52a2ec3e6253dc0890b7`.
- Full artifact manifests: R720 `/home/user/spillway397/evidence/T5b-s/artifact-sha256.txt` (manifest SHA-256 `41861fb3227eaf3ce965739a7ddfcb8661c0bbbd8020964f7486b512bb8379bc`); worker-box same absolute path (manifest SHA-256 `0a2db2aac0c172acb32b25dcb2dc983e77c993c8768be64153188db32ba5bf82`).

**Acceptance verdict: PASS. Campaign gate: STOPPED.** T5b-s is the final requested topology cell; do not rerun T2–T5a, start another cell, or start another model/campaign.
