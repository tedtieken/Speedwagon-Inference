# H100 397B campaign — execution STATUS / handoff

**As of:** 2026-07-25 ~19:01 UTC · **Executor turn 1** · Spec: `_sahltt/todos/todo-2-47/h100-397b-campaign-spec.md`

## ✅ CORE MATRIX COMPLETE (H2 + H2c+ + H3) — committed. Box still UP (~5.5 GPU-h). DECISION NEEDED: fund H6/K3 or TEAR DOWN.

**Matrix done (see `CAMPAIGN_SYNTHESIS.md`, `results.tsv`):**
- H2 (a seam all-RAM / c stock no-tier / b topology-not-possible), H2(c+) stock free-peak sweep, H3 (a expert-ID / b whole-layer / c no-tier). All n=5, drops=0, cross-impl token equality, per-cell receipts + RESULTS.md committed.
- **Headline:** Speedwagon wins PREFILL everywhere (H3a 61.29 vs stock-freepeak 44.14, +38.9%); stock wins DECODE everywhere (best seam decode 10.49 vs stock 25.57) — decode is **toll-bound**, so the granularity dividend survives prefill but is erased on decode. Scorecard: #1 SPLIT, #2 direction-correct (stock +121% H2 decode), #3 (H6) pending.

**Remaining work — ALL CLOSED:**
- **H6** (NVMe-spill capacity cell): **SKIPPED (human ruling 2026-07-25; spec-optional, decode already localized as toll-bound — marginal value judged not worth GPU-hours).** Closed decision, not an open item.
- **K3-pipeline dry run** (standing conditional): **DONE** — greenlit + executed. Full pipeline (download→convert→quantize→cut→verify) rehearsed on Moonlight-16B (deepseek_v3, genuine Kimi-lineage); K2.6 confirmed not to fit the 576 GiB overlay. Calibration + ceiling analysis in `k3-dryrun/RESULTS.md`; runbook updated (`k3-weight-pipeline.md` §7). Committed.

**NOTHING PENDING ON THE BOX — READY FOR TEARDOWN.** The 397B campaign source+cut were deleted during the K3 dry-run (matrix committed + evidence pulled + H6 skipped). All receipts committed on sahltt-dev (not pushed). The human may tear down the box immediately.

---

## (historical) BOX PROVISIONING NOTE
The rented H100 (`ssh -i /path/to/.ssh/id_key -p 3102 root@the-h100-box.example`) is **still running** and the **GPU is idle (0%)** — the
foundation pipeline (download/build/cut) is CPU work. Every idle hour costs money. **Two choices:**
1. **Continue the cell matrix** — resume an executor; all inputs are staged (see "Ready to run" below). ~6–10 more GPU-h.
2. **Tear down now** — the campaign stops at a fully-committed foundation. NOTE: `/workspace` is **ephemeral** (`workspace_is_volume=false`),
   so teardown destroys the 224 GiB source + 218 GiB cut + both builds (re-creatable: ~4 min download + ~1 GPU-h builds + ~38 min cut).

**Elapsed metered GPU-time this turn: ~1.05 GPU-h** (first access 17:57 → 19:01 UTC). At $2–12/hr → ~$2–13 so far. $/hr still unconfirmed (open item #4).

## DONE (committed)
| Step | Result |
|---|---|
| Preflight (§1.2) | `preflight/receipt.md`. Box: H100 80GB, Xeon 8480+ (26c/52t, AVX-512, no AMX), **442 GiB RAM (≥256 branch: all columns exist)**, 576 GiB single overlay, **swap=0**, CUDA 13.0/sm_90. |
| Matrix scope | H2 + H3 EXIST (full-resident). H6 OPTIONAL. **H4 = topology not possible (single box)**. |
| Provenance / origin | **Origin repo IDENTIFIED: `lmstudio-community/Qwen3.5-397B-A17B-GGUF`** (only repo matching all 7 frozen part shas) — closes the R720 "origin unavailable" gap. `provenance/original-quants.md`. |
| Download | Xet ~1.15 GB/s, ~4 min, exit 0. |
| **Full re-hash gate** | **PASS 7/7 parts byte-exact + exact total 240,590,681,792 B.** `provenance/part-sha-verification.md`. (Union-sha `579a6167` is a legacy tooling-aggregate not reproducible by raw concat — flagged, not a defect.) |
| Builds | Stock b9867 native-CUDA + fork (LLAMA_FRANKENFENCE) native-CUDA. Hashes in `provenance/builds.md`. Both AVX-512, sm_90 — **CPU ISA matched** (no R720 asymmetry). |
| Predictions | Pre-registered, timestamped before cell 1: `predictions/PREDICTIONS.md`. |
| Canonical cut | `SPLIT_EXIT=0`, 2255 s. 30,720 shards + head + manifest v3. `provenance/cut.md`. |

## FINDINGS (must inform the claim pass)
1. **Cut is NOT byte-identical to the R720 frozen cut.** Splitter/manifest evolved **v2 → v3** since 2026-07-18: head sha `a272d179…` ≠ frozen
   `cdf848d0…` (128-B size delta); v3 has no `content_id` (→ `dense_head_id`+`expert_bank_id`). **Source weights are byte-identical** (part shas match);
   only the cut container/metadata differs. `--assert content_id=b1f960cb` (spec §4) is **not achievable with current code** — superseded by the
   per-part source proof. Cross-R720 comparison must be at the weight level, not cut-artifact bytes. **Candidate SPEC_ISSUE.**
2. **Union-sha definition ambiguity** — the frozen "union sha" cannot be reproduced from the byte-identical parts; define/re-freeze it. `part-sha-verification.md`.
3. **~~Ragged-prefill constraint~~ — STALE / CORRECTED (2026-07-25, orchestrator).** SI-055 is **FIXED** in SPEC_ISSUES: partial-kcache ragged
   bucketing landed at commits `41872d06+`, BEFORE the build anchor `bfb53b07` — **the fork binaries built here CONTAIN the fix.** Witnessed by the T6
   pp512 protocol run (0.4189 tok/s at ub=512 through a partial-kcache lane, `tests/evidence/topology-campaign-2026-07/T6/pp512-campaign/`) and the T6b
   sweep. Therefore: **H3 kcache-mode pp512 at ub=512 is VALID; H6 does NOT need `--n-ubatch 1`** — use the T6b-informed ubatch point for budget-capped
   cells and ub=512 for resident cells (T5B-b monotonic). Optional belt-and-suspenders: one smoke pp cell before the full group.

## READY TO RUN — inputs staged on the box
- **Stock cells** (H2c / H3b / H3c): open the 7-part GGUF at `/workspace/model/`. Binaries `/workspace/build/stock-llama/build/bin/{llama-server,llama-bench,ggml-rpc-server}`.
- **Our cells** (H2a / H3a): cut at `/workspace/cut/` (head + 30,720 shards + manifest). Binaries `/workspace/repo/cpp/ff_llama.cpp/build-cuda/bin/{ff-head,libffkggml.so}`. Driver: `uv run --project /workspace/repo/python ff run …` (env `CUDA_VISIBLE_DEVICES=0 OMP_WAIT_POLICY=passive`).
- **`ff run` harness** emits per-rep witnesses automatically (events.jsonl, tokens.txt, rc.txt, gpu.csv) — see the proven template `tests/evidence/todo-2-39/real/final-production/{pp512-native-r1,tg32-r1}/command.txt`.

## BLOCKERS / TODO before cells
1. **Frozen prompt not on box/repo.** `pp512.txt` (sha `d601ce0d`) + tg `[27]` (`670671cd`) were reconstructed on the R720 from
   `corpus-ids.txt` (first 512 token-ids of **wikitext-2-raw**, tokenized by the model). `corpus-ids.txt` is NOT committed. **Reproduce byte-exactly**:
   stage wikitext-2 (`scripts/stage_wikitext2.sh`), tokenize with the model's tokenizer (`llama-tokenize`), take the first 512 ids in the runner's
   format (`tests/evidence/profiling-qwen397b/runner/campaign.py::corpus_ids`), assert sha `d601ce0d`. tg prompt = single token `27`.
2. **H3(a) hot roster.** Build hottest-~160/512-per-layer static placement (expert_range→lane-gpu, rest→lane-cpu) from the retained routing trace
   `tests/evidence/profiling-qwen397b/campaign/c2-heatmap.json`; VRAM budget ~70 GB ⇒ ~160/512 experts/layer resident. Same calibration + expert-ID
   ascending tie-break as R720; out-of-sample caveat per spec §5.
3. **Per-cell swarm.yaml** (adapt `tests/evidence/topology-campaign-2026-07-20/T3/swarm-a-second-box-t3.yaml`): same-box **IPC** transport (`ipc://` — v0 forbids tcp),
   lanes `ggml_cpu` (RAM tail) + `ggml_cuda device_id 0` (VRAM tier), placement rules. head_path=`/workspace/cut/head.gguf_ff`, shard_root=`/workspace/cut`.
4. **verify-split --source** running in background (`/workspace/logs/verifysplit.json`) — read result before citing cells.

## Cell order (spec §4 step 7)
H2 (c stock `--n-cpu-moe 60`, a seam all-RAM IPC, optional b same-box localhost RPC) → H3 (c, b `-ot` whole-layer, a expert-ID static) →
H6 (a + T6b ubatch sweep, optional) → H4 N/A. Each: clean-swap gate (swap=0 here), warmup (excluded), n=5 pp + n=5 tg, full witnesses, teardown proof.
Receipts land under this dir per spec §5 layout; commit per cell-group with prefix `h100-397b:`; do not push.
