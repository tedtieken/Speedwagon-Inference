# Combined Qwen3.5-397B results packet: R720 topology + Strix local NVMe

**Assembled:** 2026-07-21  
**Posture:** PRELIMINARY/WIP. This is a capacity/topology evidence packet, not a leaderboard, high-bound claim, or blanket seam-vs-stock claim.

> **Note on quoted hashes.** SHA-256 digests quoted inside this packet's captured receipts (`recomputation-receipt.json`, the `MANIFEST.txt`, and any inline receipt lines) are pre-transform private-repo originals and are non-normative; see the release-root `REDACTION-NOTE.md`, and treat `SHIPPED-HASHES.sha256` as the sole normative hash source for the shipped bytes.

## 1. What is included

### R720 topology series

- **T1 GREEN/RED:** single R720, head GPU0 and ggml_cuda worker GPU1; full expert set in host RAM, selected weights promoted into a 64 MiB/layer GPU cache. GREEN has a full host-RAM tier; RED limits it to 180 GiB and thrashes.
- **T2:** R720 GPU0 head plus all routed-expert FFNs static in local R720 RAM and computed by ggml_cpu. Includes the stock `n_cpu_moe=60` aggregate.
- **T3:** R720 GPU0 head, static fitted top-28 experts/layer on GPU1, static complement in local RAM. Both the initial SI-048-constrained evidence and the later current-code native-batch rerun are retained; the latter is the current comparator.
- **T4:** R720 GPU0 head, all experts static/prefaulted and computed on the worker-box CPU over direct 1 GbE.
- **T5-A striped:** 16 experts/layer on R720 GPU0, next 28 on GPU1, alternating post-GPU ranks split 234 local RAM / 234 worker-box RAM.
- **T5-B contiguous:** identical capacities, but exact contiguous ranks 0-15 GPU0, 16-43 GPU1, 44-277 local RAM, 278-511 remote RAM.

The campaign-wide source inventory is `tests/evidence/topology-campaign-2026-07-20/MANIFEST.txt`; its R720-only interpretation is `tests/evidence/topology-campaign-2026-07-20/CAMPAIGN_SYNTHESIS.txt`.

### Strix SSD/NVMe campaign

“Strix SSD campaigns” resolves to the tracked `profiling-qwen397b` campaign, not the unrelated 35B Strix profiling directories. The host is `the-reference-workstation`: AMD Ryzen AI MAX+ 395, 61 GB RAM, and an RTX 3090 eGPU on PCIe 4.0 x4. After human repartitioning, the local ext4 root grew to roughly 562 GB with 426 GB initially free. The 240.59 GB seven-part Q4_K_M source was copied from NAS to that local NVMe, verified byte-for-byte, split locally, and output-verified as 30,720 expert shards plus one head.

Its measured arms are:

- **c1:** CPU head + CPU worker, local NVMe/RAM capacity tiers.
- **c2:** CUDA dense head (`ngl=40`) + RTX 3090 hot-expert kcache, local NVMe/RAM tail.
- **c3:** CUDA dense head (`ngl=45`) + CPU worker with no VRAM expert cache, local NVMe/RAM tiers.

Citations: `tests/evidence/profiling-qwen397b/00-recon.md`; `tests/evidence/profiling-qwen397b/01-stage-log.md`; `tests/evidence/profiling-qwen397b/runner/campaign.py`; `tests/evidence/profiling-qwen397b/swarm-campaign.yaml`.

## 2. Model, quant, and code provenance

Both campaigns identify Qwen3.5-397B-A17B Q4_K_M (`qwen35moe`), 60 MoE layers, 512 routed experts/layer, top-10, hidden 4096, FFN 1024. Strix and T4 stamp the same split content ID, `sha256:b1f960cb78555b5d511a168f18c8774315c45d7e70eea2686bf9da9dd2a8dc88`, strongly binding the source content across rigs. R720 T4/T5 use shard-manifest SHA-256 `36137dc050f363d9f00be925df616ba3c7317f5948b8f3c7fa0d9df60dd496d7`.

Code is **not constant across the packet**:

- T1 exact source revision and binary hashes were not captured in the compact in-tree receipt.
- T2/T3 initial identify fork `fc0f0e3f...`; T2 local branch was `7aee8246...` before evidence commit.
- T3 current includes exact binary hashes but its compact final receipt does not stamp a source revision.
- T4 stamps ffseam `d710458f...` and the b9867 upstream pin.
- T5-A/B stamp ffseam `b438b4fc...` and the b9867 upstream pin.
- Strix smoke binds the clean stock oracle to b9867 `152d337f...`; the stage log records the repo at `afd4530` immediately before fixed split verification, but no compact receipt binds an exact final ffseam commit to every campaign timing row. Treat that as an unresolved provenance gap, not an inferred hash.

Citations: `tests/evidence/profiling-qwen397b/ff-inspect.json`; `tests/evidence/profiling-qwen397b/split/manifest-header.yaml`; `tests/evidence/profiling-qwen397b/smoke/VERDICT.md`; `tests/evidence/topology-campaign-2026-07-20/T2/MANIFEST.txt`; `tests/evidence/todo-2-39/real/final-production/source-binary-sha256.txt`; `tests/evidence/topology-campaign-2026-07-20/T4/MANIFEST.txt`; `tests/evidence/topology-campaign-2026-07-20/T5/MANIFEST.txt`; `tests/evidence/topology-campaign-2026-07-20/T5B/MANIFEST.txt`.

## 3. Performance results

All means and sample SDs below are independently recomputed by `tests/evidence/397b-combined-results-2026-07-21/verify_packet.py` (a **private-repo** recomputation harness — several inputs live only in the private development repository, so it is EXCLUDED from this public tree and cannot run here; verify the shipped hashes with `sha256sum -c SHIPPED-HASHES.sha256` from the tree root, and see `REDACTION-NOTE.md`). Exact repetitions and evidence posture are in `tests/evidence/397b-combined-results-2026-07-21/results.tsv`.

### R720 topology campaign, tok/s

| Cell | pp512 | tg32 | Repetitions/posture |
|---|---:|---:|---|
| T1 GREEN | 2.654, n=1 | 0.4459 ± 0.0262 | pp is closeout transcription; tg raw compact n=3 |
| T1 RED | not retained | 0.2002 ± 0.0187 | raw compact n=3; capacity-limited thrash |
| T2 stock | 10.41 ± 0.80 | 4.96 ± 0.12 | llama-bench aggregate; per-rep rows absent |
| T2 seam local CPU | 13.7891 ± 1.9515 | 3.0070 ± 0.2282 | n=3 each; tg is post-pp group |
| T3 initial | 3.1897 ± 0.0536 | 4.9530 ± 0.0560 | n=3; pp forced `n_ubatch=1` and is not native-pp comparable |
| T3 current native | 15.5340 ± 1.7384 | 4.9098 ± 0.0750 | n=5 each |
| T4 remote all-RAM | 10.9571 ± 0.5183 | 2.1311 ± 0.0537 | n=3 each |
| T5-A striped | 17.1588 ± 1.3994 | 3.1753 ± 0.0579 | n=5 each, warmup excluded |
| T5-B contiguous | 18.1907 ± 1.1811 | 4.7822 ± 0.0740 | n=5 each, warmup excluded |

T5-B versus T5-A is +6.014% pp and +50.607% tg by the recomputed means. This is not a pure network delta: T5-B sends only 0.24% of its six-cell tg assignment set remote, whereas T5-A stripes the tail specifically to exercise both CPU hosts.

Raw citations: `tests/evidence/todo-2-31/a-second-box-397b/green.results.txt`; `tests/evidence/todo-2-31/a-second-box-397b/red.results.txt`; `tests/evidence/topology-campaign-2026-07-20/T2/results.tsv`; `tests/evidence/topology-campaign-2026-07-20/T2/stock/bench-60.md.txt`; `tests/evidence/topology-campaign-2026-07-20/T3/results.tsv`; `tests/evidence/todo-2-39/real/final-production/final-summary.json`; `tests/evidence/topology-campaign-2026-07-20/T4/results.tsv`; `tests/evidence/topology-campaign-2026-07-20/T5/summary.json`; `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json`.

### Strix local-NVMe capacity campaign, tok/s

| Arm/cell | Repetitions | Mean ± sample SD | Posture |
|---|---:|---:|---|
| c1 tg32 depth0 warm | 0.2394, 0.2486, 0.2447 | 0.2442 ± 0.0047 | CPU head/worker; persistent warm tiers |
| c2 tg32 depth0 warm | 0.3433, 0.3097, 0.3234 | 0.3255 ± 0.0169 | GPU dense + VRAM hot-expert cache |
| c3 tg32 cold→warm | 0.0275, 0.0735, 0.2226 | nonstationary; do not use mean as steady state | fresh-worker tier warming |
| c2 pp512 | 0.5205, 0.5187 | 0.5196 ± 0.0013 | cold/warm nearly invariant, n=2 |
| c1 512-token prefill before tg32 | 0.5146 | n=1 | followed by 0.1575 tok/s decode at depth 512 |
| c1 2048-token prefill before tg32 | 0.4059 | n=1 | followed by 0.0582 tok/s decode at depth 2048 |

The c3 three-point sequence is the capacity-tier witness: as local NVMe-sourced weights warm into constrained higher tiers, decode rises about 8.1× from first to third repetition. It is deliberately not summarized as a stationary n=3 performance estimate. c2 prefill remains around 0.52 tok/s because a 512-token batch activates nearly the full expert set, defeating hot-cache selectivity.

Raw citation: `tests/evidence/profiling-qwen397b/campaign/prefill-decode-ground-truth.txt`. Matching rc/status rows for every listed headline timing except the c1 depth-2048 cell are in `tests/evidence/profiling-qwen397b/campaign/results-c1.jsonl`, `tests/evidence/profiling-qwen397b/campaign/results-c2.jsonl`, and `tests/evidence/profiling-qwen397b/campaign/results-c3.jsonl`. The depth-2048 line has no matching compact JSONL row and is timing-receipt-only. The runner parser missed prefill fields in JSONL; the tracked ground-truth timing receipt is authoritative for prefill.

## 4. Correctness and execution witnesses

### R720

- **T1:** compact decode receipts show rc=0, 1,920 events per repetition, and identical GREEN/RED token hashes. The closeout records wire mode and zero drops. Raw event JSONL is external-only and therefore is not independently revalidated by this packet.
- **T2:** exact successful event counts, stable coherent token prefixes, CPU compute mirror, wire mode, and zero drops are retained.
- **T3 current:** pp512 has 60 events and 307,200 assignments per run, split 268,740 CPU / 38,460 CUDA; tg32 has 1,920 events and 19,200 assignments, split 7,809 CPU / 11,391 CUDA. Wire mode and drops=0.
- **T4:** 6,180 exact events and 981,600 remote assignments across smoke plus measured cells; stable tokens, no backend failures, wire mode, drops=0.
- **T5-A/B:** each accepts smoke, two warmups, and ten measured repetitions: 1,960,800/1,960,800 assignments, all events successful, retry count zero, stable per-group tokens, wire mode, drops=0, four worker failure counters zero.

Citations: `tests/evidence/todo-2-31/a-second-box-397b/CLOSEOUT.md`; `tests/evidence/topology-campaign-2026-07-20/T2/MANIFEST.txt`; `tests/evidence/todo-2-39/closeout.json`; `tests/evidence/topology-campaign-2026-07-20/T4/summary.json`; `tests/evidence/topology-campaign-2026-07-20/T5/summary.json`; `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json`.

### Strix

The tracked smoke compares stock and decline-all ff-head distributions. True greedy stock is stable across tested batch geometries. Before the first context fork, stock and ff-head share top-2 candidate sets; at position 3 the same pair swaps at a 0.029-logit near-tie. Distribution-level seam invisibility passes, while byte-exact greedy token identity fails at that near-tie. This is the honest correctness posture.

The timed c1/c2/c3 timing receipt is inspectable, and all listed headline cells except c1 depth-2048 have a matching rc=0/status JSONL row. The depth-2048 line is timing-receipt-only. The tracked compact campaign packet does **not** include per-cell tokens, event JSONL, assignment totals, worker stats, or network counters. Therefore this combined packet does not independently certify timed-cell token identity, assignment counts, or dispatch/network totals for Strix; those cells are admitted as inspectable timing receipts with explicit witness gaps.

Citations: `tests/evidence/profiling-qwen397b/smoke/VERDICT.md`; `tests/evidence/profiling-qwen397b/smoke/top5-comparison.txt`; `tests/evidence/profiling-qwen397b/campaign/results-c1.jsonl`; `tests/evidence/profiling-qwen397b/campaign/results-c2.jsonl`; `tests/evidence/profiling-qwen397b/campaign/results-c3.jsonl`.

## 5. Capacity stored versus assignments exercised

These are different claims:

- **T4:** 234,042,163,200 remote tensor bytes are prefaulted; all 981,600 campaign assignments execute remotely.
- **T5-A:** 106,964,582,400 bytes are stored remotely; 734,805 campaign-total assignments execute remotely, so the remote tier is materially exercised.
- **T5-B:** the same 106,964,582,400 remote bytes are stored; 608,757 campaign-total assignments execute remotely, but 608,478 belong to the six pp512 cells, only 276 to the six tg32 cells, and 3 to smoke. Its strong decode is therefore not a strong-remote-exercise result.
- **Strix:** the 240.59 GB source and roughly 223 GiB expert fan-out are on the **local** ext4 NVMe. There is no remote box or remote assignment. Do not call NVMe capacity “remote capacity.” The tracked timing packet also lacks assignment totals.

Citations: `tests/evidence/topology-campaign-2026-07-20/T4/MANIFEST.txt`; `tests/evidence/topology-campaign-2026-07-20/T5/CAMPAIGN_SUMMARY.txt`; `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json`; `tests/evidence/profiling-qwen397b/01-stage-log.md`.

## 6. Shard and network witnesses

- **T4:** 30,720/30,720 remote shards verify before and after, zero mismatches. Direct eno1 is 1 Gb/s full duplex; pp moves about 533 MB each direction and tg about 34 MB. rx/tx errors stay zero, while `rx_dropped` rises slightly; the caveat is preserved.
- **T5-A:** both hosts verify 30,720 shards, zero mismatches. Final receipts prove the direct route and zero interface errors, but there is no compact pre-matrix baseline, so no network delta is claimed.
- **T5-B:** both hosts verify 30,720 shards, zero mismatches. Pre/post counters record roughly 3.19 GB each direction and `rx_dropped +348` on each host, with rx/tx errors zero.
- **Strix:** fixed `ff split-verify` reports 30,721 files match: 30,720 shards plus one head, zero missing/mismatch. Source-part hashes and content ID are retained in the manifest header. No timed-cell network witness is applicable because this is same-box IPC/local NVMe; no packet asserts zero local IPC traffic.

Citations: `tests/evidence/topology-campaign-2026-07-20/T4/worker/shard-hash-verification.txt`; `tests/evidence/topology-campaign-2026-07-20/T4/results.tsv`; `tests/evidence/topology-campaign-2026-07-20/T5/run/shard-verification-a-second-box.json`; `tests/evidence/topology-campaign-2026-07-20/T5/worker/shard-verification-worker-box.json`; `tests/evidence/topology-campaign-2026-07-20/T5/run/final-a-second-box.txt`; `tests/evidence/topology-campaign-2026-07-20/T5/worker/final-worker-box.txt`; `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json`; `tests/evidence/profiling-qwen397b/stage4-split-verify-fixed.md`; `tests/evidence/profiling-qwen397b/split/manifest-header.yaml`.

## 7. Reload/thrash versus head-boundary cost

Do not collapse the two terms:

1. **RAM/NVMe tier reload or thrash.** T1 RED records 1,348 reloads and is about 55.1% lower throughput than GREEN by recomputed mean rates. Strix c3 exposes local-NVMe tier warming directly. These are storage/residency effects.
2. **Head seam boundary/dispatch cost.** T1 GREEN has `reload_loads=0` yet remains slow because its topology still promotes expert weights RAM→VRAM. T2 static whole-set CPU has no cache/reload but retains roughly 1.9 ms/intercept excess consistent with framing/dispatch plus head GPU/CPU boundary cost. T4/T5 static whole-set lanes likewise do not reload weights; their latency adds remote CPU/network/load-balance effects. The campaigns do not isolate a universal boundary constant.

Citations: `tests/evidence/todo-2-31/a-second-box-397b/stats/green.stats.json`; `tests/evidence/todo-2-31/a-second-box-397b/stats/red.stats.json`; `tests/evidence/topology-campaign-2026-07-20/T2/MANIFEST.txt`; `tests/evidence/profiling-qwen397b/campaign/prefill-decode-ground-truth.txt`.

## 8. Fitted versus out-of-sample

T3 and both T5 variants use expert ranks fitted from retained T2 routing. They are in-sample static-placement demonstrations. T5-B's remote cold tail is nearly absent during tg32, so its decode cannot establish remote-tail generalization. Strix c2 uses a dynamic cache rather than a fitted static roster, but it is still one corpus and a persistent warm session, not an out-of-sample policy study. No cell in this packet establishes out-of-sample placement quality.

## 9. Comparability and unresolved gaps

- R720 and Strix use different CPUs, RAM capacities, GPUs, PCIe topology, storage tiers, code revisions, harnesses, and warm-state protocols. **No cross-rig speed delta is apples-to-apples.** Strix is a local-NVMe capacity record; R720 T4/T5 are remote-resident topology records.
- Even R720 cells change more than one variable. T5-A→T5-B changes load balance and remote exercise, not only “striped versus contiguous.” T4 uses a different CPU/RAM subsystem from T2.
- T4's historical native `summarize.py` selects its monitor window from filesystem mtimes of zero-byte marker files. A fresh checkout does not preserve those mtimes, so that one native replay assertion cannot run directly after materialization. This packet's independent verifier instead uses the versioned start/end timestamps in `summary.json` to select retained GPU/network rows, then checks their peaks, the exact event/assignment table, and the shard-verification receipt.
- T1 pp raw stderr and event JSONL remain external-only; only the compact closeout/transcription is included.
- T2 stock individual repetitions are absent; only llama-bench aggregate mean/SD is retained.
- T3 current compact evidence lacks an exact source revision, though binary hashes are present.
- Strix timed cells lack tracked token/event/assignment/worker/network receipts, its c1 depth-2048 timing lacks a matching compact rc/status JSONL row, and its exact final source revision is not stamped. The timings remain inspectable; stronger execution claims are labeled unverified.
- Strix c3 is a cold→warm trajectory, not three stationary repetitions.
- All conclusions remain preliminary and low-bound. Faster fabric, controlled expert fanout, fused kernels, concurrency, and genuinely out-of-sample routes remain unmeasured here.
