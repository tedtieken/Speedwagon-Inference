# K3-pipeline dry run — datacenter calibration (H100 box, 2026-07-25)

**Standing human conditional (2026-07-23):** "if we have time with budget when the h100 is done with the tests, let's do a dry run of the k3 pipeline with k2.6." Greenlit by the orchestrator after the core matrix completed with the box idle. Calibrates the K3 day-0 runbook (`_sahltt/todos/todo-2-47/k3-weight-pipeline.md` §5–§7).

## Model choice (disk-ceiling finding — stated explicitly per the brief)
**K2.6 (Kimi-K2-Instruct) does NOT fit the 576 GiB overlay** — even under rolling-delete:
- Kimi-K2-Instruct source = **1,029 GB fp8** safetensors (61 files). `convert_hf_to_gguf` (b9867) has no general fp8→low-bit output, so the bf16 intermediate ≈ **~2 TB**; the convert working-set (safetensors + bf16 GGUF, and there is **no native during-convert rolling-delete** in the converter — it holds the shard set open via the safetensors index) ≈ **~3 TB ≫ 576 GB**.
- DeepSeek-V2 / V2.5 (471.5 GB bf16) → convert working-set ≈ **~942 GB > 576 GB** — also does NOT fit without the during-convert rolling-delete port.
- **Chosen: `moonshotai/Moonlight-16B-A3B-Instruct`** — Moonshot's own model (genuine Kimi-lineage), **arch `deepseek_v3`** (the exact K2/K3 MLA + fine-grained-MoE family; cut manifest records the llama.cpp arch name `deepseek2`, 2 shared experts). 31.9 GB source, working-set ~64 GB — fits with room to exercise the full pipeline shape + per-part quantize mechanism + genuine rolling-delete.

## Measured pipeline (all phases RC=0; end-to-end SOURCE-COMPLETE OK)
| Phase | tool | wall | throughput | peak disk | peak RAM | in→out |
|---|---|---|---|---|---|---|
| **download** | `hf download` (Xet) | 48 s | **665 MB/s** (Moonlight) | — | — | 31.9 GB, 27 shards |
| download probe | `hf download` (DeepSeek-V2, non-Xet) | — | **307 MB/s** | — | — | 8.6 GB shard |
| **convert** | `convert_hf_to_gguf.py --outtype bf16 --split-max-size 8G` | **122 s** | **261 MB/s (~940 GB/h)** | working-set **2× model** (safetensors 31.9 + bf16 31.9 = 63.8 GB; no during-convert rolling-delete) | ~2 GB (lazy stream) | 31.9 GB → 31.9 GB bf16, **5 parts** |
| **rolling-delete** (safetensors, post-convert) | `rm` consumed shards | — | freed **31,920,879,456 B** | — | — | exercised at phase boundary |
| **quantize** | `llama-quantize --keep-split … Q2_K 26` | **51 s** | **625 MB/s read (~2,250 GB/h)** | **44.5 GB** | **15.1 GB** | 31.9 GB bf16 → **6.58 GB Q2_K** (3.3 BPW), 5 parts |
| **rolling-delete** (bf16 parts, post-quantize) | `rm` each bf16 part | — | freed **31,934,229,376 B** | — | — | genuine rolling-delete exercised |
| **cut** | `ff model split --checksum-manifest` | **49 s** | 134 MB/s / **34 files/s** | ~16 GB | — | 6.58 GB → **1,665 files** (head + 1,664 shards) |
| **verify-split** | `ff model verify-split --source --json` | **41 s** | — | — | — | **CANONICAL/SOURCE-COMPLETE OK**, 0 missing, 0 mismatch |

Core chain (convert+quant+cut+verify) = **263 s (4m23s)** — comparable to the dev-box DeepSeek-V2-Lite rehearsal (3m52s), confirming these small-model phases are CPU/IO-bound (the datacenter box does not speed them materially); the datacenter win is entirely in the **download** term.

## Findings for the runbook (calibration deltas vs the planning floor)
1. **Download is where the datacenter wins, decisively.** 665 MB/s (Xet) / 307 MB/s (non-Xet) vs the home ~4 MB/s throttle (2-46). K2.6's 1,029 GB → **~26–56 min** here vs **~3 days** at home. The runbook §6 cloud-cut premise is confirmed with hard numbers; **use Xet-backed repos where possible (2× the non-Xet rate)**.
2. **Disk ceiling is REAL and binds K2.6/DeepSeek-V2 on a 576 GB box.** `convert_hf_to_gguf` keeps a **2× working-set** (no during-convert rolling-delete); to cut K2.6 on a box this size the runbook MUST land one of: (a) the during-convert rolling-delete port (delete each safetensors shard as consumed), (b) the MXFP4/fp8-preserve convert branch (§4 item 1 — keep experts ~1 TB, requant to Q2 directly, skipping the 2 TB bf16), or (c) a ≥3 TB scratch (NAS mount / bigger vast box). **Rolling-delete at the phase boundaries (safetensors after convert, bf16 after quantize) works and was exercised; the missing piece is rolling-delete WITHIN convert.**
3. **`llama-quantize --keep-split` did NOT resident the whole model** — RAM peak **15.1 GB for a 31.9 GB model** (< model size). This tentatively contradicts the runbook's "quantize is RAM-bound = whole model" assumption for the SPLIT path, and suggests per-part-split quantize may be RAM-bounded per-part (not whole-model) — **must be re-confirmed at K3 scale before relying on it**, but if it holds, per-part quantize on one box becomes viable and the fan-out is a speed optimization, not a RAM necessity.
4. **Rates to seed the runbook:** download 300–665 MB/s, convert **~940 GB/h** (RAM-cheap, IO-bound), quantize **~2,250 GB/h read** (RAM per-part ~½ model observed), cut **~34 files/s / 134 MB/s** (checksum-manifest included), verify source-complete ~160 MB/s. For K2.6 (1,029 GB fp8): download ~30–55 min, and IF the fp8-preserve branch lands, quantize+cut are ~1–2 h — **the whole K2.6 cut is a half-day on one datacenter box, download-dominated, not days.**

## Provenance / honesty
Moonlight source `moonshotai/Moonlight-16B-A3B-Instruct` (record download shas in `receipts/dl.log`). Cut manifest `moonlight-cut-manifest.yaml` (dense_head_id `4771fb5c…`, expert_bank_id `b2733a13…`, arch deepseek2, 2 shared experts, 1,664 expert shards). Raw phase logs + disk/RAM high-water samples in `receipts/`. All phases RC=0; verify SOURCE-COMPLETE OK recorded verbatim (`receipts/verify.json`). The 397B campaign source+cut were deleted from the box (matrix committed + evidence pulled; H6 skipped) to give the rehearsal a clean overlay — the convert peak-disk of 541.7 GB logged in `receipts/convert.hw_kb` was inflated by the still-resident 397B and is superseded by the clean per-phase working-set figures above (quantize/cut ran post-free).
