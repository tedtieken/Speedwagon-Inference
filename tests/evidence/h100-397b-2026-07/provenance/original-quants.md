# Qwen3.5-397B-A17B Q4_K_M — origin provenance (H100 campaign)

**Recorded:** 2026-07-25 · This closes the R720 "origin unavailable" gap: the authoritative HF origin repo is now stamped.

## Origin repo (IDENTIFIED — byte-for-byte match)
**`lmstudio-community/Qwen3.5-397B-A17B-GGUF`** (HuggingFace), files at repo root, `main` branch.

Identified by matching **every** part's size AND LFS oid (git-lfs sha256) against the frozen manifest
(`tests/evidence/profiling-qwen397b/split/manifest-header.yaml`). This was the ONLY repo of the 8+ Qwen3.5-397B
GGUF repos on HF whose 7-part Q4_K_M set matches our frozen bytes. Rejected candidates and why:
- `unsloth/Qwen3.5-397B-A17B-GGUF` — 6-part set, different sizes/shas (re-quantized).
- `bartowski/Qwen_Qwen3.5-397B-A17B-GGUF` — 7 parts but different sizes (part1 38,976,606,304) and shas.
- `DevQuasar/...` — 16-part set. `AesSedai/...` — different sizes. `ubergarm/...` — no Q4_K_M.

## Model identity
- Arch `qwen35moe`, 60 MoE layers, 512 routed experts/layer, top-10, hidden 4096, FFN 1024, 0 shared experts.
- Quant **Q4_K_M**, 7-part GGUF, union size **240,590,681,792 B** (~224.1 GiB).
- Union sha256 (concat parts 1..7 in order): **`579a61677f391168fd43726751d7fc59018219351ac61a31b4adc3eee45c5852`**

## Part inventory (expected = frozen manifest; VERIFIED = full re-hash on box)
| Part | size_bytes | sha256 | re-hash |
|---|---|---|---|
| 00001-of-00007 | 38,737,563,232 | `4ae82c0459d8ca039a738f922222a27211b5daaafcf17a9524875ea281aaa168` | OK |
| 00002-of-00007 | 39,320,725,216 | `09f77641e454535bf77bfe68c3b9e4c542e511d56155994c241da05f508fb708` | OK |
| 00003-of-00007 | 39,950,899,456 | `a931b33c0a4ca8b203833cdf382ad6f389f1a104f46cf5f6c388ab6376e28eaa` | OK |
| 00004-of-00007 | 39,319,643,872 | `a1b677f45ab2aa5e3b0e962a32b6861a6a2ef585c4df51285884e357e128c712` | OK |
| 00005-of-00007 | 39,958,223,232 | `6c5eabcce9efd6cd5796fbba5f7984f4fc1cb2973b2877d90caff9da4a0adea1` | OK |
| 00006-of-00007 | 39,109,518,656 | `9f13bb2364e31763bd40689780a59057db661612535d3e86a0d0e5aa358f9fc0` | OK |
| 00007-of-00007 | 4,194,108,128 | `bdaeeb2f4e40ef7c1eea0e93e8ef38a3b8af8905c38fe992bb46d0bd5e43baea` | OK |

**Full re-hash gate: PASS — all 7 parts byte-exact against the frozen manifest** (7/7 sha256 + exact total 240,590,681,792 B).
The download is provably byte-identical to the frozen source. The mandatory pre-cell provenance gate (spec §4 step 2) is satisfied
at the per-part level (the meaningful gate).

**Union-sha caveat (see `part-sha-verification.md`):** the frozen manifest's labeled union sha `579a6167…` is NOT reproduced by a
raw `cat parts | sha256sum` (which deterministically yields `54c78e77…`) nor by common aggregate methods; the fresh cut's v3 manifest
computes yet a third aggregate (`2f398f36…`) over the same byte-identical parts. The "union sha" is thus a tooling-defined aggregate
whose algorithm changed across manifest schema versions — a legacy provenance-record ambiguity, flagged for the doc-owner. It does not
weaken the per-part byte-identity proof.

## Download
- Tool: `hf download lmstudio-community/Qwen3.5-397B-A17B-GGUF --include "Qwen3.5-397B-A17B-Q4_K_M-*.gguf"` (Xet backend).
- Aggregate rate **~1.15 GB/s**, wall ~4 min, `DOWNLOAD_EXIT=0`. No HF throttle (2-46's ~4 MB/s risk did not materialize).
- Landed at `/workspace/model/` on the box (overlay `/`; not a persistent volume — receipts pulled off-box, weights re-downloadable).

## Storage discipline note
The box overlay is ephemeral (`workspace_is_volume=false`). Per cross-release discipline the *durable* copies remain the
R720-era USB/NAS replicas of the identical byte set (same union sha `579a6167…`); this campaign's contribution is the
**origin-repo stamp** above, to be folded back into the frozen manifest's provenance. No new durable replica is created on the box.
