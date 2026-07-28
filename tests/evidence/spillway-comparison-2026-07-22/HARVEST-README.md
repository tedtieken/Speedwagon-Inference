# Spillway stock `-ot`+RPC comparison — harvest README (2026-07-22)

Harvested by the evidence-harvest lane on `sahltt-dev` (repo HEAD `df3742d9` at harvest
time). This directory carries the **stock-side** receipts for the v0.1 comparative claim
pass (`_sahltt/release-staging/claim-pass-brief.md`): the spillway campaign brief plus the
raw stock `-ot`+RPC (and plain single-box stock) receipts measured on the R720 / worker-box.

The matching **Speedwagon-side** receipts (T2/T3/T4/T5-A/T5-B) live under
`tests/evidence/topology-campaign-2026-07-20/` with their own harvest README; the
cross-check tables in both READMEs together cover every number the claim brief cites.

> **Note on quoted hashes.** SHA-256 digests quoted inside the captured receipts (and in the manifest tables of this README) are pre-transform private-repo originals and are non-normative; see the release-root `REDACTION-NOTE.md`, and treat `SHIPPED-HASHES.sha256` as the sole normative hash source for the shipped bytes.

## Contents

- `tests/evidence/spillway-comparison-2026-07-22/397-topology-spillway-brief.md` — the
  spillway campaign brief. Committed **verbatim** (byte-for-byte body) under a 6-line
  provenance comment; source `/path/to/spillway-rpc/397-topology-spillway-brief.md`,
  harvested 2026-07-22. The verbatim body was `cmp`-verified identical to the source.
- `tests/evidence/spillway-comparison-2026-07-22/receipts/` — the load-bearing subset of
  the raw stock receipt tree (475 files, 3.3 MB total; nothing exceeded the 5 MB
  bulk-skip threshold, so the whole tree was taken minus a `__pycache__` `.pyc`). Per
  cell (`T2-s`, `T3-s`, `T4-s`, `T5a-s`, `T5b-s`): `summary.json` / `final-summary.json`
  / `checkpoint.json`, per-repetition `r*.response.json` + `r*.validation.json`,
  `command.txt`, `placement.json` / `tensor-ownership.json` + their `.sha256`,
  `preflight` / `readiness` / `cleanup` / `error-scan` receipts, `server.log`, RTT and
  network receipts, worker sampler jsonl, and the `artifact-sha256.txt` manifests; plus
  the campaign-root provisioning receipts (`model-provenance.json`,
  `provisioning-attestation.txt`, `source-revision.txt`, the build/configure logs, and
  `t2-s-session.sha256`).

## Provenance and build attestation

- Upstream pin: stock llama.cpp at **b9867** commit
  `152d337fadb93c2a099653c4072d5512c92c5bfd` (`receipts/source-revision.txt`,
  `receipts/provisioning-attestation.txt`; `status_rows=0` clean tree).
- Stock CUDA head build: `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, `GGML_RPC=ON`,
  `CMAKE_CUDA_ARCHITECTURES=70` (V100). Stock CPU RPC worker: `GGML_RPC=ON`,
  `GGML_CUDA=OFF`. Binary sha256 for `llama-server` and `ggml-rpc-server` are stamped in
  `receipts/provisioning-attestation.txt`.
- Model: Qwen3.5-397B-A17B Q4_K_M, 7-part GGUF, `total_bytes=240590681792`, all parts
  hash-verified `ok`, authoritative content ID
  `sha256:b1f960cb78555b5d511a168f18c8774315c45d7e70eea2686bf9da9dd2a8dc88`
  (`receipts/model-provenance.json`). This is the **same** split content ID stamped by the
  Speedwagon T4/T5 cells, binding the source content across both substrates.

## Cross-check against the claim-pass brief (stock-side numbers)

Every stock number the claim brief cites was verified present in the harvested receipts.
Values are mean tok/s (with the receipt's own `sample_sd` where kept). **No discrepancies
found.**

| Claim-brief figure | Cell / column | Receipt value found | Source receipt | OK |
|---|---|---|---|:--:|
| T2-s `10.51 pp / 5.00 tg` | plain single-box stock (`--n-cpu-moe`) | pp `10.514579`, tg `4.996646` | `receipts/T2-s/pp/summary.json`, `receipts/T2-s/tg/summary.json` | ✅ |
| T3-s `7.60 pp` (EXCLUDED), `4.85 tg` | stock `-ot`+RPC | pp `7.598361` (excluded per ruling 4), tg `4.847533` | `receipts/T3-s/pp/summary.json`, `receipts/T3-s/tg/summary.json` | ✅ |
| T4-s `10.44 pp / 3.43 tg` | stock `-ot`+RPC | pp `10.436755`, tg `3.425401` | `receipts/T4-s/final-summary.json` | ✅ |
| T5a-s `11.00 pp / 2.88 tg` | stock `-ot`+RPC | pp `10.997321`, tg `2.876844` | `receipts/T5a-s/pp/summary.json`, `receipts/T5a-s/tg/summary.json` | ✅ |
| T5b-s `9.79 pp / 3.11 tg` | stock `-ot`+RPC whole-layer | pp `9.786278`, tg `3.108263` | `receipts/T5b-s/final-summary.json` | ✅ |

The granularity caveat the claim brief attaches to the T5b comparison is corroborated
directly inside `receipts/T5b-s/final-summary.json`: it records that "Stock/RPC assigns
complete fused expert tensors by whole layer; Speedwagon assigns expert IDs within every
layer," and that Speedwagon T5-B's cold remote experts took `276` of `115,200`
warmup-plus-measured tg assignments (`0.239583%`), whereas stock's remote whole layers
execute every decoded token.

## Integrity verification against the retained originals

The committed `receipts/` subset was checksum-verified against the campaign's own
`artifact-sha256.txt` manifest: **137/137 entries `OK`, 0 failed** for `T5b-s` (the cell
carrying the load-bearing T5b claim), confirming the committed bytes match the retained
originals.

Manifest / provisioning hashes quoted so the committed subset stays verifiable against the
retained originals:

| Manifest / receipt (retained original) | sha256 |
|---|---|
| `T5b-s/artifact-sha256.txt` (the manifest itself) | `41861fb3227eaf3ce965739a7ddfcb8661c0bbbd8020964f7486b512bb8379bc` |
| `model-provenance.json` | `34f4d48b3e8f5ec8f5787ea87b785641bb793a910fea523bf928bbdf9cd9f711` |
| `provisioning-attestation.txt` | `7464a57a78410a089f7f9082656ed5d0e8748cbaa2179ab677339b652ee0dfc5` |
| `source-revision.txt` | `05bd1c1339c88d0f155ca4181a37d083cf3d9d1079763916711bac4ef9fda7d2` |
| `t2-s-session.sha256` | `8684ac2496258a6af9d37ca4638fb120eab17cda1366916bee75a16f472f15c2` |

## Storage discipline ([[cross-release-split-storage-and-provenance]])

The **full** raw receipt trees (including any bulk logs and duplicate copies not needed
for the committed subset) remain retained on the measurement rigs at
`/home/user/spillway397/evidence/` on the **R720** (`user@expert-box.example`) and its worker-box
peer. The committed subset here is a faithful copy (integrity-verified above); the retained
originals are the authority for anything not carried in-tree. The spillway brief source
also remains at `/path/to/spillway-rpc/397-topology-spillway-brief.md`.
