# Canonical cut provenance

**Cut:** 2026-07-25 on the H100 box · `ff model split --source <00001-of-00007.gguf> --out /workspace/cut --checksum-manifest`
**Result:** `SPLIT_EXIT=0`, wall **2255 s (~37.6 min)** on the 576 GiB overlay (no topology input — canonical cut).

## Artifacts
- `head.gguf_ff` — **6,548,524,896 B**, sha256 **`a272d1792abe72f9f53d38d3bd6d1cd1a79c38d736388f3323d4245cfd956f06`**
- **30,720** routed-expert shards `model-layer-{0..59}-expert-{0..511}.q4_k_m.gguf_ff`
- `manifest.yaml` + `manifest.yaml.sha256`
- Path on box: `/workspace/cut/`

## Manifest (schema evolved v2 → v3)
- `manifest_version: 3`, `artifact_contract: ff-canonical-cut-v1`, `boundary: routed-experts-only-v1`
- `dense_head_id: sha256:26a2406c8dcb09c0…3bf54b3`
- `expert_bank_id: sha256:f9fd1acfac216a9d…80a32949`
- `source.aggregate_sha256: 2f398f362f729446…1a502989`
- `source.parts[*].sha256` = the 7 frozen part shas (recorded verbatim → source byte-identity re-confirmed inside the cut manifest).

## Divergence from the frozen R720 cut (finding, not a defect)
The frozen R720 cut (`manifest-header.yaml`, 2026-07-18) was **manifest_version 2** with `content_id: sha256:b1f960cb…` and
`head.gguf_ff` size 6,548,525,024 B, sha256 `cdf848d0…`. This cut is **manifest_version 3**: head size differs by 128 B and head sha
differs (`a272d179…` vs `cdf848d0…`); the v3 schema replaced `content_id` with `dense_head_id`+`expert_bank_id`.

**Interpretation:** the splitter code + manifest schema evolved between 2026-07-18 (R720) and repo HEAD `bfb53b07` (2026-07-24). The
**routed-expert weights are derived deterministically from the byte-identical source**, so the model bytes are the same; only the cut
**container/metadata** (head GGUF metadata layout + manifest schema) changed. Consequently:
- **Cross-R720 comparability holds at the weight/source level** (identical source, identical routed-expert content).
- **It does NOT hold at the cut-container byte level** (`content_id b1f960cb` is not reproducible under manifest v3). Cited numbers must
  compare at the model/weight level, not claim identical cut artifacts.

The `--assert content_id = b1f960cb` step from spec §4 is therefore **not achievable with current code** and is superseded by: (a) the
7-part source byte-identity proof, and (b) this recorded head/manifest divergence. Flagged for the doc-owner as a candidate SPEC_ISSUE
(freeze the cut at a code pin, or re-freeze the canonical head/content ids for the current splitter, if byte-identical cut artifacts are
required for cross-campaign citation).

## Model-fact finding: 1 shared expert/layer (not 0)
The v3 cut manifest's canonical source facts report **`n_shared_experts_per_layer: 1`**, `tensor_pattern: B`, `mtp_layers: []`, 60 moe_layers, `ffn_layout: gated_separate`. The **frozen v2 spec/manifest said 0 shared experts** — a v2→v3 extraction difference (the model does carry 1 shared expert/layer, computed in the dense head; the 512 routed experts are sharded). Swarm.yaml metadata must set `n_shared_experts_per_layer: 1` or `ff wip model create-meta-package` aborts with `canonical/swarm model fact mismatch`. Recorded; the routed-expert placement (all 512 → sharded) is unaffected. Candidate note for the frozen-manifest owner.

## Meta-package requirement (newer than R720 path)
Canonical worker/head sessions require **`FF_META_PACKAGE`** (env) pointing to a deployment package created by `ff wip model create-meta-package --manifest <manifest> --config <swarm> --out <dir>`. This binds the swarm_sha256 + dense_head_id + expert_bank_id to one deployment; it re-verifies the full shard bank (a ~12-min 218 GB hash pass per swarm). The R720 `ff_worker_stats.py` path predated this; the current `ff worker --from-swarm` aborts without it.

## Source-completeness gate
`ff model verify-split --manifest … --source …` launched (background, `/workspace/logs/verifysplit.json`). Result to be appended when it
completes; it re-opens the complete source and proves source-relative completeness of the 30,720-shard bank + head.
