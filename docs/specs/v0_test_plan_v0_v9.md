# Speedwagon v0 Test Plan — Draft 9

**Status:** Normative todo-2-41 amendment. Supersedes v0 test plan v0v8 where this document differs; oracle/comparison semantics and unaffected component/operational/performance tests remain inherited from v0v8.

**Companions:** ff-split v0v10, ghost v0v7, swarm.yaml v0v5.

## 1. Canonical artifact pass/fail

All canonical comparisons are unmasked byte comparisons. A test may not remove UUID, time, path, or checksum fields to obtain equality; canonical outputs must not contain those unstable fields.

### 1.1 Source-byte and role preservation

For a fixture spanning dense components, routed MoE, router bias, shared experts, admitted routed bias sidecars, and MTP/NextN:

- every non-routed source tensor is real in the head with byte-identical payload;
- every admitted routed source tensor is a head ghost and its expert slice appears exactly once in the matching shard;
- no routed content remains real in the head;
- shared experts, routers/router bias, dense/attention/recurrent/embedding/output/NextN auxiliaries have zero shard copies and are never ghosts;
- MTP router/shared/auxiliary tensors are head-real, while its admitted routed weights are bank-only;
- bank cardinality is the sum of expert counts over all routed layers.

Pattern A/B, fused/ungated admitted layouts, quant slab/alignment, virtual ghost offsets, and exact tensor inventory retain v0v8/v0v9 tests. Unsupported scale/fused-sidecar/latent layouts remain fatal.

### 1.2 Exact repeat and output-location invariance

Two independent splits of the same source to different output roots produce byte-identical:

- `head.gguf_ff`;
- every shard;
- `manifest.yaml`;
- optional manifest checksum;
- `dense_head_id`, `expert_bank_id`, and all per-object hashes/sizes.

No masking helper is permitted.

A one-byte source/model-fact mutation changes the appropriate source digest/identity and at least one physical object hash. Filesystem rename/path-only changes do not.

### 1.3 Topology independence matrix

Split independently while varying, one at a time and in combinations:

- no deployment package;
- one, two, and N Boxes;
- all same-Box/local vs remote placements;
- CPU/GPU backend declarations and RAM/VRAM/NVMe tier declarations;
- placement strategy/hotness policy;
- management/REOP/preload endpoints;
- YAML key/rule/assignment order, whitespace, and comments;
- selected-intercept roster attempts;
- canonical and package output paths.

T0–TN must have identical canonical directory bytes, file hashes, manifests, and IDs. Only the separately generated meta-package may differ. Passing topology into split is a nonzero, loud failure.

### 1.4 Canonical verifier

A copied canonical set verifies offline without source or swarm as `CANONICAL/INTEGRITY-ONLY`; it must never claim source-relative completeness. A second run with the original complete `--source` (and split-time pre-promotion verification against trusted source inventory) must report `CANONICAL/SOURCE-COMPLETE` and prove every source tensor role is present. A re-signed head missing `blk.0.attn_norm.weight` is the mandatory distinction probe: integrity-only may validate the newly bound object set, but source-complete and promotion must reject it. Required negative mutations, each independently nonzero and naming the offending field/object:

- forbidden topology/provenance key in manifest, head, or shard;
- missing/extra/duplicate shard, coordinate, or tensor;
- incomplete Cartesian bank;
- shared/router/dense shard or ghost;
- routed tensor real in head;
- mixed IDs/contracts/schemas;
- one-byte object or manifest mutation;
- unknown manifest/contract version;
- absolute path, `..`, nested separator, duplicate resolved path, or symlink escape;
- non-canonical manifest serialization;
- skipped required check.

Verification keeps file descriptors bounded on a 30,721-file bank.

## 2. Ghost-loader additions

- canonical schema-2 `head_ghost` loads with topology/provenance metadata absent;
- Python/C++ classifier golden vectors include MTP routed weights and admitted routed biases as true, with shared/router/router-bias/NextN auxiliary/unsupported scale false;
- canonical contract/role IDs are type-checked;
- v1/v2 legacy heads retain exact prior behavior;
- canonical/legacy mixed metadata fails;
- MTP placement/execution remains rejected as post-v0.

## 3. Reversible meta-package proof

From canonical set C and swarm A, generate package A. Record canonical tree bytes/hashes. Delete package A, then generate materially different package B (box count, local/remote placement, tiers, strategy, endpoints, YAML order) using only C and swarm B: no source model and no split invocation. Require:

- package B validates and binds the same dense-head/bank IDs and object hashes;
- package A and B differ only in deployment metadata/presentation;
- canonical tree bytes/hashes remain unchanged;
- same-Box assignments reference the same canonical shard objects as remote assignments.

Negative package cases: incomplete/duplicate/unresolved coordinate, hash/ID mismatch, shared/router/dense binding, MTP placement, canonical/legacy mixing, path traversal/symlink escape, and output under the canonical root.

## 4. Legacy and migration

- synthetic/committed manifest/GGUF v1 and v2 load through explicit legacy branches and are labelled `LEGACY/NON-CANONICAL`;
- strict legacy verify validates original hashes/split/swarm semantics and cannot PASS when a required external swarm is unavailable;
- canonical and legacy objects cannot mix;
- a legacy full head is accepted as split source only after proving every tensor real and scrubbing inherited FF keys;
- a ghost legacy head is rejected with original-source re-cut guidance;
- no migration command claims to reconstruct missing bytes.

## 5. CLI/package/integration gates

- `ff model split` requires `--source` and `--out`; canonical help contains no topology/head-mode options;
- `--config`, `--swarm`, `--head-out`, `--prefill-local`, `--no-prefill-local`, and dual/full-head requests fail loud;
- stable family tree remains unchanged; implemented packaging stays `ff wip model create-meta-package`;
- Builder/runner/doctor/worker accept canonical bindings, treat absent head swarm hash as not applicable, use workers for same-Box experts, reject canonical decline/prefill and MTP placement, and retain explicit legacy behavior;
- package plumbing and public docs state one boundary consistently.

## 6. Required execution

1. Focused split/classifier/writer/manifest/verifier/meta-package/shard-reader/CLI/Builder tests.
2. Full Python suite with inherited failures reported, never hidden.
3. Relevant C++ ghost/classifier/shard tests and configured `ctest -L ff` equivalent.
4. Manifest/policy hash checks, cited-path gate, and canonical `bash scripts/ci.sh`.
5. Fork checkout and patch synchronization prove zero todo-2-41 fork changes.
6. Path-scoped status proves protected D-304/handoff/research and T5/T5B evidence unchanged.

A release-blocker PASS requires every topology-invariance, mutation, legacy, packaging, and boundary row above. No fuzzy artifact equality exists.
