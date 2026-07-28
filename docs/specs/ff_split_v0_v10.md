# ff-split Spec — Version 0, Draft 10

**Status:** Normative todo-2-41 amendment. Supersedes ff-split v0v9 where this document differs; unchanged GGUF layout, quant-slicing, alignment, activation/layout registry, and atomic-write rules remain inherited from v0v9.

**Scope:** Topology-independent canonical physical cut: one dense head, one complete routed-expert bank, and one canonical manifest. Owns artifact roles, metadata, identities, and legacy/migration behavior.

## 1. Human-ratified boundary

`ff model split --source MODEL --out DIR` consumes only the source model and emits:

- `<DIR>/head.gguf_ff`;
- one shard per `(layer, expert_id)` for every admitted routed MoE block, named `model-layer-L-expert-E.<quant>.gguf_ff`;
- `<DIR>/manifest.yaml`.

The canonical head retains all non-routed model content: embeddings, output/tokenizer/model structure and source metadata; every dense/recurrent/attention component; every router and router bias; every shared expert; MTP/NextN auxiliaries, attention, router, and shared experts. Shared experts are never ghosts and never shards.

Only admitted routed-expert content enters the bank. Routed weights and admitted routed component-bias sidecars are absent from real head storage, represented by ghost tensor-info entries when graph shape requires them, and stored exactly once in their expert shard. Router bias is not an expert sidecar and remains head-real.

The bank is complete over all routed MoE layers, independent of deployment. MTP routed weights are included as storage artifacts, but MTP execution and placement remain post-v0 and Builder-rejected. Scale sidecars, fused sidecars, latent-width layouts, or other layouts not admitted by v0v9 remain fatal; this amendment does not broaden the allowlist.

Canonical artifacts contain no placement, selected-intercept roster, box count, worker/lane, tier, strategy, address, swarm bytes/hash/path, `split_id`, UUID, timestamp, generated-at value, source/output path, producer/tool version, `prefill_local`, declined/intercept summaries, or full/second-head role. Same-box placement uses the same bank through a worker.

## 2. Source-derived model facts

The splitter derives all input facts from the source GGUF and its classifier. `swarm.yaml` is neither required nor accepted.

`source_facts` is a canonical mapping containing:

- `parts`: ordered by numeric part index, each `{part_index, size_bytes, sha256}`; a single GGUF is one part;
- `aggregate_sha256`: SHA-256 of the ordered part records under the multipart rule below;
- `architecture`, `n_layers`, sorted `mtp_layers`, sorted routed `moe_layers`;
- `n_routed_experts_per_layer`, `n_shared_experts_per_layer`, `router_top_k`;
- `hidden_size`, `ffn_intermediate_size`, normalized `activation_fn`;
- sorted `ffn_layout_by_layer`, source pattern, weight dtype/quant facts, and effective alignment.

Architecture-implicit activation and absent source KVs retain v0v9’s fail-closed evidence table. An operational activation dtype is not a model artifact fact and is excluded from canonical identities; deployment supplies it.

`n_shared_experts_per_layer` normally comes from the architecture's explicit `expert_shared_count` KV and is cross-checked against classified tensors. The pinned `qwen35moe` loader is the narrow exception: it does not read that KV, and when the key is absent the splitter derives exactly `1` only if every classified routed MoE block (including a stored MTP/NextN block, if present) carries the complete unindexed b9867 set `ffn_{gate_inp,gate,up,down}_shexp.weight`, with dimensions matching `embedding_length` and `expert_shared_feed_forward_length`. No shared tensors derives `0`. Missing/extra layers, partial components, shape mismatch, indexed or mixed layouts, unsupported architectures, and any explicit count that conflicts with the tensor contract are fatal. Derivation changes only source facts: shared tensors remain real in the dense head and never enter the routed bank. MTP execution and placement remain post-v0.

Multipart aggregate SHA-256 is computed over canonical JSON of the ordered `{part_index,size_bytes,sha256}` records. Filesystem names and paths are excluded. Part discovery/ordering and duplicate/missing-part validation remain v0v9/SI-038 source rules.

## 3. Deterministic identities

Canonical JSON is UTF-8 JSON with keys sorted lexicographically, compact separators, decimal integers, and arrays in the order specified here.

```text
dense_head_id = "sha256:" + sha256(canonical_json({
  "contract": "ff-canonical-cut-v1",
  "role": "dense_head",
  "boundary": "routed-experts-only-v1",
  "source": source_facts
}))

expert_bank_id = "sha256:" + sha256(canonical_json({
  "contract": "ff-canonical-cut-v1",
  "role": "expert_bank",
  "boundary": "routed-experts-only-v1",
  "source": source_facts
}))
```

These are semantic source+recipe identities, not physical-file checksums. Exact emitted bytes are independently bound by manifest SHA-256 and size fields. No emitted hash is included in an in-file ID preimage, avoiding circularity.

## 4. GGUF structural schemas and metadata

Head `frankenfence.schema_version` and shard `frankenfence.shard_schema_version` remain `2`: ghost tensor encoding and shard FFN structural encoding are unchanged. Canonical and legacy semantics are distinguished explicitly by `frankenfence.artifact_contract = "ff-canonical-cut-v1"`, never inferred from missing keys.

Before copying source metadata, the writer removes every inherited `frankenfence.*` key. It then emits only the allowlist. Source metadata admission is the closed b9867 vocabulary: every exact key/template in the bundled gguf-py `Keys.General` registry (indexed `{id}` templates expand only with decimal digits), the b9867 C++ loader's legacy `general.source.huggingface.repository` spelling, exact architecture keys in `LLM_KV_NAMES`, the four `quantize.imatrix.{file,dataset,entries_count,chunks_count}` keys written by b9867's quantizer, and standard tokenizer/multipart metadata. `general.*`, architecture, and `quantize.*` are not open extension prefixes. Unknown suffixes and deployment/session facts (including address, endpoint, node, placement, session, and topology fields in any otherwise-admitted namespace) are fatal before promotion. Admitted source metadata is copied verbatim and deterministically; output location and deployment topology remain absent from canonical bytes and identities.

### 4.1 Head allowlist

- `frankenfence.schema_version = 2`
- `frankenfence.file_kind = "head_ghost"`
- `frankenfence.artifact_contract = "ff-canonical-cut-v1"`
- `frankenfence.dense_head_id`
- `frankenfence.expert_bank_id`
- `frankenfence.source_sha256`
- `frankenfence.weight_dtype_or_quant`
- `frankenfence.n_layers`
- `frankenfence.mtp_layers` when non-empty
- `frankenfence.ghost_tensor_names`
- `frankenfence.ghost_tensor_layers`

Every ghost name is an admitted routed-expert role. Shared/router/dense/auxiliary names are fatal.

### 4.2 Shard allowlist

- `frankenfence.shard_schema_version = 2`
- `frankenfence.file_kind = "expert_shard"`
- `frankenfence.artifact_contract = "ff-canonical-cut-v1"`
- `frankenfence.dense_head_id`
- `frankenfence.expert_bank_id`
- `frankenfence.source_sha256`
- `frankenfence.layer_idx`, `frankenfence.expert_id`
- `frankenfence.weight_dtype_or_quant`
- `frankenfence.hidden_size`, `frankenfence.ffn_intermediate_size`
- `frankenfence.activation_fn`, `frankenfence.ffn_layout`
- already-admitted compute-affecting keys required by the represented layout

Shard tensor order remains weights in v0v9 canonical component order, then admitted bias sidecars. A routed component bias is no longer duplicated in the head.

## 5. Manifest v3

The canonical manifest has `manifest_version: 3` and `artifact_contract: ff-canonical-cut-v1`. Serialization is deterministic YAML with the following semantic content and order:

```yaml
manifest_version: 3
artifact_contract: ff-canonical-cut-v1
boundary: routed-experts-only-v1
dense_head_id: sha256:...
expert_bank_id: sha256:...
source:
  aggregate_sha256: <hex>
  parts: [{part_index: 0, size_bytes: <int>, sha256: <hex>}, ...]
  facts: <source_facts without duplicate parts/aggregate fields>
head:
  file: head.gguf_ff
  size_bytes: <int>
  sha256: <hex>
  real_tensor_count: <int>
  ghost_tensor_count: <int>
shards:
  - layer: <int>
    expert_id: <int>
    file: <fixed basename>
    size_bytes: <int>
    sha256: <hex>
    ffn_layout: <token>
    tensors: [<canonical tensor names>]
```

Shards sort numerically by `(layer, expert_id)`. Fixed sibling basenames are presentation, not identity inputs. Manifest paths are relative basenames only. No absolute path, `..`, separator-containing basename, URI, symlink escape, topology, provenance, or packaging block is allowed.

The manifest itself has no self-checksum. An optional `manifest.yaml.sha256` may bind its bytes but is not embedded.

## 6. Planning and emission

Classification occurs once over the full normalized block namespace. The canonical plan ghosts every admitted routed source tensor and emits every expert of every classified routed layer. There is no layer mode input.

Writes use private UUID-scoped staging names only. The UUID never enters canonical files or the manifest. Staged objects are fully re-opened and verified before promotion against the splitter's trusted in-process source inventory. Promotion order remains head, shards, optional manifest checksum, manifest last. Existing complete outputs require `--force`; partial failure never leaves a final manifest claiming completeness.

Output location must not affect bytes. A run to any writable directory produces byte-identical objects.

## 7. Verification

`ff model verify-split --manifest M` dispatches explicitly:

- manifest v3 + canonical contract: canonical verification below;
- manifest v1/v2 without canonical contract: legacy verification under §8;
- any mixed/unknown combination: fatal.

Canonical verification has two explicit levels. With only the copied canonical set it performs **integrity-only** verification: all checks below except source-relative completeness, and reports `CANONICAL/INTEGRITY-ONLY`, never canonical-complete. With `--source` (or the splitter's trusted in-process source inventory before promotion) it reopens the complete original source, requires its part digests and derived facts to match, proves the exact source tensor inventory/roles against the head and bank, and reports `CANONICAL/SOURCE-COMPLETE`. A manifest-carried inventory alone is not trusted as completeness proof because an omitted dense tensor and that inventory could be re-signed together.

Both levels:

1. validate exact v3 schema and reject forbidden/unknown topology/provenance fields;
2. resolve only safe sibling basenames under the manifest root and reject absolute paths, traversal, separators, duplicate resolved paths, and symlink escape;
3. check exact object count, size, and SHA-256;
4. parse every GGUF and check role, schema, contract, both IDs, source hash, and unique coordinates; derive available hard model facts from reopened standard GGUF KVs/tensor infos rather than trusting manifest labels;
5. prove the shard coordinates are the complete Cartesian set for every routed layer in source facts;
6. prove the internally represented head/shard role boundary: every routed role present is ghosted and present exactly once in its shard, no shared/router/dense shard or ghost, no routed real head copy;
7. check each shard’s normative tensor order, layout/inventory, and sidecar uniformity;
8. recompute `dense_head_id` and `expert_bank_id` from manifest source facts;
9. require canonical manifest reserialization to equal the manifest bytes.

Only source-complete verification may additionally claim that **all** non-routed source roles are present and real in the head and all admitted routed source roles are represented exactly once. Integrity-only verification is sufficient for byte-bound repackaging/runtime binding, but not for source-relative completeness or promotion. Skipping a check required at the selected level is failure, never PASS. Verification must keep bounded file descriptors for banks with at least 30,721 files.

## 8. Legacy compatibility and migration

New splits never produce manifest/GGUF v1/v2 topology-coupled artifacts. Readers retain explicit legacy behavior:

- validate legacy recorded files/hashes, split IDs, hard keys, and original swarm-derived content identity where its referenced swarm is available;
- report `LEGACY/NON-CANONICAL`;
- if an external legacy dependency is unavailable, strict verification fails rather than reporting PASS;
- reject canonical/legacy mixing.

There is no migration command. Re-run canonical split from the original complete model source. A legacy full/prefill head may be used as a source only after proving every tensor-info entry has real backing and stripping every inherited `frankenfence.*` key. A ghost head is rejected: missing routed bytes cannot be reconstructed, and selected legacy shards need not form a complete bank.

## 9. CLI

Canonical form:

```bash
ff model split --source MODEL --out DIR
ff model verify-split --manifest DIR/manifest.yaml                     # integrity-only
ff model verify-split --manifest DIR/manifest.yaml --source MODEL      # source-complete
```

`--config`, `--swarm`, `--head-out`, `--prefill-local`, `--no-prefill-local`, or any dual/full-head request is fatal with migration guidance. `--dry-run`, `--force`, `--verbose`, `--checksum-manifest`, and multipart staged-eviction may remain if they do not affect canonical bytes.

Deployment mapping is not split output. The existing WIP command owns reversible packaging:

```bash
ff wip model create-meta-package --manifest DIR/manifest.yaml --config swarm.yaml --out PACKAGE_DIR
```

Its output and validation are owned jointly with swarm.yaml v0v5 and never modify canonical objects.

## 10. Non-goals

No MTP execution, dynamic placement, virtual shards/source maps, uncut distributed loading, quant transformation, new architecture/sidecar admission, fork edit, or dual head is introduced here.
