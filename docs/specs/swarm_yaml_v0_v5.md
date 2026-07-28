# swarm.yaml Schema — Version 0, Draft 5

**Status:** Normative todo-2-41 amendment. Supersedes swarm.yaml v0v4 where this document differs; Box/Node/Lane/transport structure and all unrelated validation remain inherited from v0v4.

**Companions:** ff-split v0v10, ghost v0v7, test plan v0v9.

## 1. Artifact/deployment separation

`swarm.yaml` is deployment/session input. It never drives `ff model split` and is never embedded or hashed into canonical model artifacts.

A canonical model set has one dense head and one complete routed-expert bank identified by `dense_head_id` and `expert_bank_id`. A separately generated meta-package binds those canonical IDs and exact object hashes to one swarm’s worker/lane/topology choices. Changing box count, placement, tier, strategy, addresses, YAML order, or selected presentation paths requires at most rebuilding the meta-package, never re-splitting or rewriting canonical files.

Legacy topology-coupled manifest/head/shard v1/v2 sessions retain a separate compatibility branch. Canonical and legacy artifact sets cannot be mixed.

## 2. Canonical session requirements

For a canonical meta-package/session:

1. Dense architectural layers use `mode: dense` and remain entirely in the canonical head.
2. Every routed MoE layer in the main execution stack uses `mode: intercept` with every expert assigned exactly once to a worker Lane. A worker may be on the head Box; same-box execution still loads the canonical bank shard through that worker.
3. `decline` on a routed MoE layer is invalid for canonical artifacts because the canonical head intentionally has no routed backing bytes.
4. `operational.prefill_local: true` is invalid for canonical artifacts. Canonical sessions dispatch routed experts for every pass; no full/second head exists.
5. `dynamic` remains rejected in v0.
6. MTP/NextN layer placement in any mode remains rejected with `MTP execution is post-v0`, even though canonical storage contains its routed experts.
7. Shared experts, routers, and dense components can never appear in expert placement or meta-package object bindings.

Legacy sessions continue to interpret `decline`, `prefill_local`, full heads, and old swarm hashes exactly as v0v4 describes, but are labelled legacy/non-canonical.

## 3. Canonical artifact references

The canonical deployment meta-package, rather than canonical GGUF, records:

```yaml
meta_package_version: 1
artifact_contract: ff-canonical-cut-v1
dense_head_id: sha256:...
expert_bank_id: sha256:...
canonical_manifest_sha256: <hex>
swarm_sha256: <hex>                 # deployment provenance only
head:
  object_sha256: <hex>
  source: <safe path/reference>
  destination: <deployment path>
placements:
  - layer: <int>
    expert_id: <int>
    object_sha256: <hex>
    lane: <lane name>
    worker_node: <node name>
    source: <safe canonical shard path/reference>
    destination: <deployment path>
```

Topology-only fields such as Box, tier, strategy, endpoint, and selected roster may be present in the package. They are forbidden in the canonical manifest and GGUF metadata.

Every canonical main-stack `(layer, expert_id)` coordinate appears exactly once in placements. IDs/hashes must match the canonical manifest. Paths are deployment presentation only and never canonical identity inputs.

The package generator rejects missing/extra/duplicate coordinates, hash/ID mismatch, canonical/legacy mixing, shared/router/dense bindings, MTP placement, path traversal/absolute escape/symlink escape, and any output path inside the canonical artifact root.

## 4. Source and model facts

`model.identity` remains a human/runtime label for describe/log agreement and is not a canonical artifact identity. `model.metadata` remains session validation input and must agree with source-derived canonical manifest facts and worker describe output.

`model.full_model_path` is optional operator provenance only; canonical splitting does not read it from the swarm. `model.head_path` and `model.shard_root` are deployment paths and may differ across meta-packages/Nodes without changing canonical identity.

The Builder validates the canonical head’s `dense_head_id`, the shards’ `expert_bank_id`, canonical manifest SHA-256, source/model hard facts, and exact coordinate/hash bindings before plan acceptance. An absent `frankenfence.swarm_yaml_sha256` on a canonical head is correct and reported `not applicable`, not stale or insecure.

## 5. Invocation

```bash
ff model split --source model.gguf --out canonical-model/
ff model verify-split --manifest canonical-model/manifest.yaml
ff wip model create-meta-package \
  --manifest canonical-model/manifest.yaml \
  --config swarm.yaml \
  --out deployment-package/
```

`ff-worker --from-swarm` and Builder/runner tooling may consume the generated meta-package or its resolved bindings. They must not infer canonical bindings by filename alone.

## 6. Validation additions

Canonical branch validation is fail-loud:

- all routed main-stack MoE layers intercept with full exact expert coverage;
- zero canonical `decline` MoE layers and `prefill_local == false`;
- every placement coordinate resolves to one manifest shard with matching bank ID/hash;
- head contract/ID/hash and worker shard contract/ID/hash match the package;
- local/same-Box and remote workers follow identical object-binding rules;
- MTP placement remains rejected;
- deployment fields never appear in canonical artifacts.

The schema parser must select canonical vs legacy from an explicit meta-package/artifact contract. Missing fields never silently choose canonical mode.
