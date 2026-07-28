# Ghost Tensor Patch Spec — Version 0, Draft 7

**Status:** Normative todo-2-41 amendment. Supersedes ghost tensor patch v0v6 where this document differs; v0v6 loader mechanics, memory-safety rules, error discipline, and build-flag behavior remain normative.

**Companions:** ff-split v0v10, swarm.yaml v0v5, test plan v0v9.

## 1. Canonical head contract

A canonical physical head uses:

- `frankenfence.schema_version = 2`;
- `frankenfence.file_kind = head_ghost`;
- `frankenfence.artifact_contract = ff-canonical-cut-v1`;
- non-empty, duplicate-free `ghost_tensor_names` and `ghost_tensor_layers` covering every admitted routed-expert role in the canonical bank.

The loader continues to accept legacy schema `{1,2}` heads and `head_prefill_local` under their legacy branch. Canonical semantics are selected only by the explicit contract key; absence never implies canonical.

The canonical head may omit `declined_layers`, `dense_layers`, `swarm_yaml_sha256`, producer versions, split UUID, and prefill flags. The loader does not require them. The seam’s session plan, not head metadata, owns placement.

## 2. Ghost-name classification

`is_routed_expert_tensor_name(arch, name)` remains conservative and architecture-bounded. For every admitted architecture it accepts exactly the source roles ff-split v0v10 can put in the bank:

- routed expert weights for the admitted separate/fused/ungated layouts and Pattern A/B names;
- admitted per-component routed expert bias sidecars (`ffn_{gate,up,down}_exps.bias` and per-expert equivalents) where the architecture’s supported builder consumes them as expert-local components.

It rejects:

- all `_shexp` shared-expert names;
- router weights and router biases (`gate_inp`, expert-selection bias, or architecture equivalent);
- dense, attention, recurrent, embedding, norm, output, tokenizer, NextN auxiliary, and other non-routed names;
- scale/fused-sidecar forms not admitted by ff-split v0v10;
- any name/architecture outside the exact Python/C++ equivalence table.

Bias suffix identity remains distinct from weight identity. A routed expert bias is ghostable; a router bias is not.

## 3. MTP/NextN namespace

Pinned b9867 Qwen35MoE MTP is a real block containing router, routed experts, shared experts, attention, and NextN auxiliaries. Canonical storage ghosts only its admitted routed expert weights/biases. The normalized layer index must be declared in `frankenfence.mtp_layers`; `ghost_tensor_layers` remains valid over `[0,n_layers) ∪ mtp_layers`.

The classifier uses the same routed name forms at an MTP layer index and still rejects that block’s shared/router/auxiliary names. This is artifact loading only. Builder rejection of MTP placement/execution remains mandatory; the loader amendment does not enable an MTP session.

## 4. Why routed biases are storage-safe ghosts

At pinned b9867, expert component biases are arguments to `build_moe_ffn`; router bias is consumed during routing. In the current maintained patch, the seam decision occurs after routing and returns the seam node before the local expert FFN block dereferences routed weights, routed biases, or scales. Therefore an admitted routed bias follows the routed weight’s storage boundary, while router bias stays real.

Post-load validation remains layout-agnostic: every declared ghost has no backing storage; every non-ghost persistent tensor has backing; no ghost is offloaded; no kernel may consume a ghost. Python/C++ classifier equivalence and seam-node graph tests are required before an architecture/bias form is admitted.

## 5. Validation and compatibility

For a canonical head, the loader additionally validates the explicit contract string and requires both deterministic role IDs to be strings. It does not recompute those IDs; canonical offline verification does. Unknown contract values are fatal.

Legacy `head_ghost`/`head_prefill_local` behavior is unchanged. Canonical and legacy metadata must not be mixed in one file. Head structural schema remains 2 because ghost tensor representation is unchanged.

Required tests:

- canonical schema-2 head loads with topology/provenance keys absent;
- main-stack and MTP routed weights classify true; their shared/router/auxiliary peers classify false;
- admitted routed bias classifies true and router bias/unsupported scale classifies false;
- malformed shared/router/dense ghost entries fail with the offending name;
- legacy schema-1/2 heads retain their existing behavior;
- a canonical session without complete intercept coverage is rejected before graph execution, and MTP placement remains rejected as post-v0.
