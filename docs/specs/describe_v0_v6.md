# describe Response Schema — Version 0, Draft 6

**Status:** Frozen. Companion document to v0spec-5v12, REOP byte protocol v0v7, swarm.yaml schema v0v2, Expert Backend contract v0v3, and ff seam spec.
**Changes from draft 3:** cleanup pass for ff-split output file naming — one reference to a `.gguf` shard filename in an example error response updated to `.gguf_ff` (deliverable item 10). Companion-document version references refreshed to match the bumped spec versions. No semantic changes.
**Scope:** Formal schema for the YAML-encoded body returned by a Receiver in response to a REOP `describe` request (verb 1). Defines field names, types, constraints, and the Builder-side validation rules that compare the response against `swarm.yaml`.

The `describe` verb is the Builder's startup handshake with each Receiver: "who are you, what model are you holding, what experts are loaded, what activation dtype do you speak, what REOP version do you implement." The Builder uses the responses to validate the swarm's internal consistency (every routed expert in every intercepted layer is held by exactly one Lane Runner globally) and to construct the placement plan.

This document specifies *what fields must appear in the response body and how the Builder validates them*. The wire framing is in the REOP byte protocol (header frame + YAML body frame).

**Anchor:** in v0, the Builder contacts one Receiver per worker Box. That Receiver may host multiple Lane Runners, fans out expert assignments locally, recombines local Lane Runner outputs deterministically, and returns one REOP response. Placement remains exact: each `(layer, expert_id)` is owned by exactly one Lane Runner globally.

Changes from draft 2:
- **Receiver-coverage check scoped to worker Boxes.** Was "every `boxes[].name`"; now "every worker Box that hosts a Receiver." Head-only Boxes or non-worker Boxes (current or future) are not part of the describe Receiver set.
- **Empty `loaded_experts` failure-mode tightened.** If swarm.yaml assigns experts to a lane and the Lane Runner reports none, that's a fatal coverage violation, not a warning. The warning is reserved for the genuinely-idle case where swarm.yaml also assigns nothing.
- **`describe` itself is sent under REOP version 1.** The negotiation handles subsequent session traffic; the initial handshake is fixed-version.
- **Safe YAML behavior unified to "rejected."** Was "rejected or ignored"; protocol validation should reject ambiguity-creating constructs, not silently drop them.
- **`activation_fn` allowed values softened to model-family-specific.** The list is illustrative, not exhaustive — `"swiglu"` covers a gated structure rather than a scalar activation in some architectures.
- **Deterministic Lane Runner accumulation order pinned to placement-plan declaration order.** Removed the "e.g., sorted by lane_name or by placement-plan declaration order" ambiguity.
- **`diagnostic` section cross-reference renumbered to section 7** (drafted as section 6 in v1, shifted by the fanout/recombination insertion).
- **Receiver placement-plan source clarified.** The mechanism by which the Receiver builds its local `(layer, expert_id) → lane_name` table is outside this schema's scope.


**Changes from draft 4:**
- Rename ripple from the protocol rename: `reop_version`, `supported_reop_versions`; REPO -> REOP in prose. Pre-implementation, so field names follow the protocol name cleanly.
- **MTP layer namespace.** New optional `model_metadata.mtp_layers`; `n_layers` explicitly counts the main stack only; `moe_layers` validation admits declared MTP block indices; `mtp_layers` joins cross-Receiver consistency. Schema hook only -- v0 accepts and validates the field and never intercepts an MTP block (the Builder rejects such placement with an explicit "MTP execution is post-v0" error, swarm.yaml v0v3). The single-scalar `router_top_k` sharing assumption is now named rather than latent.
- Companion cites bumped.

**Changes from draft 5 (2026-07-15 — todo-2-20 merge, SI-024/SI-029 + SI-030):**
- **`activation_fn` is a closed enum** citing the expert_backend v0v5 activation registry ({silu, gelu, relu, relu_sqr, swiglu_oai}); the registry is the single vocabulary owner.
- **`ffn_layout_by_layer`** model-wide map (required at schema v2; keys exactly `moe_layers`; layout vocabulary owned by ff-split v0v9); per-lane `loaded_experts` entries gain the shard-derived **effective** `ffn_layout`, Builder-validated against the model map, swarm.yaml, and cross-Receiver.
- **`schema_version` acceptance `{1, 2}`**, legacy accepted indefinitely (mirrors ff-split v0v9).
- **Optional `diagnostic` host-memory block** (SI-030): advisory-only Builder RAM-fit warning when present.
- Companion cites: ff-split v0v9, expert_backend v0v5, swarm.yaml v0v4.
---

## 1. Overall structure

The body is a single UTF-8-encoded YAML document. Top-level fields:

```yaml
schema_version: 1                    # u32, this schema's version
reop_version: 1                      # u32, REOP protocol version the Receiver speaks
supported_reop_versions: [1]         # list of u32, all REOP versions the Receiver implements

worker_box_name: "<string>"          # the Receiver's box name (matches swarm.yaml boxes[].name)
model_identity: "<string>"           # model identity string (matches swarm.yaml model.identity)

model_metadata:
  # ... architectural parameters (see section 3)

lane_runners:
  # ... per-Lane Runner inventory (see section 4)

# Optional:
diagnostic:
  # ... build/version/uptime info, free-form (see section 7)
```

YAML is used (not packed binary) because `describe` is low-frequency and human-readable error messages matter more than wire efficiency. The body is parsed once per Receiver at session start.

All UTF-8 strings. No tabs in indentation (YAML standard). Field order in the document is not significant; the Builder parses by key.

### Parsing safety and size limits

The Builder parses `describe` bodies in **safe YAML mode**. Specifically:

- YAML aliases, anchors, custom tags, and executable/object construction tags are **rejected** as a parse error. The Builder uses safe YAML parsing and does not instantiate host-language (Python, C++, etc.) objects from tag directives. Documents containing these constructs cause `describe` to fail fatally with a parse-error message.
- The parsed top-level document MUST be a mapping. A top-level sequence, scalar, or null is a fatal protocol error.
- The maximum decoded body size is 1 MiB by default. Oversized bodies are fatal before any parsing is attempted.

The intent is to make the Builder's YAML handling robust against accidental or hostile inputs from misconfigured/compromised Receivers without requiring an audit of every YAML edge case.

---

## 2. Top-level fields

### `schema_version` (required, u32)

**Version 2 (2026-07-15, SI-029/SI-030):** responses declaring `schema_version: 2` carry the v2 additions (`model_metadata.ffn_layout_by_layer`, per-lane effective `ffn_layout`, optional `diagnostic` block). The Builder accepts exactly `{1, 2}` — mirroring ff-split v0v9's acceptance rule — and applies v2-only validations only to v2 responses. Legacy v1 responses remain accepted indefinitely.

The version of this `describe` response schema. v0 = `1`.

The Builder rejects a Receiver whose `schema_version` is not in its set of supported versions. Forward-compatible additions (new optional fields) do not bump this version; semantic changes (renaming a required field, changing the meaning of a value) do.

### `reop_version` (required, u32)

The REOP byte protocol version used to encode this `describe` response. MUST equal the `reop_version` field of the REOP header frame that wraps this body. v0 = `1`.

If the YAML body's `reop_version` disagrees with the REOP header's `reop_version`, the Builder rejects the response as a protocol error.

**The initial v0 `describe` request and response are always encoded with REOP `reop_version = 1`.** Version negotiation performed from `supported_reop_versions` applies to subsequent session traffic (`expert_compute`, `preload`, future verbs). In v0, the negotiated result must still resolve to 1. The describe handshake cannot itself be the subject of negotiation because the Builder has no other channel through which to learn the Receiver's supported versions.

### `supported_reop_versions` (required, list of u32, non-empty)

All REOP byte protocol versions this Receiver implements and is willing to use for subsequent session traffic. For v0, `[1]`. Future Receivers that implement both v1 and v2 would report `[1, 2]`.

The Builder selects the highest version present in both its supported set and the Receiver's `supported_reop_versions`. In v0 this selection must resolve to `1`; otherwise the Builder fails fast.

If the Builder and Receiver have no overlapping version, session start fails with a clear error.

### `worker_box_name` (required, string)

The name of the worker Box hosting this Receiver. **A Receiver is scoped to a Box, not to an individual Lane Runner.** The Builder sends one `describe` request to each expected worker Box's Receiver endpoint and validates that the response's `worker_box_name` matches the Box endpoint it contacted.

Constraints (same as swarm.yaml): non-empty, ASCII, `[a-zA-Z0-9_-]+`, at most 64 characters.

A worker Box Receiver may host and coordinate multiple Lane Runners. During `expert_compute`, the Receiver may fan out assignments to multiple local Lane Runners, collect their partial outputs, recombine them locally, and return a single REOP response to the Dispatcher. See section 5 for the recombination semantics.

**Validation:** the Builder associates each `describe` request with the specific worker Box endpoint it contacted (by hostname/port or whatever transport addressing is in use). The response's `worker_box_name` MUST match that expected Box. A valid-looking `describe` response from the wrong Box is fatal — this catches stale workers, swapped ports, copied configs, and accidental cross-wiring. Additionally:

- The Builder MUST find a matching `boxes[].name` in swarm.yaml. A response from a box name not in swarm.yaml is fatal (extra Receiver).
- Every worker Box in swarm.yaml that is expected to host a Receiver MUST receive a successful `describe` response from a Receiver reporting that Box name. Head-only Boxes, manager Boxes, or other Boxes with no Receiver endpoint are not part of the `describe` Receiver set and are not checked here.

### `model_identity` (required, string)

The model identity string, matching `swarm.yaml`'s `model.identity`. Example: `"Qwen3-30B-A3B@q4_k_m"`. Used to verify all Receivers and the head Box agree on what model they're serving.

Mixed-model Swarms are rejected: every Receiver's `model_identity` must equal `swarm.yaml`'s `model.identity` exactly. String comparison; no normalization.

---

## 3. `model_metadata`

The architectural parameters of the loaded model, reported back so the Builder can verify Receivers and swarm.yaml are consistent. This block is required.

```yaml
model_metadata:
  hidden_size: 4096
  ffn_intermediate_size: 14336
  activation_fn: "silu"
  activation_dtype: "bf16"
  weight_dtype_or_quant: "q4_k_m"
  n_routed_experts_per_layer: 128
  router_top_k: 8
  n_shared_experts_per_layer: 0       # optional, default 0
  n_layers: 48                         # main-stack transformer layers, blk.0 .. blk.47
  # mtp_layers: [48]                   # optional; MTP/NextN block indices past the main stack,
                                       # in ff-split-normalized blk.N namespace. Absent => none (v0 default).
  moe_layers: [3, 4, 5, ..., 47]      # the layers that have MoE structure
```

### Required fields

| Field | Type | Notes |
|-------|------|-------|
| `hidden_size` | u32, > 0 | Model hidden dimension. Must match `swarm.yaml`'s `model.hidden_size`. |
| `ffn_intermediate_size` | u32, > 0 | FFN intermediate width. Must match `swarm.yaml`. |
| `activation_fn` | string | **Closed enum** (SI-024, 2026-07-15 — supersedes draft 5's illustrative examples): exactly the tokens of the activation registry owned by the Expert Backend contract (expert_backend v0v5 §2): `silu`, `gelu`, `relu`, `relu_sqr`, `swiglu_oai`. This spec cites the registry rather than owning the vocabulary; unknown tokens are a fatal validation error. Must match `swarm.yaml` exactly. |
| `activation_dtype` | string | `"bf16"`, `"fp16"`, or `"fp32"`. The dtype accepted and returned on the REOP wire. The Backend may promote internally for arithmetic, but its input and output buffers use this dtype. Must match `swarm.yaml`. |
| `weight_dtype_or_quant` | string | How expert weights are stored on disk for shards held by this Receiver (e.g., `"bf16"`, `"fp16"`, `"q4_k_m"`, `"q8_0"`). Receiver-wide in v0: all expert shards loaded by this Receiver MUST share this value across its Lane Runners. Cross-Receiver differences are allowed and produce a Builder warning, since REOP wire compatibility is governed by `activation_dtype`, not on-disk quantization. |
| `n_routed_experts_per_layer` | u32, > 0 | Experts per MoE layer. Must match `swarm.yaml`. |
| `router_top_k` | u32, > 0, ≤ `n_routed_experts_per_layer` | Experts the router selects per token. Must match `swarm.yaml`. |
| `n_layers` | u32, > 0 | Count of **main-stack** transformer layers, block indices `[0, n_layers)`. Does not count MTP/NextN blocks. The Builder cross-checks this against the head model's metadata as normalized by ff-split (`frankenfence.n_layers`, ff-split v0v9). |
| `moe_layers` | list of u32 | Layer indices that have MoE structure. Each value in `[0, n_layers)` or in `mtp_layers`, sorted ascending, no duplicates. |
| `ffn_layout_by_layer` | map u32 → string | **Required at `schema_version ≥ 2`** (SI-029); absent in legacy responses, which remain accepted. Model-wide FFN layout map: one entry for **every** `moe_layers` index (exactly — missing or extra keys fatal), value ∈ {`gated_separate`, `gated_fused`, `ungated`} (vocabulary owner: ff-split v0v9 §3.2.2). Must match `swarm.yaml`'s `model.metadata.ffn_layout_by_layer` and is cross-Receiver-consistency-checked like the other architecture fields. |
| `mtp_layers` | list of u32; optional | Block indices of MTP / multi-token-prediction blocks that carry routed experts, in the ff-split-normalized `blk.N` namespace (typically `n_layers`, `n_layers+1`, ...). Sorted ascending, no duplicates, disjoint from `[0, n_layers)`. Absent or empty means the model has no MTP blocks -- the v0 default and the only configuration v0 executes. MTP blocks are assumed to share `router_top_k`; a per-block override is deferred until an architecture needs it. |

### Optional fields

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `n_shared_experts_per_layer` | u32, ≥ 0 | 0 | Number of shared experts per MoE layer. Shared experts live in the head file regardless of placement; reported here so the Builder can verify the model has the architecture swarm.yaml claims. |
| `diagnostic.host_memory_total_bytes` / `diagnostic.host_memory_available_bytes` | u64 | absent | **Optional diagnostics (SI-030, human pre-authorized 2026-07-15):** the worker samples host memory post-load and reports it. When present, the Builder may emit an **advisory** RAM-fit warning (Σ per-Box lane `memory_footprint_bytes` vs the Box's reported capacity — head/KV/OS excluded from the arithmetic; multiple Receivers on one Box counted once against one capacity figure). Never fatal, never load-bearing; a missing block suppresses the warning silently. The operator-declared `ram_budget_mb` alternative was considered and remains available to a future draft if determinism is wanted over sampling. |

### Cross-field constraints

- `router_top_k ≤ n_routed_experts_per_layer`.
- Every layer index in `moe_layers` is in `[0, n_layers)` **or** appears in `mtp_layers`. (Example rejection: "moe_layers contains index 48 but n_layers is 48 and 48 is not in mtp_layers".)
- `mtp_layers`, when present: sorted ascending, no duplicates, disjoint from `[0, n_layers)`.
- `moe_layers` is sorted ascending with no duplicates.
- For every layer that swarm.yaml's `placement.rules` references with mode `intercept`, that layer must appear in `moe_layers`. (Validated by the Builder cross-referencing swarm.yaml and `describe`.)

### Validation against `swarm.yaml`

Every field in `model_metadata` marked "Must match `swarm.yaml`" above is compared against the corresponding field in swarm.yaml's `model:` block. Mismatch is fatal — either swarm.yaml is wrong, the Receiver loaded the wrong model, or `describe` was misimplemented. The Builder reports the specific field and both values.

**Cross-Receiver consistency:** the Builder verifies that all Receivers report identical values for the required architecture fields in `model_metadata` (`hidden_size`, `ffn_intermediate_size`, `activation_fn`, `activation_dtype`, `n_routed_experts_per_layer`, `router_top_k`, `n_layers`, `moe_layers`, `mtp_layers` if present (absent-everywhere and present-identical are both consistent; present-on-some is fatal), `ffn_layout_by_layer` at `schema_version ≥ 2`, `n_shared_experts_per_layer` if present). Any cross-Receiver mismatch on these fields is fatal, even if one of the reported values happens to match swarm.yaml.

`weight_dtype_or_quant` is the one exception: it may legitimately vary across Receivers (one Box holds `q4_k_m` shards, another holds `bf16`) as long as all Receivers agree on `activation_dtype`. Cross-Receiver `weight_dtype_or_quant` mismatch produces a warning, not an error. The field is reported for transparency and footprint reasoning, not for wire compatibility.

---

## 4. `lane_runners`

A list of Lane Runner inventories, one entry per Lane Runner the Receiver hosts. Required and non-empty in v0. Each Lane Runner runs one Expert Backend.

```yaml
lane_runners:
  - lane_name: "lane0"
    backend_kind: "pytorch_cpu"
    activation_dtype: "bf16"
    supported_wire_quant_schemes: ["none"]
    loaded_experts:
      - layer: 3
        expert_ids: [0, 1, 2, 3, 4, 5, 6, 7]
      - layer: 4
        expert_ids: [0, 1, 2, 3, 4, 5, 6, 7]
    memory_footprint_bytes: 12884901888

  - lane_name: "lane1"
    backend_kind: "pytorch_cpu"
    activation_dtype: "bf16"
    supported_wire_quant_schemes: ["none"]
    loaded_experts:
      - layer: 3
        expert_ids: [8, 9, 10, 11, 12, 13, 14, 15]
    memory_footprint_bytes: 6442450944
```

### Per-Lane-Runner fields

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `lane_name` | string | Yes | Lane Runner identifier. See "Lane name resolution" below. |
| `backend_kind` | string | Yes | Expert Backend identifier. v0: `"pytorch_cpu"`. The schema permits future kinds, but a v0 Builder rejects unsupported values. |
| `activation_dtype` | string | Yes | The dtype this Backend accepts and returns on the REOP wire. MUST equal `model_metadata.activation_dtype`. The Backend may use a different internal arithmetic dtype (e.g., fp32 promotion); the wire dtype is what's reported here. (Mismatch is a Backend bug.) |
| `supported_wire_quant_schemes` | list of string | Yes | What `wire_quant_scheme` values this Backend accepts on the REOP wire. v0: `["none"]`. See "wire_quant_scheme string-to-numeric mapping" below. |
| `loaded_experts` | list of layer-expert objects | Yes | Which (layer, expert_id) pairs this Lane Runner holds. Constraints below. |
| `memory_footprint_bytes` | u64 | Yes | Approximate resident memory usage of the Lane Runner, in bytes. Used for diagnostics and the Builder's footprint summary. Not strictly validated. |

### Lane name resolution

`lane_name` is an opaque identifier whose only required property is exact match against `swarm.yaml`. The Builder MUST NOT parse semantics out of the string. The Lane Runner is resolved by `(worker_box_name, lane_name)`: the Builder looks up the Lane Runner under the worker Box identified by the response's `worker_box_name` in swarm.yaml and finds the lane whose name equals `lane_name` exactly.

**Recommended convention:** `<box_name>.<lane_local_name>` for globally unique-looking identifiers, or just `<lane_local_name>` if swarm.yaml uses Box-local names. Either is fine; the convention is set by swarm.yaml itself, not by this schema. The examples in this document use Box-local names (`"lane0"`, `"lane1"`) for clarity.

If swarm.yaml's schema requires lane names to be globally unique (e.g., always dotted), the Builder may additionally enforce uniqueness as a cross-Receiver check.

### `wire_quant_scheme` string-to-numeric mapping

`supported_wire_quant_schemes` uses string identifiers because YAML is the body's encoding. These map onto the numeric `wire_quant_scheme` field in the REOP header:

| String | REOP `wire_quant_scheme` | Meaning |
|--------|-------------------------|---------|
| `"none"` | `0` | Unquantized activations in `activation_dtype`. v0 mandates support for this. |

Future quant schemes (e.g., `"q8_send"`, `"q4_send"`) will be added with their own numeric IDs. v0 Receivers report `["none"]` and Dispatchers send `wire_quant_scheme = 0`.

### `loaded_experts` entry structure

```yaml
loaded_experts:
  - layer: <u32>
    expert_ids: [<u32>, <u32>, ...]
```

| Field | Type | Notes |
|-------|------|-------|
| `layer` | u32 | Layer index. Must appear in `model_metadata.moe_layers`. |
| `expert_ids` | list of u32 | Expert IDs held for this layer. Each value in `[0, n_routed_experts_per_layer)`. Sorted ascending, no duplicates within the entry. |

### Cross-field constraints within `lane_runners`

- `lane_runners` is non-empty.
- Lane names are unique within the response (no two Lane Runners on the same Receiver share a `lane_name`).
- For each `loaded_experts` entry, `layer` is in `model_metadata.moe_layers`.
- At `schema_version ≥ 2`, each `loaded_experts` entry carries `ffn_layout`: the **effective** layout derived from the actual shards the Lane Runner loaded (not echoed from configuration). The Builder validates it three ways (SI-029): against `model_metadata.ffn_layout_by_layer[layer]`, against swarm.yaml's map, and for cross-Receiver consistency. A shard-derived value contradicting the declared map is fatal — it means the artifacts on disk are not the model the session claims.
- For each `loaded_experts` entry, every `expert_ids` value is in `[0, n_routed_experts_per_layer)`, sorted ascending, no duplicates.
- A single Lane Runner does not list the same `(layer, expert_id)` pair twice (no duplicates within a single Lane Runner).
- **In v0, no `(layer, expert_id)` pair appears in more than one Lane Runner** within the same Receiver. (Cross-Receiver uniqueness is enforced by the global coverage check; see below.)
- A Lane Runner's `loaded_experts` may be empty only if swarm.yaml assigns no experts to that lane. If swarm.yaml assigns any experts to the lane and the response reports `loaded_experts: []`, coverage validation (see below) fails fatally — the gap is detected as a missing expert, not as an empty list per se. If swarm.yaml also assigns no experts to the lane, the Builder may warn because an idle Lane Runner is an unusual configuration.

### v0 expert ownership: exact and non-replicated

In v0, **each `(layer, expert_id)` assigned by swarm.yaml maps to exactly one Lane Runner globally across the entire swarm.** Duplicate ownership of the same `(layer, expert_id)` across multiple Lane Runners or Receivers is fatal.

This is the "exact ownership" rule. The Dispatcher routes each assignment to its single owning Lane Runner; the Receiver fans out to its local Lane Runners and recombines (section 5).

Future schema versions may relax this by changing placement from `(layer, expert_id) → lane_name` to `(layer, expert_id) → set<lane_name>` plus a dispatch policy (load balancing, redundancy). v0 does not support replicated expert ownership. The schema field shape stays the same; only the validation rule loosens.

A single expert split internally across lanes (expert tensor sharding) is also not supported by REOP v0; it would require a different REOP verb or response shape and is reserved for future versions.

### Validation against `swarm.yaml`

The Builder validates Lane Runner data by building two mappings and comparing them.

**Expected mapping** (from `swarm.yaml`'s `placement.rules`, after rule expansion):

```
(layer, expert_id) → exactly one (worker_box_name, lane_name)
```

**Observed mapping** (from all Receivers' `describe` responses):

```
(layer, expert_id) → set of (worker_box_name, lane_name) reporting that pair
```

The expected and observed mappings MUST be identical (as `(layer, expert_id) → single (worker_box_name, lane_name)`).

**Fatal cases:**
- Expected expert missing from all Lane Runners (no Receiver reported owning it).
- Expert reported by a Lane Runner not assigned to it in swarm.yaml.
- Same `(layer, expert_id)` reported by more than one Lane Runner (v0 forbids replication).
- Lane Runner reported by a Receiver but not declared under that Box in swarm.yaml.
- Declared Box (in swarm.yaml) missing a successful `describe` response (no Receiver answered for that Box).

**Other validations:**
- `supported_wire_quant_schemes` must contain `"none"` for every Lane Runner. v0 mandates this; a Backend that lacks `"none"` is fatal.
- `backend_kind` must be `"pytorch_cpu"` in v0; other values are fatal.
- Each Lane Runner's `activation_dtype` matches `model_metadata.activation_dtype`.

---

## 5. Receiver-local fanout and recombination

A worker Box Receiver may host multiple Lane Runners. For an `expert_compute` request, the Receiver:

1. **Partitions assignments by owning Lane Runner.** For each assignment in the request's SoA arrays, the Receiver looks up the assignment's `expert_id` against its local Lane Runner ownership table and routes the assignment to that Lane Runner.
2. **Invokes each participating Lane Runner locally.** The Receiver hands each Lane Runner its subset of assignments and the (shared) input activation; the Lane Runner runs its Expert Backend over its assignments and produces a partial output tensor of logical shape `[n_tokens, hidden_dim]` containing accumulated contributions for the assignments it handled.
3. **Recombines partial outputs.** The Receiver zero-initializes its output buffer and accumulates each Lane Runner's partial output into it.
4. **Returns one REOP response to the Dispatcher.** Regardless of how many local Lane Runners participated, the Receiver sends a single REOP response containing the combined `[n_tokens, hidden_dim]` output.

### Recombination contract

The Receiver's combined output follows the same contract as REOP's `expert_compute` (see reo-p v0v8 section 5):

```
out[t] += weight * FFN(expert, activation[t])
```

for every assignment `(token_idx, expert_id, weight)` in the request. The Receiver MUST zero-initialize its output buffer before accumulation begins. Partial outputs from local Lane Runners are accumulated into the same output buffer.

### Determinism

The Receiver MUST accumulate partial outputs in **deterministic Lane Runner order**, not in thread-completion order. **v0 accumulation order is the Lane Runner order in the Builder's validated placement plan (placement-plan declaration order).** This means the order in which the placement plan enumerates Lane Runners for this Receiver, not the order in which Lane Runners happen to be stored in the Receiver's internal data structures, not lexical `lane_name` order, and not thread-completion order. For floating-point arithmetic this matters because non-associativity makes accumulation order observable in the bit pattern of the result.

If a Receiver implementation uses a thread pool to run Lane Runners concurrently, it MUST collect all partial outputs and accumulate them in placement-plan declaration order, not in the order they happen to finish.

### Receiver-side placement-plan source

The mechanism by which the Receiver receives or constructs its local placement / Lane Runner ownership table is outside this `describe` schema. This schema only reports the inventory the Receiver has; Builder-side validation ensures the reported inventory matches swarm.yaml before session start. The Receiver's internal mapping that powers the partition step is its own concern, as is the channel (if any) through which the Builder communicates ordering or other metadata back to the Receiver after `describe` succeeds.

### Wire output

v0 sends the recombined Box-level output unquantized, in `activation_dtype`, with `wire_quant_scheme = 0` (`"none"`).

Future versions may allow the Receiver to quantize or otherwise compress the single recombined Box-level response before sending it over the wire. v0 sends unquantized `activation_dtype` output.

---

## 6. Error responses

If the Receiver cannot construct a valid response (e.g., it hasn't finished loading, encountered a fatal error during preload, etc.), it returns a REOP error response:

```
Frame 0: common header with verb=1, flags = bit 0 set (error)
Frame 1: UTF-8 error string (NOT a YAML body)
```

The error string is human-readable, suitable for direct display. It SHOULD include the Receiver's box name and a concise reason. Example:

```
"the-reference-workstation: model load failed: shard file model-layer-3-expert-7.q4_k_m.gguf_ff missing"
```

The Builder logs the error string and fails session start with a clear top-level message identifying which Receiver failed. v0 has no automatic retry of `describe` failures.

---

## 7. Optional `diagnostic` block

```yaml
diagnostic:
  ff_worker_version: "0.1.0"
  process_uptime_seconds: 42
  hostname: "the-reference-workstation.local"
  pytorch_version: "2.6.0"          # if backend_kind is pytorch_*
  build_flags: ["DEBUG"]            # optional
```

Free-form. The Builder logs the contents for traceability but does not validate any field within it. Useful for bug reports.

Future schema versions may promote some of these to required fields if cross-Receiver consistency becomes important.

---

## 8. Worked example

A two-Box swarm running Qwen3-30B-A3B@q4_k_m. Each worker Box has one Box-scoped Receiver hosting two Lane Runners. Each Receiver holds 64 of the 128 routed experts for layers 3 and 4 (the example is truncated to two MoE layers for brevity). Lane names are Box-local; full identification is `(worker_box_name, lane_name)`.

**Receiver hosted on Box `the-reference-workstation` response:**

```yaml
schema_version: 1
reop_version: 1
supported_reop_versions: [1]

worker_box_name: "the-reference-workstation"
model_identity: "Qwen3-30B-A3B@q4_k_m"

model_metadata:
  hidden_size: 4096
  ffn_intermediate_size: 14336
  activation_fn: "silu"
  activation_dtype: "bf16"
  weight_dtype_or_quant: "q4_k_m"
  n_routed_experts_per_layer: 128
  router_top_k: 8
  n_shared_experts_per_layer: 0
  n_layers: 48
  moe_layers: [3, 4]

lane_runners:
  - lane_name: "lane0"
    backend_kind: "pytorch_cpu"
    activation_dtype: "bf16"
    supported_wire_quant_schemes: ["none"]
    loaded_experts:
      - layer: 3
        expert_ids: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
      - layer: 4
        expert_ids: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    memory_footprint_bytes: 25769803776

  - lane_name: "lane1"
    backend_kind: "pytorch_cpu"
    activation_dtype: "bf16"
    supported_wire_quant_schemes: ["none"]
    loaded_experts:
      - layer: 3
        expert_ids: [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                     48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]
      - layer: 4
        expert_ids: [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                     48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]
    memory_footprint_bytes: 25769803776

diagnostic:
  ff_worker_version: "0.1.0"
  process_uptime_seconds: 18
  hostname: "the-reference-workstation.local"
  pytorch_version: "2.6.0"
```

**Receiver hosted on Box `mbp` response** (experts 64–127, structurally identical otherwise): same `model_metadata`, `worker_box_name: "mbp"`, `lane_runners` with `lane_name: "lane0"` and `"lane1"` holding `{64..95}` and `{96..127}` respectively for both intercepted layers.

During an `expert_compute` request, the Dispatcher routes each assignment to the owning Box (`the-reference-workstation` or `mbp` per expert ID) and that Box's single Receiver. The Receiver looks up the assignment against its local `(layer, expert_id) → lane_name` ownership table, partitions assignments across `lane0` and `lane1`, invokes both Lane Runners locally, recombines their partial outputs in lane-name order (`lane0` then `lane1`), and returns one REOP response to the Dispatcher.

The Builder receives both `describe` responses, verifies:
- The `describe` response from the Box `the-reference-workstation` endpoint has `worker_box_name: "the-reference-workstation"` (matching the contacted endpoint).
- Both `model_identity` strings equal `"Qwen3-30B-A3B@q4_k_m"`.
- All required `model_metadata` fields match swarm.yaml's `model:` block and agree across both Receivers.
- Building the observed `(layer, expert_id) → (worker_box_name, lane_name)` mapping from the union of both responses yields exactly the swarm.yaml-expected mapping: layer 3 experts 0..31 → `(the-reference-workstation, lane0)`, 32..63 → `(the-reference-workstation, lane1)`, 64..95 → `(mbp, lane0)`, 96..127 → `(mbp, lane1)`; same for layer 4.
- No `(layer, expert_id)` pair is reported by more than one Lane Runner.
- Each Lane Runner's `activation_dtype` matches `model_metadata.activation_dtype` and `backend_kind` is `"pytorch_cpu"`.
- Every Lane Runner's `supported_wire_quant_schemes` contains `"none"`.

Validation passes; the Builder constructs the placement plan and proceeds.

---

## 9. Builder validation summary

For reference, the full set of checks the Builder runs on each `describe` response:

1. **Transport-level:** response received within timeout from the contacted Box endpoint. Body size ≤ 1 MiB.
2. **Wire-level:** response is a valid REOP frame with verb=1, body is valid UTF-8, body is parseable in safe YAML mode (no aliases/custom tags), top-level document is a mapping.
3. **Schema version:** `schema_version` is in the Builder's supported set.
4. **REOP version match:** body's `reop_version` equals the REOP header's `reop_version`. At least one value in `supported_reop_versions` is in the Builder's supported set; the Builder picks the highest overlap.
5. **Box endpoint identity:** `worker_box_name` matches the Box endpoint the Builder contacted. (Catches stale workers, swapped ports, copied configs.)
6. **swarm.yaml identity:** `worker_box_name` matches a `boxes[].name` in swarm.yaml. `model_identity` equals swarm.yaml's `model.identity`.
7. **Model metadata:** all required fields present, types valid, cross-field constraints satisfied. Every "must match swarm.yaml" field equals the swarm.yaml value.
8. **Lane Runners structural:** `lane_runners` non-empty. Each Lane Runner has all required fields with valid types. `lane_name` resolves to a swarm.yaml entry under the worker Box. `backend_kind == "pytorch_cpu"` (v0). `activation_dtype == model_metadata.activation_dtype`. `supported_wire_quant_schemes` contains `"none"`.
9. **Exact coverage (cross-Receiver):** the observed mapping `(layer, expert_id) → (worker_box_name, lane_name)` built from the union of all `describe` responses equals the swarm.yaml-derived expected mapping exactly. No missing experts, no extra experts, no duplicate ownership.
10. **Cross-Receiver model_metadata consistency:** all Receivers report identical required architecture fields. `weight_dtype_or_quant` may differ (warning only).
11. **Coverage completeness:** every worker Box declared in swarm.yaml with a Receiver endpoint produced a successful `describe` response. Missing worker Receivers are fatal. Non-Receiver Boxes (head-only, manager, etc.) are not checked here.

Any check failure is fatal and surfaces a specific error message identifying the Receiver and the violated check.

### Unknown-field policy

For `schema_version: 1`:
- Unknown top-level fields are ignored with debug-level logging unless they shadow or conflict with required fields.
- Unknown fields inside `diagnostic` are ignored without logging.
- Unknown fields inside structured blocks (`model_metadata`, `lane_runners` entries, `loaded_experts` entries) are ignored with debug logging.
- Missing or wrong-type required fields are always fatal.

The intent: future schemas can add fields without breaking v0 Builders, while clearly incorrect required-field types fail loudly. v0 Builders log unknown fields so misconfigurations surface during development.

---

## 10. Quick reference

**Body format:** YAML, UTF-8, single frame.

**Required top-level fields:** `schema_version`, `reop_version`, `supported_reop_versions`, `worker_box_name`, `model_identity`, `model_metadata`, `lane_runners`.

**Optional top-level fields:** `diagnostic`.

**Required model_metadata fields:** `hidden_size`, `ffn_intermediate_size`, `activation_fn`, `activation_dtype`, `weight_dtype_or_quant`, `n_routed_experts_per_layer`, `router_top_k`, `n_layers`, `moe_layers`. (`mtp_layers` is optional; when present it joins the cross-Receiver consistency set.)

**Required per-Lane-Runner fields:** `lane_name`, `backend_kind`, `activation_dtype`, `supported_wire_quant_schemes`, `loaded_experts`, `memory_footprint_bytes`.

**v0 invariants:**
- One Receiver per worker Box. Receiver is Box-scoped and may host multiple Lane Runners.
- `schema_version` = 1.
- `reop_version` = 1; body's `reop_version` equals REOP header's `reop_version`.
- `supported_reop_versions` contains 1.
- `activation_dtype` is the wire input/output dtype (Backend may promote internally); same value across all Receivers and matching swarm.yaml.
- `supported_wire_quant_schemes` contains `"none"` for every Lane Runner (string `"none"` ↔ REOP numeric `0`).
- `backend_kind` = `"pytorch_cpu"` (v0's only Expert Backend).
- `lane_runners` is non-empty.
- `weight_dtype_or_quant` is Receiver-wide; cross-Receiver mismatch is warning-only.
- Each `(layer, expert_id)` is owned by exactly one Lane Runner globally (no replication).
- Receiver-local fanout: Receiver partitions assignments across local Lane Runners, accumulates outputs in deterministic Lane Runner order, returns one REOP response per request.

**Validation failure modes:**
- Body size > 1 MiB, body not parseable as safe YAML, top-level not a mapping.
- Schema/REOP version unsupported, or body `reop_version` ≠ header `reop_version`.
- `worker_box_name` doesn't match contacted Box endpoint.
- Identity mismatch against swarm.yaml (box name not declared, `model_identity` doesn't match).
- Required model_metadata field missing or wrong type.
- Model_metadata mismatch against swarm.yaml.
- Cross-Receiver model_metadata disagreement (anything other than `weight_dtype_or_quant`).
- Lane Runner uses unsupported `backend_kind` (v0: must be `"pytorch_cpu"`).
- Lane Runner doesn't support `"none"` wire quant scheme.
- Activation dtype mismatch between Lane Runner and model_metadata.
- Coverage: missing expert, extra expert, duplicate ownership.
- Declared Box in swarm.yaml without a successful `describe` response.

All are fatal; v0 has no automatic recovery. The error message identifies the Receiver and the specific check that failed.

---

*End of describe response schema. The Receiver reports its Box identity, model architecture, and Lane Runner inventory in YAML; the Builder validates against swarm.yaml and the contacted Box endpoint, then constructs the placement plan from the validated whole. v0 enforces exact non-replicated expert ownership and Receiver-scoped Boxes with internal Lane Runner fanout. Future versions can relax these without changing the schema's field shape.*
