# Seam Patch Points Spec — Version 0, Draft 5

**Status:** Frozen. Companion document to v0spec-5v11, ghost tensor patch v0v5, REOP byte protocol v0v8 (reo-p_v0_v8.md), and Expert Backend contract v0v4.
**Scope:** Specification for the Seam — the C++ component in modified ff_llama.cpp that intercepts MoE expert compute on intercepted layers, routes activations and routing decisions to the Scheduler/Dispatcher, and feeds returned activations back into the compute graph. Defines the patch points by behavior and interface, not by source-file line number.

The Seam is the bridge between ff_llama.cpp's compute graph and Speedwagon's REOP Dispatcher. The compute graph proceeds normally for everything except the MoE compute step on intercepted layers; for those, the Seam diverts the activations + routing decisions out to the Scheduler, waits for the recombined output, and feeds it back into the graph as if the MoE op had run locally.

This document specifies *what* the Seam must do and *what interfaces* it exposes. Exact source-file locations in upstream llama.cpp are deferred to the code agent at implementation time. The agent will use grep + compile to find the right insertion points; this spec gives the contract those insertion points must satisfy.

Changes from draft 3:
- **"Does not modify ggml" rephrased.** "Modifying ggml" was too broad — the implementation may use existing ggml extension points (callbacks, custom ops, graph segmentation). The constraint is "no structural changes to ggml tensor definitions or backend kernels"; the preferred path uses what's already there, falling back to split execution if no suitable extension point allows blocking dispatch.
- **"No local FFN nodes" scoped to routed-expert FFN nodes.** Shared experts remain local in all cases. The phrasing was overbroad in several places; tightened throughout to "no local routed-expert FFN ops" so shared-expert paths are not accidentally pruned.
- **Section 1 `prefill_local` wording aligned with Strategy B.** Was generic; now specifies pass-specific graph construction explicitly.
- **Scheduler lifecycle wording tightened.** "Constructed during session initialization, after model load and after the Builder has produced the validated placement plan."


Changes from draft 4:
- Rename ripple; companion cites bumped (v0spec-5v11, ghost tensor patch v0v5, reo-p v0v8, Expert Backend contract v0v4); telemetry/plan-sync cites now point at the ff seam wire format spec (ff_seam_wire_v0_v1.md).
- **Pass-agnosticism cross-wired:** the existing "MUST NOT infer pass type from n_tokens" rule is now stated as the Seam-side half of the two-sided contract with reo-p v0v8; quick reference updated (multi-token/MTP decode is a decode pass).
- **One-intercept-in-flight recorded as a deliberate Seam-owned v0 constraint**, with the transport migration path (reo-p v0v8 Stages A/B) cross-referenced from the synchronous-semantics, threading, and open-questions sections; the threading open question is narrowed accordingly.
- Layer-mode table gains a namespace forward note (MTP indices; v0 main-stack-only sizing is safe).
---

## 1. What the Seam does and does not do

### Does

- **Identifies intercepted layers at session initialization.** Reads the Builder's validated placement plan (the canonical source of truth for per-layer mode) and remembers which layer indices are intercepted, declined, or dense. Head-file metadata such as `frankenfence.ghost_tensor_layers`, `declined_layers`, and `dense_layers` may be used for consistency checks only; it is not the runtime source of truth.
- **Splits MoE compute into separately-callable steps.** In upstream llama.cpp, the routing computation (router gate + top-k selection + weight normalization) and the per-expert FFN computation are typically inlined together. The Seam exposes routing as a separately-callable step so the Seam can intercept *after* routing but *before* per-expert FFN compute. For non-intercepted layers, the steps are still composed normally; the refactor is transparent.
- **On an intercepted layer's MoE step:** captures the routing decision (token-to-expert assignments and weights) and the layer's input activation, hands them to the Scheduler via an in-process function call, blocks until the Scheduler returns recombined output, and substitutes that output where the local routed-expert FFN would have written. Shared-expert output, if present in the architecture, is computed locally and combined with the Seam-returned routed output exactly as upstream.
- **Handles shared expert compute locally.** Shared experts (if any) live in the head file regardless of layer mode (per v0spec-5v11 and ff-split spec). The Seam computes shared experts using the normal compute graph path; only routed-expert compute is intercepted.
- **Handles `prefill_local` mode by pass-specific graph construction.** For `head_prefill_local` prefill graphs, intercepted layers build local routed-expert FFN nodes; the head file has full weights and the graph runs entirely locally. For decode graphs against the same head file, those same layers build the Seam callback node and dispatch to remote workers. The choice between local nodes and the callback node is made at graph construction time based on the pass type supplied to the build function, not at callback runtime.
- **Handles declined layers.** A layer marked `decline` in placement is not intercepted by the Seam; its routed-expert compute runs locally against weights present in the head file. The Seam's per-layer check returns "not intercepted" for declined layers and the compute graph proceeds unchanged.
- **Provides telemetry hooks.** Per-intercept timing and metadata are published to the Scheduler's telemetry channel (defined in the ff seam wire format spec (ff_seam_wire_v0_v1.md)). The Seam does not own the telemetry transport — it publishes via the Scheduler's API.

### Does not

- **Does not implement the routing computation itself.** The router gate, top-k, and weight normalization remain in ggml/llama.cpp kernels exactly as upstream. The Seam exposes those existing kernels as a callable step and consumes their output.
- **Does not implement REOP transport.** The Dispatcher (separate component, also in C++) owns ZeroMQ sockets, retry logic, and wire-format serialization per the REOP byte protocol. The Seam calls the Scheduler; the Scheduler calls the Dispatcher.
- **Does not load model weights.** The ghost tensor patch (#6) handles loading. The Seam consumes the loaded model context.
- **Does not require structural changes to ggml tensor definitions or backend kernels.** The preferred implementation uses existing ggml/llama.cpp extension points such as callbacks, custom ops, or host-side graph segmentation between executor passes. If no existing ggml callback/custom-op mechanism can safely host a blocking Seam dispatch (see blocking-safe context requirement in section 4), the implementation must use a split-execution strategy rather than adding invasive ggml backend changes.
- **Does not handle dynamic placement changes.** v0 placement is static; the Seam reads the intercept-layer set once at model load and does not update during the session. The plan-sync channel in v0spec-5v11 is reserved for future dynamic placement.
- **Does not block on disk I/O.** The Scheduler/Dispatcher handle network and IPC; the Seam waits on an in-process function return.
- **Does not own thread synchronization.** v0 inference is single-threaded through the Seam call; the Seam's blocking wait is a normal function return. Multi-threaded inference is post-v0 and would introduce a Seam-internal locking discipline that v0 does not specify. This one-intercept-in-flight property is a deliberate v0 constraint held at the Seam, not a protocol limit — REOP is specified to survive multiplexed transports without wire changes (reo-p v0v8, "Concurrency model and transport migration path").

---

## 2. The compute graph in ff_llama.cpp: what changes

### Upstream MoE compute (conceptual)

For a transformer layer with MoE, the upstream compute graph for the FFN portion is approximately:

```
input_activation: [n_tokens, hidden_dim]
    |
    v
router_output = router_gate(input_activation)     # [n_tokens, n_experts]
    |
    v
(expert_indices, expert_weights) = topk_and_norm(router_output, k=router_top_k)
    |
    v
moe_output = per_expert_ffn(input_activation, expert_indices, expert_weights, expert_weights_tensor)
    |
    v
add_residual(input_activation, moe_output)
    |
    v
output_activation: [n_tokens, hidden_dim]
```

The `per_expert_ffn` step is implemented as a single fused ggml op (or a small group of ops) that takes the routing decisions and produces the recombined output. It dereferences expert weight tensors directly.

### Speedwagon MoE compute, intercepted layer

For an intercepted layer, the Seam replaces the local routed-expert FFN compute with a runtime callback that dispatches to remote workers. Shared experts, if present, remain on the local compute path. Critically, this happens in two phases — graph-construction time and graph-execution time — because routing tensors are graph values, not C++ values, until the graph executes.

**At graph-construction time**, the Seam:

1. Builds the normal router gate + top-k + normalization sub-graph that produces `expert_indices` and `expert_weights` as graph tensors (these are not yet computed).
2. Allocates an output tensor descriptor with the same logical shape and dtype as the routed-expert FFN output would have.
3. Inserts a runtime callback node (or ggml custom op, depending on the host code's existing extension mechanism) that depends on `input_activation`, `expert_indices`, `expert_weights`, and produces the output tensor. This callback is named `seam_intercept_callback`.
4. Wires the output tensor into the same downstream consumers (residual add and any shared-expert combination) where the local routed-expert FFN output would have flowed.

**At graph-execution time**, when the executor reaches the callback node:

1. The executor has already materialized `input_activation`, `expert_indices`, and `expert_weights` (or made them readable from CPU memory, depending on backend residency).
2. The callback reads the materialized routing tensors, calls the Scheduler synchronously, writes the returned bytes into the output tensor's storage, and returns control to the graph executor.
3. The graph executor proceeds to downstream nodes as normal.

Conceptual diagram:

```
[graph build]                       [graph execute]

input_activation:                   input_activation = compute_input_activation(...)
  (graph node)                                              |
        |                                                    v
        v                           expert_indices, expert_weights =
router_output = router_gate(...)        topk_and_norm(router_gate(input_activation))
        |                                                    |
        v                                                    v
(expert_indices,                    moe_output = seam_intercept_callback(
 expert_weights) =                     layer_idx,
   topk_and_norm(router_output)        materialize(input_activation),
        |                              materialize(expert_indices),
        v                              materialize(expert_weights)
moe_output = seam_intercept              ── synchronously calls Scheduler ──
  _callback_node(                        returns recombined output bytes
    layer_idx,
    input_activation,                  )
    expert_indices,                                          |
    expert_weights                                           v
  )                                 graph_continue: combine moe_output with
        |                              shared-expert output, add residual, ...
        v
combine with shared, add residual
```

`seam_intercept_callback` is the in-process Seam runtime entry point. It is the only component new in the intercepted-layer compute path; the surrounding graph nodes are unchanged.

### Speedwagon MoE compute, non-intercepted layer

Identical to upstream. The Seam's per-layer dispatch decision (made at graph-construction time) decides whether to insert the `seam_intercept_callback` node or fall through to local routed-expert FFN compute nodes. Shared-expert ops are unaffected by this decision; they remain local in all cases.

### Shared experts

If the model has shared experts (`n_shared_experts_per_layer > 0`), they are computed locally regardless of intercept status. The shared-expert compute path is upstream-identical; the Seam does not touch it. The Seam intercept point is specifically the *routed-expert* compute step.

For architectures with shared experts, the Seam intercept replaces only the routed-expert FFN contribution. The shared-expert branch remains local and is combined with the Seam-returned routed-expert output at the same graph location where upstream would combine shared and routed outputs. The Seam must not double-add shared output or omit it — the existing combination op (typically an element-wise add or weighted combination) consumes the Seam's output tensor exactly where the local routed FFN output would have flowed.

---

## 3. Patch points

The Seam requires four distinct patches to ff_llama.cpp. Each is named here by its conceptual function; the code agent will locate the actual upstream code site by searching for the described behavior.

### Patch point 1: Expose routing outputs as named graph tensors

**Behavior to find:** the upstream code that fuses router gate, top-k selection, and weight normalization into a single block. In many architectures these are already separate ggml ops whose outputs flow into the per-expert FFN op; in some they may be inlined or hidden behind a helper function. Typically located in the model's forward-pass construction (e.g., a `build_*_moe()` function in llama.cpp's model-specific build code, or a shared MoE graph builder).

**Change:** ensure the routing outputs (`expert_indices` and `expert_weights`) are accessible as named `ggml_tensor *` values in the build function's local scope, so the Seam can wire them as inputs to its callback node. Do not change the routing computation itself; only its accessibility. In most architectures this is already the case and no change is needed beyond capturing the existing tensor handles.

**Acceptance criteria:**
- For non-intercepted layers, the compute graph produces token-for-token identical output to upstream (no measurable numerical drift).
- For intercepted layers, the `expert_indices` and `expert_weights` ggml tensors are available as named handles before the Seam decides whether to insert local FFN compute or the callback node.
- The routing computation runs exactly once per layer regardless of intercept status (no duplicate kernel scheduling).

### Patch point 2: Insert the Seam callback node on intercepted layers

**Behavior to find:** the point in `build_*_moe()` (or equivalent) where the per-expert FFN compute op (`ggml_mul_mat_id` or similar) is added to the graph. This op consumes routing outputs and produces the layer's routed-expert FFN output tensor.

**Change:** at graph-construction time, check the Seam's intercept decision for this layer. If the layer is intercepted, do NOT add the local routed-expert FFN ops to the graph. Instead, add a Seam callback node (`seam_intercept_callback`) that depends on `input_activation`, `expert_indices`, and `expert_weights` and produces an output tensor of the same shape and dtype the local routed-expert FFN would have produced. The callback node's runtime implementation calls the Scheduler synchronously when the graph executes. For non-intercepted layers, add the local routed-expert FFN ops exactly as upstream. Shared-expert ops, if present in the architecture, are added to the graph in both cases — the patch does not affect shared-expert compute.

The callback node can be implemented as a ggml custom op, or — depending on what host extension mechanisms ff_llama.cpp already uses — as an opaque "external compute" node whose execution defers to a registered C++ function. The code agent selects the mechanism that fits the codebase.

**Acceptance criteria:**
- The intercept decision is made once per layer at graph-construction time and is O(1) (set membership, not linear scan).
- For non-intercepted layers, the executable graph is operation-equivalent to upstream: same local compute ops, same data dependencies, and token-for-token identical output. Harmless refactors that rename tensors or expose handles without changing operations or results are acceptable. The hard acceptance criterion is zero numerical drift.
- For intercepted layers, exactly one callback node is added per layer, with edges to `input_activation`, `expert_indices`, and `expert_weights`. No local routed-expert FFN ops are added for that intercepted layer. Shared-expert ops, if present, remain local and unchanged.
- The callback node's output tensor is consumed by the same downstream nodes (shared-expert combination, residual add, etc.) where the local FFN output would have flowed.

### Patch point 3: Defense-in-depth against ghost-tensor consumption

**Behavior to find:** any graph-construction code path that would create a ggml node consuming a routed-expert weight tensor, AND any runtime backend dispatch path that would launch a kernel against a routed-expert weight tensor. The Seam's intercept logic should prevent the former entirely on intercepted layers, but defense-in-depth catches the case where intercept logic misses a layer.

**Change:** two checks:
- **At graph construction:** when adding a node that consumes a routed-expert weight tensor, assert (debug) or early-return-with-error (release) that the tensor is not a ghost. Uses `is_ghost_tensor()` from the ghost tensor patch. This catches the case where patch point 2's intercept decision incorrectly returned "not intercepted" for an intercepted layer — the graph builder would then try to add a local FFN node that would consume a ghost tensor.
- **At runtime backend dispatch:** before invoking a backend kernel, assert that the kernel's input weight tensors are not ghosts. Defense in depth for the same case.

A graph node that would consume ghost expert weights must not enter the executable graph except through the Seam intercept path.

**Acceptance criteria:**
- In a correctly-patched build, neither assertion fires during normal execution.
- If the Seam's intercept logic ever fails to divert an intercepted layer, the graph-construction assertion catches it before the graph is executed.
- If somehow the graph-construction check is bypassed, the runtime check catches it before a backend kernel attempts to dereference null `data`.
- Release builds may opt for early-return-with-error instead of assert; the choice is build-time configurable.

### Patch point 4: Initialize Seam state from the Builder's placement plan

**Behavior to find:** the model-load completion point where the runtime's compute paths become active. The Seam needs to be initialized after the Builder has produced the validated placement plan and before any graph is constructed.

**Source of truth for layer modes:** the **Builder's validated placement plan** supplied at session start. This plan expands swarm.yaml's `placement.rules` to per-layer modes (`dense`, `decline`, `intercept`, `dynamic`-reserved) and is the only authoritative source for what mode each layer runs in.

Head-file metadata such as `frankenfence.ghost_tensor_layers`, `frankenfence.declined_layers`, and `frankenfence.dense_layers` may be used as consistency checks during initialization (the Builder cross-validates them against the placement plan), but they are not the runtime source of truth. In particular, `head_prefill_local` files have no ghost-tensor metadata at all — intercepted layers there have full weights — but the Seam still needs to know those layers are intercepted for decode passes.

**Change:** at session initialization (after the Builder finishes validation), the Seam:
- Builds an in-memory layer-mode table from the placement plan: array of size `n_layers`, each entry containing the layer's mode (`dense`/`decline`/`intercept`/`dynamic`-reserved).
- Acquires references to the ghost-set query (`is_ghost_tensor`) from the ghost tensor patch.
- Records the model's architecture parameters (n_layers, n_routed_experts_per_layer, router_top_k, hidden_dim, activation_dtype) for runtime use and telemetry.

**Forward note (describe v0v5 / ff-split v0v8):** when a model declares MTP blocks, the block-index namespace is `[0, n_layers) ∪ mtp_layers` (indices past the main stack, in the ff-split-normalized `blk.N` namespace). A mode table covering that namespace needs a sparse map or an extended array, and `get_layer_mode()` must answer for MTP indices. **v0 may size the table over the main stack only:** the Builder rejects placement on MTP blocks (swarm.yaml v0v3), so no v0 graph ever queries an MTP index. This note exists so the O(1)-array assumption is recognized as main-stack-scoped rather than silently universal.

The Seam's per-layer query at graph-construction time:

```cpp
LayerMode get_layer_mode(int layer_idx) const;  // O(1) array lookup
```

**Acceptance criteria:**
- Seam state is initialized before any graph construction call.
- Seam state is read-only after initialization (v0; dynamic placement is post-v0).
- `get_layer_mode(layer_idx)` is O(1).
- Model context outlives Seam state; teardown order: Seam state destroyed before model context.
- For `head_prefill_local` files, `intercept`-mode layers are still reported as intercepted by `get_layer_mode`. The mode comes from the placement plan, not from the head file.

---

## 4. The `seam_intercept_callback` interface

The Seam exposes itself to the graph as a callback function (or ggml custom op) named `seam_intercept_callback`. This is a *runtime* entry point that executes when the graph executor reaches the callback node, not a graph-construction-time function. By the time the callback runs, its input tensors have been materialized by prior graph nodes; their values are readable.

The callback's signature is roughly:

```cpp
// Conceptual API. Exact types and the surrounding callback registration
// mechanism are deferred to implementation (ggml custom op, opaque node
// callback, or whatever extension point ff_llama.cpp uses).
void seam_intercept_callback(
    const SeamCallbackContext & ctx,       // Seam state + layer_idx + pass type
    const ggml_tensor * input_activation,  // materialized at callback time
    const ggml_tensor * expert_indices,    // materialized at callback time
    const ggml_tensor * expert_weights,    // materialized at callback time
    ggml_tensor * output_tensor            // pre-allocated; callback fills its data
);
```

`SeamCallbackContext` is constructed at graph build time and captured by the callback closure. It carries the layer_idx, the current pass type (prefill vs decode), the Seam's intercept-set table, references to the Scheduler, and pointers to model architecture parameters for telemetry.

### Behavior at execution time

When the graph executor reaches the callback node, the input tensors have already been computed. The callback:

1. **Validate inputs.**
   - `layer_idx` is in the placement plan's intercept set (re-checked from `ctx` for defense in depth).
   - `input_activation` has logical shape `[n_tokens, hidden_dim]` matching the model's declared `activation_dtype`.
   - `expert_indices` and `expert_weights` have matching shapes `[n_tokens, router_top_k]`.
   - **Logical vs physical shape:** the `[n_tokens, hidden_dim]` and `[n_tokens, router_top_k]` shapes are *logical*. The implementation derives physical dimensions, strides, and contiguity from the actual `ggml_tensor` metadata (`ne[]`, `nb[]`, `type`) — it must not assume ggml's `ne[]` order matches the human notation. A future architecture or backend may produce these tensors with a transposed dimension order; the Seam reads them through ggml's accessors.

   Validation failures are fatal — they indicate a compute-graph construction bug.

2. **Cross-check pass type and layer mode.** The pass type (prefill or decode) is supplied as an explicit field in `SeamCallbackContext`, populated by the inference loop before graph execution. The Seam validates that the callback was added correctly: under Strategy B, the callback fires only when the build-time decision was "dispatch." If the callback finds itself executing on a (`head_prefill_local`, prefill, intercept) layer — which should never happen because the prefill graph for that combination doesn't include the callback node — the callback aborts fatally. This is a defensive check; it should never fire in a correctly-built graph.

   The Seam MUST NOT infer prefill vs decode from `n_tokens` alone — batching, chunked prefill, speculative flows, and future multi-sequence execution can make token count ambiguous.

   This is the Seam-side half of a two-sided contract: the wire below is deliberately pass-blind (reo-p v0v8, "Pass-type agnosticism"). Nothing the Seam sends encodes pass type, and no downstream component (Scheduler, Dispatcher, Receiver, Backend) may re-derive it from batch shape. Multi-token decode (MTP heads, speculative verification) is a decode pass that happens to carry `n_tokens = 1 + n_draft`; it flows through this callback unchanged.

3. **Validate REOP size bounds.** Before dispatch, the Seam validates:
   - `n_tokens <= operational.max_tokens_per_request` (from swarm.yaml's `operational` section, default 8192).
   - `n_assignments <= operational.max_assignments_per_request` (default 65536), where `n_assignments = n_tokens * router_top_k`.
   - `n_tokens * router_top_k` is computed with overflow-safe arithmetic (using widened intermediate type or explicit overflow check).
   - `hidden_dim` matches the model metadata's `hidden_size`.

   Failures are fatal graph/runtime errors. They indicate a malformed batch or routing state — not worker errors. Catching them at the Seam boundary surfaces them before wire dispatch, where the failure mode would be a Receiver-side rejection (with less context).

4. **Materialize routing tensors to CPU canonical form.** If `expert_indices` and `expert_weights` are not in CPU-readable memory at this point (e.g., they were computed on a GPU backend), the Seam materializes them. Materialization includes any required backend synchronization (e.g., `cudaDeviceSynchronize`, Metal command-buffer wait, or the backend's equivalent); assignment construction must read fully materialized values, not queued or asynchronous results. The Seam then normalizes them into canonical assignment form:
   - `expert_id` values: read through ggml's tensor accessors, validated to be in `[0, n_routed_experts_per_layer)` and uint32-representable.
   - `weights`: fp32, validated as finite.
   - Ordering: token-row order, then top-k rank order within each token row (matches the REOP SoA encoding requirement).

   Layout interpretation comes from the ggml tensor metadata (`ne[]`, `nb[]`); the Seam does not assume row-major or column-major from the human notation.

5. **Prepare activation for send.** See section 7 (activation handling). v0 attempts a zero-copy CPU view when preconditions are met; otherwise materializes a staging buffer. As with routing tensors, materializing an activation from a backend includes any required synchronization — the send must not race with backend writes still in flight.

6. **Convert to REOP SoA assignment arrays.** For each token row, emit `router_top_k` assignment entries with `token_idx = row_index`, `expert_id = normalized_expert_ids[row, k]`, `weight = normalized_weights[row, k]`. Total assignments = `n_tokens * router_top_k`.

   The Seam does not call ZeroMQ or serialize wire bytes; it produces in-memory arrays that the Scheduler/Dispatcher consume.

7. **Call the Scheduler.** The Seam invokes `Scheduler::dispatch_layer()` with the layer_idx, activation view, and assignment arrays. This is an **in-process function call**, not an IPC or network call. The Scheduler is C++ code in the same binary; the call returns when the Scheduler has the recombined output ready (or has signaled failure).

8. **Receive and validate the recombined output.** The Scheduler returns a `DispatchResult` containing the output buffer location, byte count, dispatcher_request_id, retry_count, success flag, and (on failure) failure_reason. The Seam validates:
   - Buffer is non-null and byte count matches expected (`n_tokens * hidden_dim * sizeof(activation_dtype)`).
   - Dtype-appropriate finite-value check: in debug builds, for floating dtypes the Seam may sample a few output bytes and confirm they are finite. The Seam MUST NOT treat an all-zero token row as an error — zero output can be legitimate (zero input, pathological weights, mock Dispatcher, etc.).
   - Scheduler reported success.

9. **Write the output into the graph tensor.** The Seam copies (or moves, depending on the ownership convention chosen — see section 5) the Scheduler's returned bytes into the pre-allocated `output_tensor`'s data region. For CPU-resident output, this is a `memcpy` (or zero-copy if Scheduler allocates directly into the output tensor's storage). For backend-managed output, the Seam uses the backend's upload API.

10. **Publish telemetry.** The Seam constructs a `TelemetryRecord` using fields it owns (layer_idx, n_tokens, n_assignments, intercept_start_ns, intercept_end_ns, computed locally) plus fields returned from the Scheduler in `DispatchResult` (dispatcher_request_id, retry_count, success, failure_reason). The Seam publishes via `Scheduler::publish_telemetry()`. Fire-and-forget.

11. **Return.** Control returns to the graph executor, which proceeds to downstream nodes.

### Synchronous semantics and blocking-safe context

The callback is **synchronous** — it returns only when the recombined output is available or a fatal error has occurred. v0 does not implement Seam-side asynchronous dispatch; that's a v1+ optimization for hiding network latency behind unrelated graph compute (which is hard within a single graph's execution model anyway). When v1+ revisits async dispatch, the transport side is already mapped: reo-p v0v8 Migration Stage A (Dispatcher REQ → DEALER) is Dispatcher-only and wire-compatible with deployed v0 Receivers. What Stage A does *not* solve is the Seam side — hiding network latency requires the graph executor to have something else to run, which is an engine-execution-model question, not a socket question.

**The callback must execute in a blocking-safe host context.** It performs network/IPC dispatch, which can take milliseconds to tens of milliseconds in normal operation. This is incompatible with:

- Backend kernel threads (CPU thread pool workers driving short ggml kernels).
- GPU command queue callbacks (CUDA stream callbacks, Metal completion handlers).
- Internal ggml worker contexts where blocking would stall the executor's scheduling assumptions.

If the available ggml custom-op mechanism cannot safely block, the implementation must use a split-execution strategy (execute the graph up to the callback, materialize routing tensors, dispatch, then resume the graph) rather than a blocking custom op that runs in an unsafe context. The exact mechanism — whether to register the callback as a ggml custom op, an `eval_callback`-style hook between graph segments, or a manual split-and-resume — is an implementation choice the code agent makes based on the available llama.cpp/ggml extension points.

Acceptance criterion: the callback runs in a host context that the host code documents (or empirically demonstrates) as safe for blocking network calls. The implementer must verify this rather than assume it; not every "callback" site in modern llama.cpp is suitable.

### Error handling

The Scheduler's `dispatch_layer()` may signal failure (network timeout, worker error, etc.) via the success flag in `DispatchResult`. v0 policy is per the REOP byte protocol: any unrecoverable dispatch failure is a fatal session error. The Seam propagates the failure up by aborting the inference call — the mechanism depends on the host code's existing error path (returning an error code from the callback, throwing, setting an error flag in the runtime). v0 does not implement fallback to local compute on dispatch failure.

---

## 5. The Scheduler interface

The Scheduler is the C++ component between the Seam and the Dispatcher. v0spec-5v11 names it; this section names the interface points the Seam uses.

```cpp
// Conceptual API. The Scheduler holds REOP Dispatcher references internally.
namespace ff {

    struct DispatchResult {
        bool success;                       // false on fatal failure
        uint64_t dispatcher_request_id;     // matches REOP header request_id
        int retry_count;                    // 0 if first attempt succeeded, >0 if retried
        size_t bytes_written;               // bytes the Dispatcher wrote into output_buffer
        std::string failure_reason;         // empty on success
    };

    class Scheduler {
    public:
        // Called by Seam on every intercept.
        // Blocks until recombined output is available or a fatal error occurs.
        // The output_buffer is allocated and owned by the caller (Seam).
        // dispatch_layer fills the buffer and returns metadata including
        // request_id and retry_count for the Seam to use in telemetry.
        DispatchResult dispatch_layer(
            int layer_idx,
            const ActivationView & activation,         // borrowed view of input
            const AssignmentArrays & assignments,      // SoA: token_idx[], expert_id[], weight[]
            ActivationBuffer & output_buffer           // pre-allocated output target
        );

        // Called by Seam after each dispatch_layer for telemetry.
        // Fire-and-forget; does not block.
        void publish_telemetry(const TelemetryRecord & record);

        // Called by Seam at graph-construction time to query layer mode.
        // Reads from the Builder's placement plan (not from head-file metadata).
        LayerMode get_layer_mode(int layer_idx) const;
    };
}
```

The Scheduler owns the dispatch's request_id and retry_count because those are properties of the wire transaction it conducts via the Dispatcher. The Seam owns timing fields (intercept_start_ns, intercept_end_ns) and per-call shape fields (layer_idx, n_tokens, n_assignments) because those are properties of the callback invocation. The Seam combines both sources when constructing the `TelemetryRecord` for `publish_telemetry`.

### Lifecycle

The Scheduler is constructed during session initialization, after model load and after the Builder has produced the validated placement plan. It outlives the Seam state. It is destroyed during session teardown after the Seam state is destroyed.

### Threading

v0 inference is single-threaded through the Seam → Scheduler → Dispatcher call chain. The Scheduler does not need internal locks for the hot-path methods (`dispatch_layer`, `get_layer_mode`). `publish_telemetry` may be called concurrently if telemetry is published from a worker thread; in v0 it's called from the same thread as `dispatch_layer` and no special discipline is needed.

The plan-sync channel (Master Planner → C++ Planner → Scheduler) operates on a separate thread and updates the placement plan asynchronously. v0 reads the plan at startup only; the plan-sync infrastructure exists but is a no-op for placement updates. When v1+ enables dynamic placement, plan updates will require an atomic swap of the placement table that `get_layer_mode` reads. The Scheduler request queue and Dispatcher multiplexing that multi-threaded inference would require correspond to reo-p v0v8 Stages A/B on the transport side.

### Why Scheduler instead of Seam-to-Dispatcher directly

Separation of concerns. The Seam is the compute-graph integration; the Dispatcher is the REOP wire format and socket management; the Scheduler is the policy layer (which Receiver holds which expert, telemetry aggregation, retry coordination). Squashing Seam and Dispatcher into one component would mix graph-level concerns with socket-level concerns and make testing each in isolation harder.

In v0 the Scheduler is thin (static lookup + telemetry publish, per v0spec-5v11). It exists as a named layer so v1+ Master Planner additions don't require ripping apart Seam-Dispatcher coupling.

---

## 6. Per-layer dispatch decision

The decision happens in two stages: a graph-construction-time decision about which graph nodes to add (local routed-expert FFN nodes vs callback node), and a callback-runtime defensive cross-check that fires only if the build-time decision was wrong. Shared-expert nodes are added in all cases regardless of this decision.

### Graph-construction-time decision

At graph build, for each layer in the model, the Seam queries `Scheduler::get_layer_mode(layer_idx)` and the current pass type, then chooses graph structure:

| Layer mode (from placement plan) | head file kind | Pass type | Graph construction action |
|----------------------------------|----------------|-----------|---------------------------|
| `dense` | any | any | No MoE compute path entered (layer has no router/no experts). Build dense FFN as upstream. |
| `decline` | any | any | Add local routed-expert FFN ops as upstream. The head file has the weights; no callback. |
| `intercept` | `head_ghost` | any | Add the `seam_intercept_callback` node. The head file has no routed-expert weights for this layer. |
| `intercept` | `head_prefill_local` | prefill | Add local routed-expert FFN ops as upstream. The head file has full weights; no callback for this pass. |
| `intercept` | `head_prefill_local` | decode | Add the `seam_intercept_callback` node. Same layer as the prefill case, different graph. |
| `dynamic` (reserved) | any | any | Reserved in v0; treated as `intercept` when implemented. |

### Pass-specific graph construction (v0 requirement)

v0 uses **pass-specific graph construction** for `head_prefill_local`. Prefill and decode graphs are constructed separately because they differ in how `intercept`-mode layers are built:

- **Prefill graph** for a `head_prefill_local` file: `intercept`-mode layers build local routed-expert FFN nodes using the full weights present in the head file. No callback node. Shared-expert ops, if present, are built as upstream.
- **Decode graph** for the same file: `intercept`-mode layers build the Seam callback node. Local weights exist but are not used.

For a `head_ghost` file (no full weights for intercept layers), both prefill and decode graphs build the callback node — there's no local-compute option.

The Seam callback **never performs local routed-expert FFN compute**. It only dispatches via the Scheduler and writes the recombined output. This is the v0 requirement: the callback is single-purpose. The reason: if the local routed-expert FFN graph nodes are not added at build time, the callback would have to reimplement local FFN compute imperatively (allocating intermediate buffers, dispatching gate/up/down kernels against local weights, recombining), which is a significant amount of code that essentially duplicates the upstream FFN implementation. Building two graphs is cleaner.

llama.cpp's existing graph-build infrastructure constructs graphs per inference call, so building separate prefill and decode graphs is the natural path. The Builder (or runtime wrapper) tells the build function which pass type it's building for; the Seam's per-layer graph-construction decision uses that pass type to choose between local routed-expert FFN nodes and the callback. Shared-expert nodes are unaffected.

### Runtime decision (inside the callback)

When the callback fires, the build-time decision has already been made: this callback was added to the graph because the current pass needs dispatch. The callback's only decision is whether to proceed (every time, in v0) or abort with an error (only on validation failure).

The callback does NOT inspect pass type at runtime to decide between dispatch and local compute. That decision was already made at graph-build time and is reflected in graph structure. The callback's `SeamCallbackContext` carries pass type only for telemetry and for validation cross-checks; it does not gate behavior on it.

### Pass-type source of truth

Pass type (prefill vs decode) is supplied as an **explicit input** to the graph-build function by the llama.cpp inference loop or Speedwagon runtime wrapper. The build function uses it to choose graph structure; the resulting graph carries the decision implicitly.

The Seam MUST NOT infer pass type from `n_tokens` alone. Batching, chunked prefill, speculative decoding, and future multi-sequence execution can produce prefill or decode passes with arbitrary token counts; relying on `n_tokens > 1` as a prefill heuristic will break in those modes.

### Source of truth for layer modes

The **Builder's validated placement plan** is the only authoritative source for what mode each layer runs in. The Builder produces this plan from `swarm.yaml` at session start, expanding `placement.rules` to per-layer modes.

Head-file metadata such as `frankenfence.ghost_tensor_layers`, `frankenfence.declined_layers`, and `frankenfence.dense_layers` may be used as consistency checks during Seam initialization (the Builder cross-validates them against the placement plan), but they are not the runtime source of truth. In particular, `head_prefill_local` files have no ghost-tensor metadata at all — intercepted layers there have full weights — but the Seam still needs to know those layers are intercepted for decode-pass graph construction. The placement plan carries this information; the head file does not.

---

## 7. Activation handling

### Logical vs physical shape

`input_activation` has *logical* shape `[n_tokens, hidden_dim]` in the model's `activation_dtype` (typically `bf16` for v0). The physical layout — dimension order, stride pattern, contiguity — comes from the `ggml_tensor` metadata (`ne[]`, `nb[]`, `type`). The Seam must derive the physical layout from these fields rather than assuming a particular dimension order from the human notation.

This matters for two reasons. First, different architectures and backends may construct the activation tensor with different stride patterns. Second, future optimizations (e.g., a fused attention-then-FFN op) may produce activations in a transposed or sub-tensor layout. The Seam reads through ggml's tensor accessors; it does not hardcode pointer arithmetic against the logical shape.

### Memory layout for send (conditional zero-copy)

The Seam exposes the activation tensor's underlying bytes to the Scheduler/Dispatcher for serialization onto the REOP wire. v0 attempts a zero-copy fast path; whether it succeeds depends on the activation tensor satisfying all of the following preconditions:

- **CPU-resident.** The tensor's bytes are in main memory accessible without backend fetch. For v0's `pytorch_cpu` Expert Backend on the worker side, the activation flowing out of the Seam is already CPU-resident on the head Box.
- **Contiguous.** The tensor is contiguous in the layout the wire format expects — typically row-major with the inner dimension being `hidden_dim` and the outer dimension being `n_tokens`. Verified via `ggml_is_contiguous(tensor)` or equivalent.
- **REOP wire dtype.** The tensor's `type` matches the model's declared `activation_dtype` (which equals the REOP wire dtype). No on-the-fly dtype conversion.
- **Stable lifetime.** The tensor's data bytes remain valid until the Dispatcher has either copied the payload or completed any zero-copy send that references the activation memory. The synchronous Scheduler/Dispatcher call guarantees the graph executor will not proceed while the Seam is waiting, but the Dispatcher additionally owns the responsibility to ensure libzmq is no longer referencing the activation buffer before returning to the Seam. (libzmq's zero-copy send can queue messages internally; the Dispatcher manages this per the REOP byte protocol's zero-copy contract.) The Seam can rely on "valid through the callback's return," but the Dispatcher's implementation of zero-copy must align with this.

If all preconditions hold, the Seam constructs an `ActivationView` (a read-only borrowed view: pointer + length + dtype + logical shape) and hands it to the Scheduler. The Dispatcher's ZeroMQ send accepts the view's pointer + length and serializes the wire frame directly from the activation tensor's memory. No allocation, no copy.

If any precondition fails, v0 either:
- **Materializes a contiguous CPU staging buffer** of the activation, conforming to wire format, and hands a view of that buffer to the Scheduler. The staging buffer is freed after the callback returns.
- **Fails fast** with a clear error if the build configuration disables fallback (e.g., a strict-performance build for benchmarking).

The strict-performance build option is for performance regression detection — it surfaces every place a zero-copy precondition has silently broken. Default builds prefer materialization fallback over hard failure for robustness.

**Zero-copy is an optimization, not a semantic requirement.** The REOP byte protocol specifies wire format and correctness; the Seam-side zero-copy attempt is the v0 fast path under the conditions above.

The token-canary test configuration (per v0 test plan #9) is required to satisfy the zero-copy preconditions, so the canary path exercises the zero-copy fast path end-to-end.

### Output tensor

The `output_tensor` is pre-allocated by the graph executor (per patch point 2, it was added at graph-construction time with the right shape and dtype). The Seam fills its data region. For CPU-resident output, this is a `memcpy` from the Scheduler's output buffer (or zero-copy if the Scheduler allocates directly into the output tensor's storage via the `output_buffer` parameter — see section 5). For backend-managed output (future GPU backends), the Seam uses the backend's upload API.

### Receive path

The receive path is:

- **Dispatcher → Scheduler → Seam.** The Dispatcher's ZeroMQ receive lands the recombined output bytes in a buffer. The Scheduler hands the buffer (or its content) to the Seam. The Seam copies (or moves, where ownership semantics allow) those bytes into the output tensor's data region.

There is one mandatory copy here in the general case because the ggml tensor's memory layout may differ from the wire buffer's layout (alignment, contiguity). In the special case where the Scheduler allocates the receive buffer directly into the output tensor's storage (zero-copy receive), the copy is elided — but this requires the wire format and the output tensor layout to agree byte-for-byte, which is the same condition as the send-side zero-copy preconditions.

In a profiling pass, the activation-send path should show zero allocations of activation-sized buffers when preconditions are met. The receive path will show one allocation per dispatch (the wire buffer) plus one copy to the output tensor in the general case, or zero allocations and zero copies in the fast case. Both costs are documented in the v0 test plan (#9).

---

## 8. Telemetry

The Seam publishes per-intercept telemetry to the Master Planner via the Scheduler's `publish_telemetry()` method. v0's Master Planner is a static no-op for placement decisions, but telemetry is still emitted for observability.

### Telemetry record contents

```cpp
struct TelemetryRecord {
    int layer_idx;
    int n_tokens;
    int n_assignments;
    int n_unique_experts_in_assignment;
    uint64_t intercept_start_ns;          // monotonic clock at intercept entry
    uint64_t intercept_end_ns;            // monotonic clock at intercept exit
    uint64_t dispatcher_request_id;       // matches REOP header request_id
    int retry_count;                       // 0 if first attempt succeeded
    bool success;                          // false on fatal failure
    std::string failure_reason;            // empty on success
};
```

### Telemetry ownership

The fields in `TelemetryRecord` are owned by different components and combined by the Seam before calling `publish_telemetry`:

- **Seam-owned fields** (computed during the callback's execution):
  - `layer_idx`, `n_tokens`, `n_assignments`, `n_unique_experts_in_assignment`: derived from the callback's inputs.
  - `intercept_start_ns`, `intercept_end_ns`: clocks captured at callback entry and exit.

- **Scheduler-returned fields** (populated by `DispatchResult` from `dispatch_layer`):
  - `dispatcher_request_id`: assigned by the Scheduler when it issues the dispatch.
  - `retry_count`: incremented by the Scheduler on each retry.
  - `success`, `failure_reason`: from the Scheduler's view of the dispatch.

The Seam constructs the `TelemetryRecord` by combining its own fields with the `DispatchResult` returned from `dispatch_layer`, then passes the assembled record to `publish_telemetry`. The Seam does not invent request_ids; the Scheduler is the source of truth for them.

### Telemetry timing

The Seam captures `intercept_start_ns` at callback entry (just after the executor has materialized inputs) and `intercept_end_ns` just before returning from the callback. The interval covers Scheduler call + Dispatcher round-trip + output write — i.e., the full latency the compute graph paid for the intercept. It does not isolate Dispatcher's network time from Scheduler's overhead; that decomposition lives in Dispatcher-side telemetry (a separate stream, defined in the REOP spec's diagnostic mode).

### When telemetry is NOT published

If the Seam aborts very early (e.g., layer_idx out of range, validation failure before the Scheduler call), telemetry MAY be skipped or published with `success: false` and a `failure_reason` describing the early abort. The Scheduler-returned fields will be zero/empty in this case. Over-publishing failures is fine and informative; under-publishing is acceptable for abort-before-dispatch cases.

---

## 9. Build-time considerations

The Seam patches are gated by the same `LLAMA_SPEEDWAGON` build flag as the ghost tensor patch. With the flag off:

- The compute graph proceeds as upstream — no routing-as-separately-callable refactor, no intercept check, no Scheduler calls.
- The intercept check from patch point 2 compiles to nothing (the entire `if` block is `#ifdef`'d out).
- The Seam, Scheduler, and Dispatcher classes don't compile; the linker doesn't see them.

With the flag on:

- All four patch points are active.
- The Scheduler is constructed during session initialization, after model load and after the Builder has produced the validated placement plan (one per model instance).
- The Dispatcher is constructed by the Scheduler (one per Swarm, holding REOP sockets per worker Node).

The flag is a single source of truth for "is this a Speedwagon build" across the ghost tensor patch, the Seam, and any downstream patches.

### Dependencies introduced by the Seam

The Seam (specifically the Dispatcher it transitively depends on) brings:

- **ZeroMQ** (`libzmq` + `cppzmq` headers) — for REOP sockets. Linked into ff_llama.cpp; not used by stock builds.
- Possibly **a C++17 or C++20 baseline** if the Seam uses modern type idioms (e.g., `std::span`, `std::optional`). Upstream llama.cpp targets C++17 currently; if newer features are needed, the build flag also bumps the C++ standard for the affected files.

No Python or other runtime dependencies. The Seam, Scheduler, and Dispatcher are pure C++.

---

## 10. Testing requirements

The v0 test plan (#9) integrates these into the broader test suite. Seam-specific tests:

### Unit-level

1. **Per-layer dispatch decision for each mode.** Construct synthetic placement plans covering `dense`, `decline`, `intercept` (with `head_ghost` and with `head_prefill_local`), and confirm `get_layer_mode()` and the graph-construction decision return the expected outcome for each (layer mode, head kind, pass type) combination.
2. **Routing-as-separately-callable refactor.** For non-intercepted layers, confirm the compute graph produces token-for-token identical output to an upstream-only build on the same input. Tolerance: zero numerical drift (the routing computation is unchanged, only its accessibility was refactored).
3. **Assignment array construction.** Given synthetic `expert_indices` and `expert_weights` ggml tensors, confirm the Seam produces the correct SoA arrays in the expected order (ascending token_idx, then top-k rank).
4. **Validation failures.** Confirm the Seam asserts/errors on out-of-range `layer_idx`, mismatched activation/index/weight shapes, and wrong activation dtype.

### Integration-level

5. **Single-layer intercept round-trip.** Set up a Seam, Scheduler, and a mock Dispatcher that echoes activations back as output. Confirm the callback returns the correct shape and that the round-trip produces dimensionally correct output. Mock Dispatcher avoids needing a real REOP Receiver for this test.
6. **End-to-end intercept against a live worker.** With a real `ff-worker` running and one intercepted layer, confirm the callback returns correct output. Numerical correctness against a known-good reference is the responsibility of test #9 in the test plan (single-process oracle comparison).
7. **Patch point 3 ghost-deref assertion.** In a debug build, deliberately misconfigure the Seam to NOT intercept an `intercept`-mode layer, and confirm the ghost-deref assertion at graph-construction (or backend dispatch) fires with a clear error. (Negative test for the defense-in-depth check.)
8. **Pass-specific graph structure for `head_prefill_local`.** For a `head_prefill_local` file with an `intercept`-mode layer:
   - Build a prefill graph and confirm the layer contains local routed-expert FFN nodes and no callback node.
   - Build a decode graph for the same model+layer and confirm the layer contains the callback node and no local routed-expert FFN nodes.
   - Confirm both graphs produce numerically correct output (via single-process oracle in the broader test plan).
9. **Pass-specific graph structure for `head_ghost`.** For a `head_ghost` file with an `intercept`-mode layer:
   - Build a prefill graph and confirm the layer contains the callback node and no local routed-expert FFN nodes (the head file has no routed-expert weights for this layer).
   - Build a decode graph and confirm the same: callback node, no local routed-expert FFN nodes.
10. **Defensive callback abort on wrong-pass invocation.** Manually construct a graph where the callback is incorrectly added for a (`head_prefill_local`, prefill, intercept) layer, then execute it. Confirm the callback aborts with a clear error rather than dispatching. (Negative test for the cross-check in callback step 2.)

### Performance

11. **Per-intercept overhead.** Measure callback overhead with a mock Dispatcher that returns immediately. Target: the Seam-side overhead (input validation + size-bound validation + assignment array construction + Scheduler call boilerplate) is below ~50 µs for typical workloads. Numbers verified during bringup, not enforced as a hard limit.
12. **Telemetry overhead.** Measure publish_telemetry cost. Target: below ~5 µs per call. Same caveat about hard limits.

---

## 11. Open questions for implementation

- **Exact source-file locations of routing fusion and per-expert FFN dispatch.** The code agent will find these by searching for `ggml_mul_mat_id`, `ffn_*_exps`, `topk`, and architecture-specific MoE build functions (e.g., `build_qwen3_moe()`, `build_mixtral()`). The patch points specified here are described by behavior; the agent maps them to source.
- **Per-architecture build-function variations.** llama.cpp has separate `build_*()` functions per model architecture, each constructing its own compute graph. The Seam patch points appear in each MoE-supporting architecture's build function. The agent should patch all relevant ones, with the same conceptual transformation applied to each.
- **Memory ownership of the output buffer.** Section 5's `ActivationBuffer & output_buffer` could be owned by the Seam (allocate then pass for fill) or owned by the Scheduler (return a buffer the Seam moves bytes from). The exact ownership convention is implementation-defined as long as the contract "Seam writes into the graph's output tensor, no leaks" is met.
- **Threading model when ff_llama.cpp gains multi-threaded inference.** v0 is single-threaded through the Seam, but llama.cpp's broader codebase has parallel batch processing. If multi-batch inference reaches the Seam, the Scheduler needs an internal request queue and the Dispatcher needs multi-request socket multiplexing. This is reserved for v1+. Partially narrowed since draft 4: the Dispatcher-side multi-request socket multiplexing is now specified (reo-p v0v8, Stage A — per-request deadlines, late-response discard by `request_id`, duplicate first-wins). The Seam-internal locking discipline and Scheduler queueing remain open.
- **Backend-resident activations.** When the model is partially on GPU (via offload), input activations to the Seam may be GPU-resident. The Seam currently assumes CPU-resident activations (because v0's only Expert Backend is `pytorch_cpu`). A future GPU Expert Backend would let activations stay on GPU and avoid the fetch-back; that requires a different Seam-Dispatcher contract.
- **Interaction with KV cache.** The Seam intercept is on the FFN portion of a layer; the attention portion (with its KV cache reads/writes) is unchanged and runs locally on the head Box. This is correct for v0 but worth flagging because future "attention also intercepted" designs would require a separate set of patch points.
- **Compile-time vs runtime architecture dispatch.** llama.cpp's per-architecture build functions are selected at runtime based on the loaded model. The Seam patches need to apply to each. An alternative would be a single graph-rewrite pass that detects MoE patterns post-construction; this is more invasive and reserved for later versions.

---

## 12. Quick reference

**The Seam intercepts the routed-expert FFN compute step on intercepted layers.** At graph-construction time it inserts a callback node in place of local routed-expert FFN ops; at graph-execution time the callback dispatches activations + routing decisions to remote Receivers via REOP and writes the recombined output back into the graph. Shared-expert ops, if present in the architecture, remain local and unchanged.

**Execution model:** the Seam is *not* a graph-construction-time function that reads tensor values. It is a runtime callback (or ggml custom op) registered as a graph node. Its inputs are materialized by prior graph nodes; the callback executes when the graph executor reaches it.

**Four patch points:**
1. Expose routing outputs (`expert_indices`, `expert_weights`) as named graph tensors.
2. Insert the Seam callback node on intercepted layers at graph-construction time; build local routed-expert FFN nodes for non-intercepted layers. Shared-expert nodes built in both cases.
3. Defense-in-depth assertions against ghost-tensor consumption at graph construction AND backend dispatch.
4. Initialize Seam state from the Builder's validated placement plan (not from head-file metadata).

**Single entry point:** `seam_intercept_callback(ctx, input_activation, expert_indices, expert_weights, output_tensor)`. Runs at graph-execution time; synchronous; fills the pre-allocated output tensor. The callback never performs local routed-expert FFN compute — it only dispatches.

**Per-layer mode source of truth:** the Builder's validated placement plan. Head-file metadata may be used for consistency checks but is not the runtime source.

**Pass-type (prefill vs decode; multi-token/MTP decode is a decode pass) source of truth:** an explicit input to the graph-build function. The Seam MUST NOT infer pass type from `n_tokens` alone, and nothing the Seam emits carries pass type — the wire is pass-agnostic (reo-p v0v8).

**Pass-specific graph construction (v0 requirement):** prefill and decode graphs are built separately. For `head_prefill_local`, prefill graphs build local routed-expert FFN nodes for intercept layers and decode graphs build the callback node. For `head_ghost`, both pass types build the callback node. Shared-expert nodes built in all cases.

**Per-layer dispatch outcomes (graph-build time):**
- `dense` → no MoE path (any pass type).
- `decline` → local routed-expert FFN nodes (any pass type).
- `intercept` + `head_ghost` → callback node (any pass type).
- `intercept` + `head_prefill_local` + prefill → local routed-expert FFN nodes.
- `intercept` + `head_prefill_local` + decode → callback node.

**Pre-dispatch validation (Seam-side):** before calling the Scheduler, the Seam validates `n_tokens ≤ max_tokens_per_request`, `n_assignments ≤ max_assignments_per_request`, overflow-safe `n_tokens × router_top_k`, and `hidden_dim` matches model metadata.

**Blocking-safe execution context:** the callback performs network/IPC dispatch. It must run in a host context safe for blocking — not inside a backend kernel thread, GPU command queue callback, or internal ggml worker. If no safe blocking-callback site exists, the implementation uses a split-execution strategy instead.

**Activation handling:** zero-copy view on the send side when preconditions are met (CPU-resident, contiguous, REOP wire dtype, stable lifetime — where "stable" means valid until libzmq is done with the buffer); otherwise materialize a staging buffer or fail fast (build-configurable). Receive side: one mandatory copy unless wire/output layouts align. Backend materialization includes synchronization.

**Shared expert composition:** Seam substitutes only the routed-expert output. The shared-expert branch remains local and is combined with the Seam-returned output at the same graph location upstream would have used. No double-add, no omission.

**Telemetry ownership:** Seam owns layer/timing fields; Scheduler returns request_id, retry_count, success, failure_reason in `DispatchResult`. The Seam combines both into a `TelemetryRecord` and calls `Scheduler::publish_telemetry`.

**Build flag:** `LLAMA_SPEEDWAGON`. With flag off, all four patch points compile out and ff_llama.cpp builds as stock llama.cpp.

**Dependencies introduced:** ZeroMQ (via the Dispatcher). No Python, no other languages, no new ggml modifications.

**Out of scope for the Seam:** weight loading (ghost tensor patch), wire format (REOP byte protocol), expert compute (Expert Backend contract), placement decisions (Master Planner), socket management (Dispatcher).

---

*End of seam patch points spec. The Seam is the compute-graph integration point — at graph-build time it inserts a runtime callback node in place of local routed-expert FFN compute on intercepted layers (per pass type and head kind); at execution time the callback dispatches via the Scheduler and writes the recombined result back into the graph. The callback never performs local compute. Four patch points, one runtime callback, one Scheduler interface. Clean separation between graph-level (Seam) and wire-level (Dispatcher) concerns.*
