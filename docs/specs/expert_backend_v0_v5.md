# Expert Backend Interface Contract (v0, draft 5)

**Status:** Draft. Companion document to v0spec-5v12.
**Changes from draft 2:** cleanup pass for ff-split output file naming — `model-head.gguf` and `model-layer-N-expert-M.{quant}.gguf` updated to `.gguf_ff` (deliverable item 10). No semantic changes.
**Scope:** Defines the interface that every Expert Backend implementation must satisfy. v0 ships one Backend (`pytorch_cpu`); the contract is designed so future Backends (CUDA, ROCm, MLX, Vulkan, AMX, hand-rolled AVX-512, C ports) drop into the same Lane Runner machinery without changes to the Receiver.


**Changes from draft 3:**
- Rename ripple (REOP throughout).
- **Pass-blindness made explicit and normative** in the `compute()` contract: no pass inference from batch size; shape-based kernel selection permitted.
- Concurrency forward notes aligned with reo-p v0v8 Stage A/B (buffer pools, worker-pool threading shape).
- Companion cites bumped.

**Changes from draft 4 (2026-07-15 — todo-2-20 merge, SI-024/SI-029 + SI-014/SI-031):**
- **This document now owns the activation registry** ({silu, gelu, relu, relu_sqr, swiglu_oai}) with per-token semantics: `swiglu_oai` defined as a gated-pair op with the exact b9867 equation (incl. the `(u+1)` branch; α/limit hardcoded engine-side), `relu_sqr` structurally ungated with the explicit `relu2` mapping, `relu` admitted (SI-014). Citing documents (ff-split, swarm.yaml, describe) inherit the vocabulary.
- **Per-layer topology contract:** layout derived from shards, pinned operation ordering, the allowed combination matrix (fail at startup, never compute time), clamp-mode execution rule, startup/describe agreement requirement, REOP no-drift statement + byte-regression obligation. `compute()` signature unchanged.
- **Ownership-vs-residency scope note** (SI-031): the all-resident and `loaded_experts` contracts are explicitly v0-scoped; a future bounded tier requires new explicit semantics and may never fake residency.
- Companion cites: ff-split v0v9, describe v0v6.
---

## 1. What an Expert Backend is

An Expert Backend is a class (in v0, a Python class; later, possibly a C extension exposed through Python ctypes, or a fully native binding) that knows how to:

1. Load a specific subset of expert weight shards into a specific memory tier on a specific execution resource.
2. Compute the weighted expert FFN output for a batch of activations against its loaded expert subset.
3. Report its readiness and what it holds.

That's it. No networking, no placement decisions, no cross-Backend coordination. The Receiver owns those concerns. The Backend's job is "given activations and routing, return expert output."

A **Lane Runner** is one *instance* of one Expert Backend, bound at startup to:
- A specific Expert Backend class
- A specific set of expert weights (per the placement plan)
- A specific memory tier (CPU RAM for `pytorch_cpu`, VRAM for a future CUDA Backend, etc.)

The Lane Runner is the runtime entity. The Expert Backend is the class. There's a 1:1 relationship in v0 (one Backend instance per Lane Runner). The terms are sometimes used interchangeably in casual prose, but precisely: a Lane Runner *has* one Expert Backend instance.

---

## 2. The interface

The v0 interface is described in Python because v0's only Backend is `pytorch_cpu` and writing the contract in Python makes it concrete. The conceptual contract — what methods exist, what they receive, what they return, what invariants hold — is language-agnostic. A future C++ Backend exposed through ctypes implements the same contract through its C ABI.

```python
class ExpertBackend:
    """Abstract base for expert FFN compute on a specific hardware target."""

    # ---- Lifecycle ----

    def __init__(self, config: BackendConfig) -> None:
        """Construct the Backend instance. Does not load weights yet.

        config contains:
            - expert_shard_root: filesystem path where shards live
            - expert_assignment: list of (layer_idx, expert_id) tuples this
              Lane Runner is responsible for
            - model_metadata: hidden_dim, intermediate_dim, activation_dtype,
              activation_fn (an activation-registry token; see "The activation
              registry" below), per-layer ffn_layout, quant scheme, etc.
              (derived from model-head.gguf_ff's metadata header by the Receiver
              and passed in; the Backend does not parse GGUF itself)
            - resource_hints: optional Backend-specific hints
              (thread count, NUMA node, CUDA device id, etc.)
        """

    def load(self) -> None:
        """Load the assigned expert weights into memory.

        Called once at Lane Runner startup, before any compute requests.
        Synchronous; may take seconds or minutes for large weight subsets.
        On failure, raises BackendLoadError with a message identifying
        which shard failed and why. The Receiver propagates this as a
        fatal startup error.

        After load() returns successfully:
          - All assigned weights are resident in this Backend's memory tier
          - ready() returns True
          - describe() returns full inventory
          - compute() may be called
        """

    def ready(self) -> bool:
        """Return True if load() completed successfully and compute() is callable.

        Used by the Receiver during startup handshake and by the `describe`
        REOP handler to report readiness to the Builder.
        """

    def shutdown(self) -> None:
        """Release all held resources and unload weights.

        Called when the Lane Runner is shutting down. Backend should free
        memory, close file handles, release GPU contexts, etc. After
        shutdown(), ready() must return False and compute() must not be called.
        """

    # ---- Description ----

    def describe(self) -> BackendDescription:
        """Return a static description of this Backend instance.

        Includes:
            - backend_kind: e.g. "pytorch_cpu", "cuda_fp16", "mlx_unified"
            - activation_dtype: the dtype this Backend accepts for activation
              inputs and produces for outputs (e.g. "bf16", "fp16", "fp32")
            - supported_quant_schemes: list of REOP quant scheme tags this
              Backend can handle on the wire (v0: ["none"])
            - loaded_experts: list of (layer_idx, expert_id) actually resident
              (matches expert_assignment unless load() partial-failed)
            - memory_footprint_bytes: approximate bytes held in this Backend's
              memory tier (for telemetry, not exact)

        Called by the Receiver during `describe` REOP responses. Cheap; may
        be called many times. Does not consult external state.
        """

    # ---- Hot path ----

    def compute(
        self,
        activation: ActivationTensor,
        expert_indices: IndicesTensor,
        expert_weights: WeightsTensor,
        layer_idx: int,
        out: OutputTensor,
    ) -> None:
        """Compute the weighted expert FFN output for the given input,
        writing into the Receiver-provided output buffer.

        Inputs (all zero-copy views into REOP frame memory where possible):
            activation:      shape [n_tokens, hidden_dim], dtype matches
                             self.describe().activation_dtype
            expert_indices:  shape [n_tokens, k_subset], dtype int32 (or
                             smaller per REOP header); each row lists the
                             expert IDs to evaluate for that token, drawn
                             from this Backend's loaded_experts set
            expert_weights:  shape [n_tokens, k_subset], dtype fp32; routing
                             weights from the gate, already-normalized
                             per the Inference Engine's routing math
            layer_idx:       scalar; the model layer this op is for
            out:             shape [n_tokens, hidden_dim], dtype matches
                             self.describe().activation_dtype.
                             Pre-allocated by the Receiver. The Backend
                             writes its result into this buffer in place.
                             Initial contents are undefined; the Backend
                             must not read from out before writing.

        Returns: None. The result is written into `out`.

        The output is the weighted sum over this Backend's expert subset:
            out[t] = sum_e expert_weights[t, e] * FFN_expert(activation[t])
        for each token t and each (e in expert_indices[t]).

        Contract:
            - **The Backend must not allocate the output tensor.** The
              Receiver owns the output buffer's lifetime; it is typically
              mapped directly to the outbound REOP response frame to
              avoid a copy on send. Allocating a fresh tensor per call
              breaks the zero-copy mandate and causes GC pressure that
              spikes latency unpredictably.
            - **The Backend should aim for vectorized execution.** Iterating
              token-by-token in a Python loop defeats the point of using
              a tensor library and will make the directional canary run
              orders of magnitude slower than necessary. Group activations
              by expert_id (boolean mask or advanced indexing) and do one
              matrix multiplication per active expert.
            - Reentrant-safe at the Lane Runner level — the Receiver may
              serialize calls to a single Lane Runner, but the Backend
              should not assume single-threaded execution forever (a future
              Receiver might parallelize across Lane Runners; v0 does not,
              but the Backend should not break on it).
            - Internal scratch allocations are allowed but should be
              pooled or reused across calls where practical. Steady-state
              should approach zero allocations per call.
            - May not block on network I/O. May not call into REOP. May
              not log to the telemetry channel.
            - Must complete or raise within the Receiver's REOP timeout
              budget. If a compute call is going to take longer than that,
              raise BackendTimeoutError early so the Receiver can return a
              proper REOP error instead of letting the Dispatcher's
              timeout fire.
        """
```

### The activation registry (vocabulary owner)

This contract **owns the activation token vocabulary** for the entire spec set (doc-owner ruling 2026-07-15; SI-014/SI-024). ff-split, swarm.yaml, and the describe schema cite this registry rather than maintaining their own lists — a token is inseparable from its equation, and the equations live here. The v0 registry:

| Token | Kind | Semantics |
|---|---|---|
| `silu` | unary | `x · σ(x)`; gated: `silu(gate) · up`. |
| `gelu` | unary | standard GELU; gated: `gelu(gate) · up`. |
| `relu` | unary | `max(x, 0)`; gated: `relu(gate) · up` (SI-014). |
| `relu_sqr` | unary, **structurally ungated** | `relu(x)²`, applied to the up projection; b9867 aborts if a gate is supplied, so this token implies `ffn_layout=ungated`. Canonical token pinned as `relu_sqr` (matches the engine's `LLM_FFN_RELU_SQR`); the HF source spelling `relu2` maps to it **explicitly** at conversion/split time. |
| `swiglu_oai` | **gated-pair op** (not expressible as a unary activation) | exact b9867 form: `g = min(gate, limit)`; `u = clamp(up, −limit, +limit)`; `hidden = [g / (1 + e^{−α·g})] · (u + 1)` — note the shifted `(u+1)` branch. `α = 1.702`, `limit = 7.0`, **hardcoded engine-side** — no shard key exists or is permitted for them. |

Adding a token to this table is a draft bump of this document; citing documents inherit it without their own edits.

### Per-layer topology contract (SI-029)

`compute()`'s signature is unchanged, but its correctness contract is now explicitly **per-layer**:

- **Layout.** Each layer has an `ffn_layout ∈ {gated_separate, gated_fused, ungated}` (vocabulary owner: ff-split v0v9 §3.2.2), derived from the shard inventory the Backend actually loaded — never assumed. For `gated_fused`, the single `ffn_gate_up` weight computes one matmul whose f32 output splits into gate (first `I` columns) and up (second `I`) views.
- **Sidecar inventory.** Per-component biases (separate-gated) and per-component scales (separate/ungated) apply when present in the shards.
- **Operation ordering (pinned; the mirror must match the engine's graph exactly):** projection matmul → projection scale → projection bias → activation/gating → down matmul → down scale → down bias → routing weight.
- **Combination matrix (unsupported combinations FAIL at load/startup, never at compute time):** `relu_sqr` → `ungated` only; `swiglu_oai` → `gated_separate` only (v0); clamp keys (ff-split v0v9 §3.2.2, deferred axis) → `silu` + `gated_separate` only; fused sidecars → forbidden; `silu`/`gelu`/`relu` → `gated_separate` as today.
- **Clamp semantics (when the deferred clamp axis activates):** in both modes `up ← clamp(up, −limit, +limit)` first; `raw_gate_upper` upper-clamps the raw gate then split-SwiGLUs; `activated_gate_upper` activates then upper-clamps then multiplies. Workers execute the shard's explicit `swiglu_clamp_mode` key; they never re-derive it.
- **Startup/describe agreement (fatal):** the layout, activation, and sidecar inventory the Backend derives from its shards MUST agree with what the Receiver reports in `describe` (per-lane effective `ffn_layout`, describe v0v6 §4) and with the declared model map. Disagreement means the artifacts on disk are not the session's model — fail at startup, with the layer and both values named.
- **REOP no-drift:** none of this touches the wire. reo-p v0v8 carries activations, assignments, and routing weights — no FFN topology — and gains no field. The implementing todo carries a byte-regression test proving frame equality across all layout axes.

**Pass-blindness (normative).** `compute()` semantics are identical for prefill, decode, and multi-token decode; the batch dimension carries no pass-type information (reo-p v0v8, "Pass-type agnosticism"). A Backend MUST NOT branch on batch size to infer workload type. Batch-size-dependent *kernel selection* for performance (e.g., different GEMM paths for tall vs. single-row activations) is fine — that is shape dispatch, not pass inference; the numerical contract must be unchanged either way. This was already true by construction (the contract is a pure function of its inputs); it is now load-bearing on purpose.

### Output buffer ownership

The Receiver owns the output buffer's allocation and lifetime. The Backend writes into a buffer it didn't allocate and doesn't free. This is essential for v0's zero-copy mandate:

- The Receiver allocates an output buffer (typically one per Lane Runner, reused across compute calls, sized for the maximum expected `n_tokens`).
- For network responses, the Receiver maps the output buffer to the outbound REOP response frame so the Backend writes directly into what will become wire bytes. No copy on send.
- For same-Box dispatch via `ipc://`, the same buffer-reuse pattern applies; ZMQ's IPC transport efficiently shares memory pages.

A Backend that allocates its own output tensor and returns it (as the v1 draft did) creates a fresh memory block per call. Across a 60-layer model generating 1,000 tokens, that's 60,000 distinct allocations per Lane Runner, each becoming GC garbage almost immediately. The Python garbage collector chokes. Latency spikes randomly. The directional canary becomes useless because the latency floor moves around between runs.

The `out: OutputTensor` parameter codifies this. The Backend writes; the Receiver owns. No exceptions.

### Tensor types

`ActivationTensor`, `IndicesTensor`, `WeightsTensor`, and `OutputTensor` are stand-ins for whatever tensor representation the Backend chooses internally. The Receiver hands the Backend zero-copy views into the inbound REOP frame's buffer (see the REOP byte spec for the zero-copy patterns). For `pytorch_cpu` these become `torch.Tensor` objects constructed via `torch.frombuffer`. For a future C Backend they would be raw `void*` pointers plus shape descriptors.

The Backend may *internally* convert these to its native representation (e.g., move to GPU memory, decode quantized weights into a working buffer), but the inputs and outputs at the interface boundary are described by the Backend's `describe()` payload — specifically `activation_dtype` and the shape contract above.

### `BackendConfig`

Construction-time configuration. Exact fields depend on the Backend kind but always include:

- `expert_shard_root: str` — filesystem path where `model-layer-N-expert-M.{quant}.gguf_ff` shards live
- `expert_assignment: List[Tuple[int, int]]` — the `(layer_idx, expert_id)` tuples this instance must hold
- `model_metadata: ModelMetadata` — shape and architecture info. Derived by the Receiver from `model-head.gguf_ff`'s metadata header and shared at construction. The Backend does not parse GGUF itself.
- `resource_hints: dict` — Backend-specific. For `pytorch_cpu`: `{"num_threads": int}`. For future CUDA: `{"device_id": int}`. For future MLX: `{}` (unified memory; nothing to hint). The Receiver passes whatever the user specified at `ff-worker` startup.

### `ModelMetadata`

The shape and architecture info every Backend needs. Derived from `model-head.gguf_ff`'s GGUF metadata header by the Receiver and passed to each Backend at construction. Fields:

- `hidden_size: int` — model's hidden dimension (e.g. 4096 for many models). The width of activations and outputs.
- `ffn_intermediate_size: int` — width of the expert's up/gate projections (e.g. 14336). The intermediate dimension inside one expert's FFN.
- `activation_fn: str` — name of the activation function. v0 ships `"silu"` and `"gelu"`. SwiGLU is a function family using SiLU as its activation; the gate/up/down structure is the standard MoE expert FFN.
- `activation_dtype: torch.dtype` — the dtype this Backend instance should use for activations and outputs at the interface boundary. Almost always `torch.bfloat16` or `torch.float16`; matches what crosses the wire in REOP.
- `quant_scheme: str` — the weight quantization scheme used in the expert shards. e.g. `"q4_k_m"`, `"q8_0"`, `"f16"`. This determines the shard filename suffix (`model-layer-N-expert-M.{quant}.gguf_ff`) and tells the Backend how to interpret the loaded tensors.
- `n_experts_per_layer: int` — total experts per MoE layer in the model (e.g. 256 for some MoE configurations). Used for validation; the Backend's `expert_assignment` IDs must all be in `[0, n_experts_per_layer)`.

These are universal across MoE layers in current GGUF models — layer hyperparameters don't vary per layer unless explicitly overridden in the GGUF header, which v0 does not support. If a future model has heterogeneous layer shapes, `ModelMetadata` will need per-layer overrides; v0 assumes uniform.

Passing these explicitly through `ModelMetadata` prevents the Backend from having to sniff tensor shapes dynamically (which would slow `load()` and add a failure mode when shapes look ambiguous).

### `BackendDescription`

Returned by `describe()`. Used by the Receiver to populate REOP `describe` responses. Should be cheap to produce (cached after `load()` completes).

### Errors

Three error types the Backend may raise:

- `BackendLoadError` — `load()` failed. The Lane Runner cannot serve compute requests. The Receiver should propagate this as a startup error and refuse to come online.
- `BackendComputeError` — `compute()` failed on a specific request. The Receiver returns this as a REOP `expert_compute` error response; the Dispatcher will retry once per its v0 policy, then panic.
- `BackendTimeoutError` — `compute()` detected it cannot finish in budget. Same handling as `BackendComputeError`.

The Backend should not raise generic exceptions for normal error conditions. Generic exceptions propagate as `BackendComputeError` with a wrapped message, but explicit types help the Receiver log and the Dispatcher decide.

---

## 3. The v0 Backend: `pytorch_cpu`

The reference implementation. Loads expert weights as `torch.Tensor` objects in CPU RAM, dispatches matmul via `torch.matmul`, uses the activation function specified in `model_metadata.activation_fn`.

### Concrete shape

```python
class PytorchCpuBackend(ExpertBackend):
    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.experts: Dict[Tuple[int, int], ExpertWeights] = {}
        self._ready = False
        torch.set_num_threads(config.resource_hints.get("num_threads", 1))

    def load(self) -> None:
        quant = self.config.model_metadata.quant_scheme  # e.g. "q4_k_m"
        for (layer_idx, expert_id) in self.config.expert_assignment:
            shard_path = (
                f"{self.config.expert_shard_root}/"
                f"model-layer-{layer_idx}-expert-{expert_id}.{quant}.gguf_ff"
            )
            tensors = read_shard(shard_path)
            dtype = self.config.model_metadata.activation_dtype  # e.g. torch.bfloat16
            self.experts[(layer_idx, expert_id)] = ExpertWeights(
                gate=tensors["ffn_gate"].to(dtype),
                up=tensors["ffn_up"].to(dtype),
                down=tensors["ffn_down"].to(dtype),
            )
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    def describe(self) -> BackendDescription:
        return BackendDescription(
            backend_kind="pytorch_cpu",
            activation_dtype=str(self.config.model_metadata.activation_dtype),
            supported_quant_schemes=["none"],  # wire quant; v0 ships uncompressed
            loaded_experts=list(self.experts.keys()),
            memory_footprint_bytes=self._compute_footprint(),
        )

    def compute(self, activation, expert_indices, expert_weights, layer_idx, out):
        # activation:      [n_tokens, hidden_dim]
        # expert_indices:  [n_tokens, k_subset]   (which experts each token wants)
        # expert_weights:  [n_tokens, k_subset]   (routing weights)
        # out:             [n_tokens, hidden_dim] (Receiver-allocated, write in place)
        out.zero_()  # clear the Receiver's buffer; we accumulate into it

        # Vectorize: for each expert this Backend holds, find all (token, slot)
        # pairs that route to it, gather those activations into a contiguous
        # batch, run one FFN over the batch, scatter weighted results into out.
        for (layer_eid, expert_id), ew in self.experts.items():
            if layer_eid != layer_idx:
                continue

            # Boolean mask: True where this token's routing slot is expert_id.
            # Shape: [n_tokens, k_subset]
            mask = (expert_indices == expert_id)
            if not mask.any():
                continue

            # token_idx[i] = which token, slot_idx[i] = which slot within that token
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue

            # Gather activations for those tokens. Each gathered row is one
            # activation; multiple gathered rows may share the same token if
            # that token routes to this expert in multiple slots (rare but
            # possible with overlapping top-k).
            batch_act = activation.index_select(0, token_idx)  # [N, hidden_dim]
            batch_w = expert_weights[token_idx, slot_idx]      # [N], fp32

            # Standard SwiGLU FFN, batched across the N rows.
            gate_out = batch_act @ ew.gate       # [N, intermediate_dim]
            up_out = batch_act @ ew.up           # [N, intermediate_dim]
            hidden = activation_fn(gate_out, self.config.model_metadata.activation_fn) * up_out
            expert_out = hidden @ ew.down        # [N, hidden_dim]

            # Apply the per-(token, slot) routing weight and scatter-add
            # into the output buffer at the corresponding token rows.
            weighted = expert_out * batch_w.to(expert_out.dtype).unsqueeze(1)
            out.index_add_(0, token_idx, weighted)
        # out is now populated; return None per contract.

    def shutdown(self) -> None:
        self.experts.clear()
        self._ready = False
```

### What this gets right vs the obvious-but-wrong version

The first draft of this file had a token-by-token Python loop:

```python
# DON'T DO THIS
output = torch.zeros_like(activation)   # fresh allocation per call
for t in range(n_tokens):
    for e in range(k_subset):
        # Python overhead per (token, slot); kills throughput
        ...
return output
```

Two traps:

1. **Output allocation per call.** `torch.zeros_like(activation)` produces a fresh tensor on every compute call. For a 60-layer model decoding 1,000 tokens, that's 60,000 allocations per Lane Runner. Python's GC chokes. Replaced by `out.zero_()` against the Receiver's pre-allocated buffer.

2. **Token-by-token Python loop.** Iterating in Python over individual rows turns matrix math into scalar dispatch with full interpreter overhead per (token, slot). Even on a "slow v0" baseline, this makes runs unusable. Replaced by per-expert batched matmul: gather all activations routing to expert E, run one FFN, scatter back.

The vectorized version is still not fast (Python-level outer loop over experts; per-expert matmul; no fused SwiGLU; no torch.compile), but it's correct, allocation-light, and runs in seconds rather than hours for a typical prompt. Future Backends will replace the outer loop with grouped GEMM kernels.

### Helper utilities

`read_shard(path)` is a shared utility (defined in the `ff-split` spec; consumed here) that parses a per-expert shard GGUF and returns a dict of named tensors. The Backend does not parse GGUF directly.

`activation_fn(x, kind)` dispatches on the model's activation function name from `ModelMetadata`. v0 ships SiLU and GELU; the function is a thin switch.

---

## 4. Invariants the Receiver relies on

**Ownership vs residency (v0 scope note — SI-031, filed 2026-07-15).** The post-`load()` all-resident invariant and the `loaded_experts` reporting contract below equate *ownership* with *residency*: a worker that owns an expert has it loaded. That equation is **v0-scoped**. A future bounded residency tier (e.g. a CPU-LRU cache that owns more experts than it keeps resident) contradicts both clauses as written and MUST NOT be implemented by quietly weakening them: it requires an explicit contract distinguishing ownership/servability, tier-residency, and diagnostics — and `loaded_experts` MUST NOT misreport a bounded cache as full residency. Reserved for the draft that introduces such a tier; no v0 behavior change.

The Receiver code is identical regardless of which Backend a Lane Runner is using. This works only because every Backend honors these invariants:

1. **`describe()` is stable.** After `load()` succeeds, `describe()` returns the same value every time it's called until `shutdown()`. The Receiver may cache it.
2. **`compute()` is functional.** Same `(activation, expert_indices, expert_weights, layer_idx)` produces the same output bytes (within fp arithmetic noise). The Receiver assumes determinism for the v0 token-canary correctness test.
3. **Expert assignment is fixed.** A Backend instance holds exactly the experts in its `expert_assignment` and never more, never less. The Receiver routes requests on this assumption.
4. **No side effects.** `compute()` does not write to disk, log, mutate global state, or affect any other Lane Runner. v0 telemetry is published by the C++ Scheduler; the Backend is not involved.
5. **No surprise failure modes.** `compute()` either returns a valid output or raises one of the three documented error types. It does not return garbage, return wrong shapes, or silently corrupt.

If a Backend violates any of these, the Receiver may behave undefined. v0 does not validate at runtime; future versions may add cheap assertions on output shapes.

---

## 5. What's deliberately out of scope

- **Async compute.** v0 Backends are synchronous. `compute()` is called and blocks until done. v1+ may add an async variant for Backends that benefit (CUDA stream-based, multi-GPU pipelined). The current contract permits synchronous-only.
- **Streaming output.** No partial results. `compute()` returns the full output tensor or raises.
- **Backend-to-Backend coordination.** Lane Runners are independent. If a future Backend wants to share state across instances (e.g., shared CUDA context across two CUDA Lane Runners on the same Box), that's a Backend-internal concern handled outside this interface.
- **Weight reloading or hot-swapping.** Once loaded, weights are fixed for the Backend's lifetime. To change them, shut down the Lane Runner and start a new one with a different assignment.
- **Self-test or self-diagnostic methods.** No `selftest()` in v0. The Receiver assumes `ready() == True` means working; if it's lying, find out in `compute()`.

---

## 6. How a future Backend implements the contract

Sketch for a hypothetical CUDA Backend:

```python
class CudaFp16Backend(ExpertBackend):
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f"cuda:{config.resource_hints['device_id']}")
        self.experts = {}
        self._ready = False
        # Pre-allocate a scratch buffer on GPU for staging activations and
        # the intermediate output; reused across compute calls.
        self._scratch_act = None
        self._scratch_out = None

    def load(self):
        quant = self.config.model_metadata.quant_scheme
        for (layer_idx, expert_id) in self.config.expert_assignment:
            shard_path = (
                f"{self.config.expert_shard_root}/"
                f"model-layer-{layer_idx}-expert-{expert_id}.{quant}.gguf_ff"
            )
            tensors = read_shard(shard_path)
            self.experts[(layer_idx, expert_id)] = ExpertWeights(
                gate=tensors["ffn_gate"].to(self.device, dtype=torch.float16),
                up=tensors["ffn_up"].to(self.device, dtype=torch.float16),
                down=tensors["ffn_down"].to(self.device, dtype=torch.float16),
            )
        self._ready = True

    def describe(self):
        return BackendDescription(
            backend_kind="cuda_fp16",
            activation_dtype="fp16",
            supported_quant_schemes=["none"],
            loaded_experts=list(self.experts.keys()),
            memory_footprint_bytes=self._compute_footprint(),
        )

    def compute(self, activation, expert_indices, expert_weights, layer_idx, out):
        # activation arrives as a CPU torch tensor (from REOP zero-copy);
        # stage to GPU into the reusable scratch buffer, compute on-device,
        # write back into the Receiver's out buffer (CPU memory).
        self._ensure_scratch(activation.shape)
        self._scratch_act.copy_(activation, non_blocking=True)
        self._scratch_out.zero_()
        # batched matmul over experts via grouped GEMM or similar...
        # writes results into self._scratch_out
        out.copy_(self._scratch_out, non_blocking=False)
        # No return value; out is populated.

    def shutdown(self):
        self.experts.clear()
        self._scratch_act = None
        self._scratch_out = None
        torch.cuda.empty_cache()
        self._ready = False
```

Same interface, different memory tier, different execution resource. The Receiver doesn't change. The Lane Runner doesn't change. The Backend handles being a CUDA Backend internally: staging buffers on GPU, copying activations in, copying results out into the Receiver's provided `out` buffer. The Receiver still owns `out`; the Backend just writes into it on the way back.

The lesson the contract enforces: Backends are interchangeable from the Receiver's perspective. Anything that breaks that property is a contract violation.

---

## 7. Open questions for implementation

- **Shard read utility interface.** The Backend calls `read_shard(path)` and gets back per-expert tensors as a name-keyed dict. The exact function signature and the dict keys (`"ffn_gate"`, `"ffn_up"`, `"ffn_down"`) are defined in the `ff-split` spec; this contract consumes that interface. Confirm key naming convention there.
- **Output buffer reuse policy at the Receiver.** The contract says the Receiver provides the buffer; what's the buffer's actual lifetime and reuse pattern? Single buffer per Lane Runner reused across calls is the obvious answer, but if the Receiver wants to map the buffer directly to outbound REOP frames, the buffer pool gets more complex. Defer to the REOP byte spec. Under reo-p v0v8 Migration Stage B this becomes a per-worker buffer pool; the GC-churn rationale for reuse survives, only the ownership multiplicity changes.
- **Thread-safety guarantees from the Receiver.** v0 serializes calls within a Lane Runner, but Backends should not assume single-threaded execution as a long-term invariant. v1+ may parallelize; the concrete shape is reo-p v0v8 Migration Stage B — a ROUTER-fronted Receiver with a worker pool. Within one worker, calls remain serialized; parallelism is across workers.
- **Whether `describe()` returns dynamic state.** Currently described as "stable after load." Should it ever report dynamic info like current memory pressure, recent compute latency? Probably yes in v1+; not in v0.
- **Async compute variant.** When v1+ adds an async path (CUDA stream-based, multi-GPU pipelined), how does it interact with PyTorch's stream model? Likely an `async_compute()` method returning a future, with the synchronous `compute()` as a wrapper. Defer (motivating transport context: reo-p v0v8, Stages A/B).
- **Quant-on-wire interaction with the Backend.** When REOP starts supporting quant-on-wire (Hadamard q4 first), the Backend needs to declare which schemes it can accept on the wire (`supported_quant_schemes`) and the Receiver dequantizes before handing the activation to `compute()` — or does the Backend dequantize? Defer to when REOP grows that capability.
