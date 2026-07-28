# REOP Byte Layout and Protocol Spec (v0, draft 8)

**Status:** Draft 8. Freeze candidate. Companion document to v0spec-5v11.
**Changes from draft 6:** cleanup pass for ff-split output file naming — one reference to `model-layer-N-expert-M.{quant}.gguf` in `weight_dtype_or_quant` description updated to `.gguf_ff` (deliverable item 10). No semantic changes.
**Scope:** Wire format for the Remote Expert Opinion Protocol (REOP; pronounce as in REO Speed Wagon), the protocol between the C++ Dispatcher (in the modified ff_llama.cpp binary) and the Python Receivers (in `ff-worker` processes). Defines the byte-level layout of every frame in every verb, the ZeroMQ socket patterns, the zero-copy implementation patterns on both sides, and the known traps that silently kill performance.

This document is the source of truth for what bytes flow over REOP. Implementations that disagree with this document are wrong.

Changes from draft 5:
- Receiver MUST reject negative `token_idx` and `expert_id` values explicitly, since v0's Python Receiver reads u32 wire values as `torch.int32`. A u32 value with the high bit set becomes a negative int32 and would slip past `(token_idx >= n_tokens).any()` checks (and into PyTorch's negative-indexing semantics). v0 token_idx and expert_id values MUST be < 2^31 so signed int32 interpretation is lossless.
- Response-copy claims softened to match reality: v0 performs one explicit `.tobytes()` materialization; PyZMQ/libzmq may additionally copy internally under default `send_multipart` semantics. v0 accepts this as part of the safe response-send policy. The test plan measures observed allocation profile rather than asserting "exactly one copy."
- Header table description for `header_size` no longer says "receiver uses to skip unknown trailing bytes" (which contradicted the v0-rejects-anything-but-40 rule); now says "future receivers may use to skip."
- `describe` request validation adds explicit zero-checks on dimensional fields, for symmetry with `preload`.
- Dispatcher validation of error frames must handle non-UTF-8 frame 1 without throwing a secondary exception.


**Changes from draft 7:**
- **Protocol renamed REPO -> REOP** (Remote Expert Opinion Protocol). REP collides with the ZeroMQ socket type; REPO reads as a git repository in this project's working vocabulary. Pronounce as in REO Speed Wagon. Wire-visible: the magic bytes are now ASCII "REOP" (pre-implementation, zero deployed peers). Header field renamed `reop_version` (name only). Document family filenames use hyphenated `reo-p_*`; prose uses REOP.
- **Pass-type agnosticism made normative** (new subsection under `expert_compute`): identical semantics for prefill, decode, and multi-token (MTP) decode; `n_tokens` annotations de-biased; batch-size provenance documented.
- **`request_id` uniqueness rule added** (normative): monotonic per session, retry deliberately reuses.
- **New section: concurrency model and transport migration path.** One intercept in flight is a Seam constraint; transport policy vs protocol invariants separated; Stage A (Dispatcher DEALER, wire-compatible) and Stage B (Receiver ROUTER + workers) recorded.
- Companion cites bumped; three open questions added.
---

## 1. Overview

REOP carries three verbs over three ZeroMQ socket pairs:

| Verb | Direction | ZMQ Pattern | Socket | Hot Path? |
|------|-----------|-------------|--------|-----------|
| `describe` | Dispatcher → Receiver | REQ/REP | management | No (startup only) |
| `expert_compute` | Dispatcher → Receiver | REQ/REP | reop | **Yes** |
| `preload` | Dispatcher → Receiver | PUSH/PULL | preload | No (no-op in v0) |

The Dispatcher opens corresponding REQ / REQ / PUSH sockets per Receiver. Each Receiver opens REP / REP / PULL on its three socket addresses declared in `swarm.yaml`.

Connections are persistent. Once `ff run` starts, sockets stay open for the entire session. ZMQ handles reconnect on transient failure; the Dispatcher's REQ timeout fires only when reconnect doesn't resolve the issue within budget.

Transport:
- Same-Box: `ipc://` (Unix domain sockets)
- Remote: `tcp://`

The wire format is byte-identical across transports.

---

## 2. Endianness, dtypes, alignment

- **Endianness: little-endian.** All multi-byte integer fields. Matches every platform Speedwagon currently targets (x86_64 Linux, ARM64 macOS). v0 does not validate against big-endian peers and will silently corrupt if one joins.
- **Packed structures, no padding.** Header structs are explicitly packed. Cross-language ABI requires every field at a known offset; compilers' default struct alignment would break this. C++ uses `#pragma pack(1)` or equivalent; Python uses `struct` format strings with explicit endianness and width.

### Floating point wire layout

The header declares the activation/output dtype; the payload is the exact bytes of that dtype's standard layout.

- **bf16:** 16-bit bfloat16, little-endian. The 16 bits contain sign (1 bit), exponent (8 bits, IEEE 754 binary32 exponent layout), and the high 7 bits of an IEEE 754 binary32 mantissa. Equivalent to truncating an IEEE 754 binary32 to its upper 16 bits. 2 bytes per element on the wire.
- **fp16:** IEEE 754 binary16, little-endian. Sign (1), exponent (5), mantissa (10). 2 bytes per element.
- **fp32:** IEEE 754 binary32, little-endian. 4 bytes per element.

The wire format does NOT depend on the producing or consuming framework's internal representation. A sender that stores bf16 differently must convert to this format before send; a receiver may store differently after parse but must read this format from the wire.

---

## 3. Common header

Every REOP message starts with a fixed 40-byte common header in frame 0. Verb-specific frames follow.

```
offset  size  field              type      description
------  ----  -----              ----      -----------
  0      4    magic              char[4]   ASCII "REOP" (0x52 0x45 0x4F 0x50)
  4      2    reop_version       u16       v0 ships with 1
  6      2    header_size        u16       40 in v0; future receivers may use to skip unknown trailing bytes
  8      2    verb               u16       1=describe, 2=expert_compute, 3=preload
 10      2    flags              u16       bit 0 = error (set on response only); other bits reserved
 12      2    wire_quant_scheme  u16       0=none (v0); reserved for future quant-on-wire
 14      2    activation_dtype   u16       0=bf16, 1=fp16, 2=fp32
 16      8    request_id         u64       opaque, Dispatcher-assigned; Receiver echoes
 24      4    layer_idx          u32       model layer; ignored for describe
 28      4    n_tokens           u32       batch dimension (>= 1 for any pass type; no pass-type semantics); 0 for describe/preload
 32      4    hidden_dim         u32       activation/output width; used for defensive validation
 36      4    n_assignments      u32       count of (token_idx, expert_id, weight) triples; 0 otherwise
```

Total: 40 bytes. All multi-byte fields are naturally aligned within the header.

### Magic

The 4-byte ASCII string "REOP" (`0x52 0x45 0x4F 0x50`). Not endian-symmetric, distinguishes from arbitrary binary noise on the wire, and is human-readable in hex dumps. Receivers MUST reject frames whose first 4 bytes are not exactly "REOP."

### header_size

The total size of the common header in bytes. v0 sets this to 40. Future receivers may use `header_size` to skip unknown trailing bytes from newer peers. **v0 receivers require `header_size == 40` and Frame 0 length == 40; anything else is rejected as a protocol error.** Forward-compatibility is provided by the mechanism, not by v0 receivers accepting it.

### Verb tag values

```
verb = 1: describe
verb = 2: expert_compute
verb = 3: preload
```

### wire_quant_scheme values

```
wire_quant_scheme = 0: none (uncompressed; v0 ships only this)
wire_quant_scheme = 1: reserved for hadamard_q4 (future)
wire_quant_scheme = 2: reserved for q8_0 (future)
```

The activation and output payloads use the dtype declared in `activation_dtype`. When `wire_quant_scheme != 0`, additional per-tensor scale metadata is layered on top — header format for that is post-v0.

`wire_quant_scheme` is distinct from the model's *weight* quantization (q4_k_m, q8_0 stored in shard files), which is communicated separately via `describe`'s body under `model_metadata.weight_dtype_or_quant`. Confusing them was a real risk in draft 1; the rename is deliberate.

### activation_dtype values

```
activation_dtype = 0: bf16  (2 bytes per element)
activation_dtype = 1: fp16  (2 bytes per element)
activation_dtype = 2: fp32  (4 bytes per element)
```

Both sides validate that the activation dtype in the header matches what `describe` reported for this Receiver. Mismatch is a protocol error.

### Output dtype rule

REOP v0 output dtype is exactly the request's `activation_dtype`. The Lane Runner / Expert Backend may accumulate internally in fp32 (and is encouraged to do so for numerical quality) but MUST cast to `activation_dtype` before returning. The output payload's element width is the same as the request's activation payload's.

No `output_dtype` field in the header. The semantic rule is sufficient and keeps the header lean.

---

## 4. Verb: `describe`

Used by the Builder at startup to verify each Receiver against `swarm.yaml`. Not on the hot path.

### Request

```
Frame 0: common header
    verb = 1
    n_tokens = 0
    n_assignments = 0
    layer_idx = 0
    hidden_dim = 0
    activation_dtype = 0 (unused; the request is asking)
    wire_quant_scheme = 0
```

Single frame. The Dispatcher is asking "who are you and what do you have?" No payload.

### Response

```
Frame 0: common header
    verb = 1
    request_id echoes request
    other dimensional fields zero / unused
    flags = 0 (or bit 0 set on error; rare for describe)

Frame 1: YAML-encoded body
    Single UTF-8 frame containing a YAML document
```

The body's schema is defined in the `describe` response schema document. Conceptually:

```yaml
worker_box_name: "the-reference-workstation"
model_identity: "Qwen3-30B-A3B@q4_k_m"

model_metadata:
  hidden_size: 4096
  ffn_intermediate_size: 14336
  activation_fn: "silu"
  activation_dtype: "bf16"             # what crosses the wire and what Backends compute in
  weight_dtype_or_quant: "q4_k_m"      # how expert shards are stored on disk
  n_routed_experts_per_layer: 128      # total experts per layer that are routable
  router_top_k: 8                      # top-k experts the router selects per token

lane_runners:
  - backend_kind: "pytorch_cpu"
    activation_dtype: "bf16"
    supported_wire_quant_schemes: ["none"]   # what this Backend accepts on the wire
    loaded_experts:
      - layer: 3
        expert_ids: [0, 1, 2, ..., 127]
      - layer: 4
        expert_ids: [0, 1, 2, ..., 127]
    memory_footprint_bytes: 12884901888

reop_version: 1
supported_reop_versions: [1]
```

YAML rather than packed binary because `describe` is low-frequency and human-readable error messages matter more than wire efficiency.

### `weight_dtype_or_quant` vs `activation_dtype`

These describe distinct things and v0 handles them with a specific policy:

- **`weight_dtype_or_quant`** describes how expert weights are stored on disk in the shard files (`model-layer-N-expert-M.{quant}.gguf_ff`). Values include `"bf16"`, `"fp16"`, `"q4_k_m"`, `"q8_0"`, etc. — the standard llama.cpp quant tags.
- **`activation_dtype`** describes what flows over REOP and what the Backend computes in. v0: always `"bf16"` (or whatever the model's native compute dtype is).

**v0 policy: dequantize at load time.** When the Lane Runner's Expert Backend loads a quantized shard (e.g., `q4_k_m`), it dequantizes the weights into `activation_dtype` tensors in memory and discards the quantized form. The Backend stores dequantized weights in `activation_dtype` and accepts/sends `activation_dtype` over REOP. It may promote internal matmul and accumulation to fp32 for numerical quality, but must cast the final output back to `activation_dtype` before returning. This is simple, every Backend implements it the same way, and the memory cost is paid once at startup. Quantized inference (computing directly on q4_k_m weights without intermediate dequantization) is a v1+ optimization.

The example uses `weight_dtype_or_quant: "q4_k_m"` because shards may be quantized on disk; the Backend dequantizes at load. If shards are stored at full precision (`bf16` or `fp16`), the field reports that.

---

## 5. Verb: `expert_compute`

The hot path. Sent on every intercepted MoE op.

### COO assignment encoding (SoA)

Routing decisions are sparse and variable per token. Token 0 might route to 2 experts on this Receiver, token 1 to 0 experts (skip entirely), token 2 to 1 expert, token 3 to 3 experts. A rectangular `[n_tokens, k_subset]` layout cannot represent this without padding/masks; padding wastes bandwidth and adds parser complexity for no win.

REOP v0 uses **COO encoding in Structure-of-Arrays (SoA) layout**: three parallel arrays of length `n_assignments`, one per field (`token_idx`, `expert_id`, `weight`). The Receiver iterates by position across the three arrays and accumulates into the output.

SoA over AoS because the Receiver is Python/PyTorch in v0. Three `torch.frombuffer` calls produce three tensors directly; no struct parsing, no NumPy structured dtype, no per-record Python loop. The Backend gets the three tensors and can vectorize across all assignments using torch indexing operations.

Tokens with zero local experts simply have no assignments in the arrays. If a Receiver would receive zero assignments for a given intercept, the Dispatcher MUST omit that Receiver from the dispatch entirely — sending an empty `expert_compute` is a protocol error.

### Assignment ordering

Within a single `expert_compute` request, assignments MUST be ordered:

1. Primary key: ascending `token_idx`.
2. Secondary key (within a single token): the Inference Engine's original top-k rank (ascending position in the router output for that token).

The Receiver MUST process assignments in frame order — that is, by ascending array index across the three arrays — to produce deterministic floating-point output. Reordering within the Receiver breaks the v0 token-canary correctness test because floating-point summation is non-associative.

The order is preserved across all three SoA arrays: `token_idx[i]`, `expert_id[i]`, and `weight[i]` are always the i-th assignment regardless of which array is read first.

### `request_id` scope

The `request_id` in the header is a u64 assigned once per intercepted MoE op by the C++ Scheduler. **The same `request_id` is used for all Receiver requests belonging to the same intercept** — if a single MoE op fans out to three Receivers, all three `expert_compute` requests carry the same `request_id`.

Response matching is by `(socket, request_id)` since the Dispatcher tracks outstanding requests per Receiver socket. Reuse across Receivers is valid and intentional.

**Uniqueness (normative).** The Dispatcher assigns `request_id` from a monotonically increasing u64 counter, one value per intercepted MoE op, never reused for a different intercept within a session. Sharing one `request_id` across the fan-out Receivers of a single intercept remains valid and intentional. A timeout-retry deliberately reuses the same `request_id` (it is the same intercept). Under v0's transport (one outstanding request per Receiver socket) this rule is trivially satisfied; it is stated normatively so that any future multiplexed transport inherits a sound identifier space without a wire change. "Opaque" means opaque *to the Receiver* -- it echoes the value and must not interpret it; it does not mean the Dispatcher may assign it carelessly.

This scope makes telemetry correlation across REOP and ff seam spec trivial: the C++ Scheduler publishes a telemetry event for the intercept with the same `request_id`, and downstream analysis can join REOP request/response logs with the telemetry stream.

### Request frames

```
Frame 0: common header (40 bytes)
    verb = 2
    request_id = Scheduler-assigned u64 (per intercept, shared across Receivers)
    layer_idx = the model layer
    activation_dtype = the dtype of the activation payload
    n_tokens = batch dimension ; >= 1 for any pass type (prefill, decode, or multi-token decode). n_tokens carries no pass-type semantics -- see "Pass-type agnosticism"
    hidden_dim = activation/output width (defensive, must match describe)
    n_assignments = count of assignments in frames 2-4

Frame 1: activation payload
    [n_tokens, hidden_dim] in row-major layout
    Element size = 2 bytes for bf16/fp16, 4 bytes for fp32
    Total bytes = n_tokens * hidden_dim * element_size

Frame 2: token indices
    u32[n_assignments] in little-endian, ordered per "Assignment ordering" above
    Total bytes = n_assignments * 4

Frame 3: expert IDs
    u32[n_assignments] in little-endian
    Total bytes = n_assignments * 4

Frame 4: routing weights
    fp32[n_assignments] in little-endian (IEEE 754 binary32)
    Total bytes = n_assignments * 4
```

Five frames total.

### Response frames

```
Frame 0: common header (40 bytes)
    verb = 2
    request_id echoes request
    layer_idx echoes request
    activation_dtype echoes request
    n_tokens echoes request
    hidden_dim echoes request
    n_assignments = 0 (output has no per-assignment dimension)
    flags: bit 0 = 1 if error, 0 if success

Frame 1 (success, flags bit 0 = 0): output payload
    [n_tokens, hidden_dim] in row-major layout
    Same element size as request's activation_dtype
    Total bytes = n_tokens * hidden_dim * element_size

Frame 1 (error, flags bit 0 = 1): error payload
    UTF-8 string: human-readable error message
    Total length <= 1024 bytes
```

The Receiver writes either the output frame or the error frame, never both. Frame 0's flags bit 0 tells the Dispatcher which.

### Receiver computation contract

The Receiver initializes the output buffer to zero, then iterates assignments in frame order:

```
for i in range(n_assignments):
    t = token_idx[i]
    e = expert_id[i]
    w = weight[i]
    out[t] += w * FFN(e, activation[t])
```

Output rows for tokens with no assignments remain zero (the Dispatcher recombines across all Receivers and the unhit tokens are filled by other Receivers' contributions or stay zero if no Receiver was assigned).

The Receiver MUST initialize the output buffer to zero before processing — see the Expert Backend contract for the `out.zero_()` requirement.

In practice, a vectorized Backend implementation groups assignments by `expert_id` (using boolean masks or `torch.unique`) and computes one batched matmul per expert rather than iterating per-assignment. The contract above describes the *result*, not the implementation; any implementation that produces the same accumulation in the same order is valid.

### Max-size and overflow guards

The Receiver MUST reject requests where:

- `n_tokens > max_tokens_per_request` (configurable; v0 default 8192)
- `n_assignments > max_assignments_per_request` (configurable; v0 default 65536)
- `n_tokens * hidden_dim * element_size` overflows `size_t` / `u64`
- `n_assignments * 4` overflows `size_t` / `u64`
- Frame 1 size does not equal `n_tokens * hidden_dim * element_size`
- Frame 2 size does not equal `n_assignments * 4`
- Frame 3 size does not equal `n_assignments * 4`
- Frame 4 size does not equal `n_assignments * 4`

Multiplication overflow checks come *before* allocation or `frombuffer` calls. A corrupted header announcing absurd dimensions must not cause an absurd allocation attempt or a buffer interpretation that runs past the actual frame end.

These limits also catch obvious Dispatcher bugs: `n_assignments` should always be `<= n_tokens * router_top_k`; the Receiver may additionally validate this against the `router_top_k` reported in `describe`. The product must be computed in u64 with overflow rejection before the comparison; absurd inputs must not produce a numerically valid (but wrong) bound.

### Receiver-side semantic validation

Beyond size/range checks, the Receiver validates:

- `layer_idx` is a known model layer present in this Receiver's `loaded_experts` map. A missing layer means the Dispatcher routed to the wrong Worker Box; clearer error than a downstream membership-lookup failure on `loaded_experts[layer_idx]`.
- **Signed-int safety on `token_idx` and `expert_id`.** Although these are `u32` on the wire, v0's Python Receiver reads them as `torch.int32` (PyTorch lacks a native u32 dtype, and signed indices are easier to work with). A wire value with the high bit set (e.g., `0xFFFFFFFF`) becomes negative as int32 (`-1`). This is dangerous because (a) it would slip past `(token_idx >= n_tokens).any()` since `-1 < n_tokens`, and (b) PyTorch and Python treat negative indices as valid (counting from the end), so `activation[-1]` would silently succeed against the wrong row. The Receiver MUST therefore reject negative values explicitly:

  ```python
  if (token_idx < 0).any() or (expert_id < 0).any():
      return error_response("negative token_idx or expert_id (u32 wire value >= 2^31)")
  ```

  **Valid v0 `token_idx` and `expert_id` values MUST be < 2^31** so signed-int32 interpretation is lossless. This bound is far above any realistic v0 batch size or expert count, so it is not a practical constraint — just a correctness guard against corrupted wire data.

- `token_idx[i] < n_tokens` for all i. Vectorized: `(token_idx >= n_tokens).any()` must be false. (Run after the negative check above.)
- `expert_id[i]` is in this Receiver's `loaded_experts[layer_idx]` set for all i. Vectorized via set membership or precomputed lookup table.
- `weight[i]` is finite (not NaN, not ±Inf) for all i. Vectorized: `torch.isfinite(weight).all()`.
- No duplicate `(token_idx[i], expert_id[i])` pair. Vectorized method:

  ```python
  key = token_idx.to(torch.int64) * n_routed_experts_per_layer + expert_id.to(torch.int64)
  if torch.unique(key).numel() != n_assignments:
      # duplicate detected; return error response
  ```

  Required in v0 correctness mode. v1+ may add a flag to skip this once the Dispatcher is trusted.

- `token_idx` is nondecreasing across the array (consequence of the ordering rule in "Assignment ordering"). Vectorized: `(token_idx[1:] >= token_idx[:-1]).all()`.

The Receiver **cannot** validate top-k rank ordering within a token because no field on the wire carries the original router rank. Ordering by top-k rank within a token is the Dispatcher's responsibility; the Receiver checks only token-level monotonicity.

These checks may be batched into a single validation pass before invoking the Backend. Validation failures return an error response with a descriptive message.

### Backend compute and dtype policy

After validation, the Receiver invokes the Backend's `compute()` with the activation, assignment arrays, and the layer index. The Backend writes into the Receiver-owned `out` buffer per the Expert Backend contract.

For each assignment `(token_idx[i], expert_id[i], weight[i])`:

```
out[token_idx[i]] += weight[i] * FFN(expert_id[i], activation[token_idx[i]])
```

A vectorized implementation groups by `expert_id` and runs one batched matmul per expert; this is implementation detail. The contract above describes the result.

**Dtype policy:**

- Activation arrives over REOP at the request's `activation_dtype` (bf16, fp16, or fp32).
- Expert weights are stored in the Backend's memory tier at `activation_dtype` (dequantized at load from whatever the shard's quant was).
- Internal matmul and accumulation **may promote to fp32** for numerical quality. This is encouraged.
- Final output **MUST be cast to `activation_dtype`** before being written to `out` (or before being read from `out` by the response packer).

Result: REOP request and response payloads share the same dtype, but the Backend's internal arithmetic may be more precise than that dtype suggests.

### Error handling on the wire

If the Receiver encounters an error (Backend raised, validation failed, internal bug), it returns the response with `flags` bit 0 set and frame 1 containing the error message. The Dispatcher does NOT retry on error responses — see "Retry semantics" in section 7. Receiver error frames are terminal and trigger immediate panic.

The Receiver MUST NOT let exceptions escape past the REOP handler — uncaught exceptions on the Python side leave the REQ socket in a broken state and the Dispatcher's next REQ blocks until timeout. Catch everything; format as an error response; reply normally.

---

### Pass-type agnosticism

`expert_compute` has **identical semantics for prefill, decode, and multi-token decode** (MTP heads, speculative verification batches). The operation is a pure, stateless function of `(activation, assignments, layer_idx)`; expert FFN compute is position-independent and pass-independent. Consequently:

- **There is no pass-type field on the wire, by design.** Pass type and head kind are Seam/Scheduler concerns and live in `SeamCallbackContext`, above the wire. A Receiver that behaves differently based on inferred pass type is non-conformant.
- **A Receiver MUST NOT infer pass type from `n_tokens`.** Under MTP or speculative decode, decode-phase intercepts carry `n_tokens = 1 + n_draft`. Under prefill, `n_tokens` equals the engine micro-batch. The values overlap; there is no signal there.
- **If a future Receiver ever needs pass information** (e.g., kernel-strategy selection under mixed workloads), it arrives via a `reop_version` bump with a new header field -- never via a repurposed `flags` bit. The strict-flags rule exists precisely to keep that door closed.
- **Retry idempotence holds under all pass types.** Receivers hold no KV cache and no sequence state; recomputing a verification batch on timeout-retry is exactly as safe as recomputing a decode step. This is a consequence of statelessness, stated here so it is load-bearing on purpose.

### Batch-size provenance

The effective `n_tokens` on the wire equals the Inference Engine's micro-batch size (`n_ubatch` in llama.cpp terms) for the intercepted op. The Receiver-side `max_tokens_per_request` guard (default 8192) is a **defensive bound, not a negotiated limit**: the Dispatcher performs no protocol-layer request splitting, and a request exceeding the guard indicates an engine/Seam misconfiguration, not a chunking obligation the Dispatcher failed to meet. Deployments raising `n_ubatch` above the Receiver default must raise the Receiver guard to match; the Builder SHOULD cross-check the two at startup (swarm.yaml v0v3).

Note also that multi-sequence serving (continuous batching) arrives at REOP as **larger `n_tokens` on a single intercept**, not as concurrent requests: sequences merged into one engine micro-batch produce one `expert_compute` per intercepted layer, with `token_idx` indexing rows of the merged batch. Sequence identity never crosses the Seam and is never needed on the wire. The default caps are aligned for this: 8192 tokens x top-k 8 = 65,536 = `max_assignments_per_request`.

## 6. Verb: `preload`

Fire-and-forget. PUSH/PULL. No response.

v0 has no-op handler on the Receiver side. v1+ will translate to per-Lane-Runner cache-warming via dummy matmul.

### Request frames

```
Frame 0: common header (40 bytes)
    verb = 3
    request_id = 0 (no response, no correlation)
    layer_idx = layer to preload
    n_tokens = 0
    hidden_dim = 0
    n_assignments = number of expert IDs to preload
    activation_dtype = 0
    wire_quant_scheme = 0

Frame 1: expert IDs to preload
    Packed array of n_assignments u32 expert IDs
    Total bytes = n_assignments * 4
```

The Receiver pulls the message off the socket and v0-discards it. v1+ would interpret the expert ID list and run a dummy matmul.

No response. PUSH/PULL provides at-most-once delivery; the Dispatcher does not know if the preload was received.

(Note: `n_assignments` is reused here to mean "number of expert IDs in the preload set." The COO record structure is not used for preload; this is a flat array of u32. The field name is slightly stretched, but adding a separate `n_preload_experts` field to the header costs 4 bytes for a v0 no-op.)

### Receiver-side validation

Even though v0's handler is no-op, the Receiver MUST validate preload messages before discarding. This catches malformed PUSH traffic and prevents weird logs or downstream confusion:

- Frame 0 magic, version, `header_size == 40`, `flags == 0`.
- `verb == 3`.
- `n_tokens == 0`, `hidden_dim == 0`, `activation_dtype == 0`, `wire_quant_scheme == 0`.
- `n_assignments <= max_preload_experts` (configurable; v0 default 1024).
- Frame count is exactly 2.
- Frame 1 size equals `n_assignments * 4`.

A preload message that fails validation is logged and discarded. No reply (PUSH/PULL has no reply channel).

---

## 7. ZeroMQ socket configuration

### Required socket options

All socket options MUST be set **before** `zmq_bind` / `zmq_connect`. PyZMQ and libzmq only apply most options to subsequent connection operations; options set after binding/connecting silently have no effect on existing connections. This is a real class of "the timeout is configured but not actually applied" implementation bugs.

Both sides MUST set:

- `ZMQ_LINGER = 0` on all sockets. On shutdown, drop unsent messages rather than hang. v0 prefers fail-fast.
- `ZMQ_RCVHWM = 1000` and `ZMQ_SNDHWM = 1000` on REQ/REP sockets. v0 won't queue much, but HWM prevents unbounded growth on edge cases.

Dispatcher REQ sockets (REOP and management) MUST set:

- `ZMQ_RCVTIMEO`: tuned per deployment, default candidate 5× p99 observed Lane Runner latency for the workload; hard floor 100ms for early development.
- `ZMQ_SNDTIMEO`: lower bound 10ms.
- `ZMQ_IMMEDIATE = 1`. Prevents queueing to incomplete connections. Combined with `ZMQ_SNDTIMEO`, this bounds send-side blocking when a Receiver is down. (Note: `ZMQ_IMMEDIATE` does not literally make sends fail instantly when no connection exists — it makes the socket queue only to *completed* connections; sends can still block up to `ZMQ_SNDTIMEO` waiting for a connection to complete or fail.)

Receiver REP sockets MUST set:

- `ZMQ_RCVTIMEO = -1` (block indefinitely on receive). Receivers rely on Dispatcher-side receive timeouts to bound interaction.
- `ZMQ_SNDTIMEO`: lower bound 10ms, recommended same order as Dispatcher `ZMQ_SNDTIMEO` (~100ms). This bounds reply latency if the Dispatcher's REQ socket has been closed (e.g., the retry path described below, where the Dispatcher closes its poisoned REQ socket and the Receiver later tries to reply to the old request). On send timeout, the Receiver logs the failed response and resets the REP socket. Without `SNDTIMEO`, the Receiver can wedge indefinitely waiting for a peer that no longer exists.

**REP reset mechanics.** "Reset" means: close the REP socket with `LINGER = 0`, recreate the socket, reapply all socket options (including `RCVTIMEO = -1`, `SNDTIMEO`, `LINGER = 0`, HWM settings), and `zmq_bind` to the same address. For `ipc://` endpoints, the implementation must handle stale socket-path cleanup according to platform behavior — typically by unlinking the path before rebinding, or by accepting that PyZMQ/libzmq will reuse it cleanly. Verify on the target platform during implementation; the v0 test plan covers this.

PUSH/PULL on the preload socket:

- Dispatcher PUSH: `ZMQ_SNDHWM = 100` (preload is best-effort; small buffer is fine), `ZMQ_LINGER = 0`.
- Receiver PULL: `ZMQ_RCVHWM = 100`, `ZMQ_LINGER = 0`.

### Connection establishment

Dispatcher connects (via `zmq_connect`) to each Receiver's three socket addresses listed in `swarm.yaml`. Receivers bind (via `zmq_bind`) on the addresses given to `ff-worker` at startup. The stable, long-lived endpoints (Receivers) bind; the flexible client (Dispatcher) connects.

### Timeouts: per-intercept deadline, not per-socket budget

A naive Dispatcher implementation fans out N requests, then `recv`s from each socket with its own `ZMQ_RCVTIMEO`. That serializes worst case: total wait is `N × timeout`.

The correct algorithm uses one per-intercept deadline:

```
deadline = now() + intercept_timeout_budget
while outstanding_responses > 0:
    remaining = max(0, deadline - now())
    if remaining == 0:
        FAIL the intercept
    sockets_ready = zmq_poll(outstanding_sockets, timeout=remaining)
    for socket in sockets_ready:
        process_response(socket)
        outstanding_sockets.remove(socket)
```

`zmq_poll` lets the Dispatcher wait on all outstanding REQ sockets simultaneously with one deadline. Per-socket `ZMQ_RCVTIMEO` remains set as a backstop, but the algorithmic contract is deadline-based.

### Retry semantics

REQ sockets enforce strict send/receive alternation by default. After a send, you cannot send again until you receive — and if `recv` times out, the REQ socket is in an invalid state for further sends without intervention.

**v0 retries timeouts only.** Receiver error frames (responses with `flags` bit 0 set) are terminal: the Dispatcher does not retry them and panics immediately. A well-formed error response means the Receiver is alive, received the request, and reported a problem; resending the same bad request would just produce the same error.

v0 retry policy on `expert_compute` *timeout* (no response within the per-intercept deadline):

1. Mark the Dispatcher's REQ socket to that Receiver as poisoned.
2. Close the poisoned socket with `LINGER = 0`.
3. Create a fresh REQ socket, set the same options, `zmq_connect` to the same address.
4. Resend the exact same `expert_compute` request once.
5. On second timeout (same request, fresh socket), the Dispatcher panics with a clear error message identifying the failing Receiver, layer index, expert subset, and elapsed time.

v0 retry policy on `expert_compute` *error response* (frame 0 flags bit 0 set):

1. Log the error message from frame 1.
2. Panic immediately. No retry.

This trades a few milliseconds of socket churn on timeout-retry for protocol simplicity. `ZMQ_REQ_RELAXED + ZMQ_REQ_CORRELATE` is a more efficient alternative but introduces extra correlation frames in the protocol that v0 doesn't need.

### Retry idempotence

`expert_compute` is idempotent: same inputs produce the same output (modulo internal fp32 accumulation order, which is deterministic within a Backend). A timeout retry may cause the Receiver to compute the same request twice — once for the original (whose response was never received by the Dispatcher) and once for the retry. v0 accepts this duplicate work; the cost is bounded (rare retries × one extra compute each).

Only the response received by the Dispatcher on the live retry socket is used for recombine. Any late response from the original request arrives on the closed poisoned socket and is discarded by libzmq.

Receivers do not need to deduplicate by `request_id` — handling each REOP message in order is correct.

### Retry budget

The retry attempt (on timeout) gets a **fresh deadline**, not the remainder of the original deadline. Rationale: the retry exists because the original deadline expired; reusing the same budget would mean retries always fail.

Worst-case intercept latency under v0 retry policy is therefore:

```
worst_case_intercept_latency = 2 × intercept_timeout_budget + socket_recreate_cost
```

where `socket_recreate_cost` is the time to close and re-open a REQ socket (single-digit ms in practice).

This worst case is acceptable for v0 because retries are rare by design — the timeout is set high enough that they only fire on real problems (Receiver crashed, network partition, Python GC pause longer than budget).

v0 does not failover to other Receivers, does not silently continue, does not log-and-pretend-success. "Fail fast and loud" is the contract; timeout-retry-once is the single concession to transient hiccups (most commonly: a Python GC pause on the Receiver).

### Deterministic recombine

The Dispatcher receives responses from multiple Receivers in indeterminate order — `zmq_poll` reports whichever socket is ready first, and "first" depends on scheduler timing, network jitter, and the moon. If the Dispatcher sums responses in arrival order, floating-point non-associativity means the same input can produce different outputs across runs.

This breaks the v0 token-canary correctness test.

**REOP mandates: the Dispatcher accumulates responses in stable placement-plan Receiver order, regardless of arrival order.** Concretely, the Dispatcher pre-determines the recombine order from the dispatch plan (e.g., sorted by Receiver name as listed in `swarm.yaml`) and accumulates into the output buffer in that order. Responses that arrive out of order are buffered until their turn.

Stable order is cheap (constant per response, no global re-sort) and makes the token-canary test deterministic. v1+ may relax this for performance once token-canary is no longer the correctness oracle.

---

## Concurrency model and transport migration path

### v0 concurrency contract

v0 runs **at most one intercept in flight**, and therefore at most one outstanding `expert_compute` per Receiver socket. This constraint lives at the **Seam** (the callback is synchronous and the engine's compute graph serializes intercepted ops), and secondarily in the REQ/REP transport's strict alternation. **The constraint does not live in the wire format.** The protocol is durable to N outstanding requests per Receiver; v0 simply never creates them.

For v0's actual workload this costs nothing: within one stream, layer L+1 depends on layer L's output, so consecutive dispatches serialize on data dependencies regardless of transport. Concurrency pays only for multiple independent streams, pipelined prefill chunks, or mixed-priority traffic -- all out of v0 scope.

### What is transport policy vs. protocol invariant

The following are **v0 transport policy** -- replaceable without any wire change and without a `reop_version` bump:

- The REQ/REP socket pattern on the hot path.
- The poisoned-socket retry procedure. It exists only because REQ enforces strict alternation.
- The per-intercept deadline poll loop as literally written. The *deadline-based contract* survives; the formulation that one intercept owns its sockets does not.
- The per-socket `ZMQ_RCVTIMEO` backstop. With multiplexed outstanding requests, a socket-level receive timeout cannot identify which request timed out; deadline bookkeeping becomes per-request.

The following are **protocol invariants** -- any transport, present or future, must satisfy them:

- Responses are matched by `(socket, request_id)`.
- A response arriving for a request that is no longer outstanding (retired by timeout, by retry supersession, or by intercept completion) MUST be discarded by `request_id` lookup, silently and without error. v0 gets this for free -- late responses arrive on a closed, poisoned socket and libzmq drops them. Multiplexed transports receive late responses on a *live* socket and must implement the discard actively.
- If duplicate responses arrive for the same `request_id` (possible when a retry reuses the id and the original response was merely slow, not lost), the **first accepted response wins**; subsequent ones are discarded.
- Every request is self-contained. No cross-request ordering semantics exist on the wire; per-intercept recombine determinism is internal to one intercept and is unaffected by inter-request ordering.

### Migration Stage A -- Dispatcher-side multiplexing (no Receiver changes)

The Dispatcher's hot-path sockets move REQ -> DEALER. A DEALER socket speaking to a REP socket prepends an empty delimiter frame, which REP strips before the handler runs and re-adds on reply -- so **Stage A is wire-compatible with deployed v0 Receivers**: same frames as seen by the handler, same `reop_version`, Receivers untouched. Each Receiver continues to process requests serially in arrival order.

Stage A gains: N outstanding requests per Receiver, overlap of network transit with remote compute across intercepts, and pipelining across engine micro-batches where the engine can supply them. Stage A costs: the Dispatcher's receive path becomes a single reactor loop dispatching responses by `request_id` to per-request deadline state; the poisoned-socket retry procedure is retired in favor of per-request timeout plus the discard/first-wins invariants above.

**Zero-copy lifetime under Stage A.** The v0 lifetime argument ("do not return from the Seam callback until the response arrives") generalizes per-request: the buffer backing each in-flight request MUST remain alive until that request's send completes and the request is retired. Within one graph execution ggml's buffers are structurally stable; across concurrent graphs, each graph pins its own. State the invariant per-request in any Stage A implementation.

### Migration Stage B -- Receiver-side parallelism

Undertaken only when head-of-line blocking is measured to matter (a large prefill request parking a latency-critical decode request behind it). The Receiver's hot-path socket moves REP -> ROUTER fronting a worker pool. Implementation notes recorded now so they are not rediscovered:

- A ROUTER handler sees the routing envelope (identity frame + empty delimiter) that REP used to strip. All frame-count validation ("frame count is exactly 5") applies to the payload frames *after* envelope removal; the envelope is re-attached on reply.
- The single Receiver-owned reused `out` buffer becomes a per-worker buffer pool (Expert Backend contract v0v4). The GC-churn rationale for buffer reuse survives; only the ownership multiplicity changes.
- Lane `num_threads` must be partitioned across concurrent workers rather than assumed exclusive.

### Settings to revisit under any multiplexed transport

`ZMQ_SNDHWM`/`ZMQ_RCVHWM = 1000` were chosen for a transport that never queues; under real queuing, HWM interacts with backpressure policy and needs measurement. Recorded in Open Questions.

## 8. Zero-copy implementation

This section is the bulk of why this document exists. ZeroMQ supports zero-copy on send, multipart framing avoids manual marshaling, but there is no zero-copy *receive into your own pre-allocated buffer* — ZMQ delivers data into its own buffer and you view it from there. The realistic v0 contract is:

> **No intentional payload-sized copies on receive, activation handling, assignment handling, or expert-weight access. The response path explicitly performs one contiguous byte copy in v0 to avoid output-buffer lifetime hazards with PyZMQ/libzmq non-copy sends. OS/kernel/ZMQ-internal copies are outside the contract.**

That means:
- C++ Dispatcher does not copy activation into a staging buffer before sending. Zero-copy via `zmq::message_t` with a non-freeing deallocator wrapping the `ggml_tensor` data pointer.
- Python Receiver does not convert ZMQ frames into `bytes` objects on receive. `recv_multipart(copy=False)` returns `zmq.Frame` objects; payload access is via `frame.buffer` (memoryview).
- Backend views the activation tensor and assignment arrays directly. `torch.frombuffer(frame.buffer, ...)` shares the frame's memory; no `.tobytes()`, no `.tolist()`, no numpy intermediate.
- Expert weights are loaded once at startup into the Backend's memory tier and held for the Lane Runner's lifetime; no per-request weight copy.
- **Response path is the documented exception:** one explicit `.tobytes()` materializes the output tensor as an immutable `bytes` object. The `bytes` is safe to hand to `send_multipart` under default copying semantics; PyZMQ/libzmq may additionally copy it into their own message storage during send, and v0 accepts that internal copy as part of the safe response-send policy. The architectural point is that the `out` tensor is free for immediate reuse the moment `.tobytes()` returns — no lifetime hazard. See section 8 "Response side" and "Response lifetime hazard" for the full rationale.
- Dispatcher receive-side recombine reads response payload bytes and accumulates them into the Seam output tensor. This is **not** a protocol serialization copy; it is the mathematical recombination step required by the algorithm. Distinguishing the two prevents implementers from chasing an impossible "zero-copy response into final output" target.

This phrasing is honest about what we control and what's testable. The known traps section below catches the patterns that silently violate it on the receive side.

### Sender side (C++ Dispatcher)

Use `zmq::message_t`'s zero-copy constructor with a custom (non-freeing) deallocator:

```cpp
// Pseudocode using cppzmq
zmq::message_t make_activation_frame(const ggml_tensor* act) {
    void* data = act->data;
    size_t size = ggml_nbytes(act);

    return zmq::message_t(
        data,
        size,
        [](void* /*data*/, void* /*hint*/) {
            // DO NOTHING. The ggml_tensor owns this memory.
            // It is freed when ff_llama.cpp tears down the compute
            // graph, not when ZMQ finishes the send.
        },
        nullptr  // hint
    );
}
```

The non-freeing deallocator is the trick. ZMQ treats the message buffer as owned-by-message-lifetime; the deallocator tells ZMQ "you're done with it" without freeing memory ZMQ doesn't own.

**Lifetime invariant.** The `ggml_tensor` must remain alive until ZMQ is done with the message. In practice: do not return from the Seam's compute callback until the Dispatcher has both sent the request AND received the response. The compute graph holds the tensor alive for the duration of the op, which spans the dispatch exactly.

**Lambda capture safety.** Do not capture the tensor by reference in the deallocator lambda. ZMQ may invoke the deallocator on its internal IO thread, possibly after the enclosing function returns. Captures with references are landmines.

```cpp
// WRONG: dangling reference risk
auto deallocator = [&tensor](void*, void*) { /* ... */ };

// SAFER: empty deallocator; rely on structural lifetime of compute graph
auto deallocator = [](void*, void*) { };
```

### Receiver side (Python)

Use `recv_multipart(copy=False)` to obtain `zmq.Frame` objects rather than `bytes`. Use `frame.buffer` (memoryview) for payload access. Use `torch.frombuffer` to wrap the memoryview as a PyTorch tensor without copy.

```python
import zmq, torch

socket = zmq_ctx.socket(zmq.REP)
socket.bind("ipc:///tmp/ff-worker-reop.sock")

# Receive with copy=False to obtain zmq.Frame objects (NOT bytes).
frames = socket.recv_multipart(copy=False)

# frames[0] is the header frame (small, ~40B; copying it is fine).
header_bytes = bytes(frames[0])
header = parse_header(header_bytes)

# frames[1] is the activation payload. Wrap via memoryview, no copy.
activation_buf = frames[1].buffer   # memoryview into ZMQ's buffer
n_tokens = header.n_tokens
hidden_dim = header.hidden_dim
dtype = dtype_from_header(header.activation_dtype)   # torch.bfloat16, etc.

activation = torch.frombuffer(
    activation_buf,
    dtype=dtype,
    count=n_tokens * hidden_dim,
    requires_grad=False,  # explicit; v0 does not need autograd anywhere on this path
).reshape(n_tokens, hidden_dim)

# frames[2..4] are SoA assignment arrays. Each is its own memoryview.
n_assignments = header.n_assignments
token_idx = torch.frombuffer(
    frames[2].buffer, dtype=torch.int32, count=n_assignments, requires_grad=False
)
expert_id = torch.frombuffer(
    frames[3].buffer, dtype=torch.int32, count=n_assignments, requires_grad=False
)
weight = torch.frombuffer(
    frames[4].buffer, dtype=torch.float32, count=n_assignments, requires_grad=False
)
```

The activation, token_idx, expert_id, and weight tensors all share memory with their respective ZMQ frames. As long as `frames` lives, the tensors' data is valid. Hold `frames` in scope until the Backend returns.

All tensors constructed from REOP buffers MUST be created with `requires_grad=False`. This is PyTorch's default but stating it explicitly avoids accidental autograd-graph construction during Backend compute, which would silently allocate and slow the hot path.

**Backend mutation contract.** `torch.frombuffer` returns a tensor that shares memory with the underlying buffer; modifications to the tensor would be reflected in ZMQ's buffer. PyTorch does not enforce immutability on `frombuffer` tensors. **The Speedwagon convention is that Backends MUST NOT mutate activation tensors or assignment tensors.** This is a contract, not a PyTorch feature. Violating it corrupts in-flight protocol state.

### Response side

The Backend writes its result into a pre-allocated `out` tensor (per the Expert Backend contract — Receiver owns the buffer). The Receiver ships those bytes back over ZMQ.

**v0 policy: one explicit `.tobytes()` materialization on the response path.** The Receiver constructs an immutable `bytes` object from the output tensor's contents and hands it to `send_multipart`. The `bytes` object is independent of the `out` tensor's memory; PyZMQ/libzmq may copy it again internally under default send semantics, but that is harmless — the `out` buffer is free for immediate reuse, and the `bytes` object remains valid for the Python send call's duration.

```python
# v0 default response path
payload_bytes = out[:n_tokens].contiguous().view(torch.uint8).numpy().tobytes()
socket.send_multipart([header_bytes, payload_bytes])
```

The copy is small (~8KB for typical decode) and runs in microseconds. v0's bottleneck is not response serialization, so paying one copy here is the right engineering tradeoff for eliminating an entire class of subtle correctness bugs (see "Response lifetime hazard" below for why).

**Do NOT use `tensor.tolist()` instead of `.tobytes()`.** `tolist()` converts every tensor element into a separate Python scalar object — millions of allocations and conversions for a decode batch. `.tobytes()` is one contiguous memcpy.

### Response lifetime hazard (why v0 takes the copy)

libzmq's send path is internally asynchronous. `send_multipart` returning does NOT guarantee that libzmq has finished reading the message buffer; the IO thread may still be processing the message after the call returns. If the Receiver were to:

1. Send a response with a zero-copy frame backed by the `out` tensor's memory.
2. Have `send_multipart` return.
3. Begin handling the next request.
4. Let the Backend overwrite `out` for the new computation.
5. libzmq's IO thread, still processing the previous response, would read the now-corrupted memory.

The wire payload would silently contain bytes from the wrong response. The token-canary test would fail intermittently. Debugging would be hellish.

Three real solutions exist:

- **`MessageTracker`.** Construct each frame with `track=True`; check `MessageTracker.done` before reusing the buffer. Correct but adds wait-time on the response path and adds a PyZMQ version dependency.
- **Buffer pool.** Maintain a small ring of `out` buffers, gated by per-buffer trackers. Correct, complex, more code.
- **Byte copy on response.** Materialize a fresh `bytes` object via `.tobytes()` per response. The `bytes` is immutable and independent of the `out` tensor; PyZMQ/libzmq's default `send_multipart` semantics may copy it again internally, but that is fine — the `out` buffer is free for immediate reuse the moment `.tobytes()` returns. Costs one explicit copy of ~8KB plus whatever PyZMQ/libzmq does internally.

v0 chooses the byte copy. The asymmetry that matters: activations are *read* many times by the Backend during compute (the matmul against expert weights), so zero-copy receive saves real work. The response is *written* once and then shipped, so the copy cost is bounded and small. Putting effort into receive-side zero-copy while accepting a response-side copy is the right tradeoff for v0.

Zero-copy response send becomes a v0.1+ option once we have data showing the response copy actually limits throughput, and a verified `MessageTracker` or buffer-pool implementation. Until then, the byte copy is the spec.

### Zero-copy still applies to receive and activation handling

The byte-copy concession is only on the response. v0 still mandates **no intentional payload-sized copies on receive, activation handling, or expert-weight access:**

- `recv_multipart(copy=False)` to get `zmq.Frame` objects.
- `frame.buffer` (memoryview) to access activation bytes without copy.
- `torch.frombuffer(frame.buffer, dtype=..., requires_grad=False)` to get a PyTorch tensor sharing the frame's memory.
- Backend's `compute()` reads the activation tensor and the expert weight tensors directly; no intermediate `bytes`, no `.tobytes()`, no `.tolist()`.
- Expert weights loaded once at startup and held in the Backend's memory tier for the Lane Runner's lifetime; no per-request copy of weights.

The architectural value of zero-copy is in the receive and compute paths. v0 preserves that and pays the cheap copy on the way back.

### PyZMQ Frame construction: always pass copy=False for non-bytes payloads

When sending a `bytes` object (the v0 response path), pass it directly:

```python
# v0 default — bytes is its own zero-copy contract; libzmq owns the buffer
socket.send_multipart([header_bytes, payload_bytes])
```

When sending from a memoryview / buffer-protocol object (the v0.1+ zero-copy response path), construct the frame with explicit `copy=False`:

```python
# v0.1+ pattern — REQUIRES MessageTracker or buffer pool for correctness
payload_frame = zmq.Frame(memoryview(output_buf), copy=False, track=True)
socket.send_multipart([header_bytes, payload_frame], copy=False)
# ... wait on payload_frame.tracker.done before reusing output_buf
```

The default behavior of `zmq.Frame(...)` without `copy=False` uses PyZMQ's `copy_threshold`, which copies messages smaller than the threshold (default 64KB). v0 decode payloads (~8KB) fall well below the threshold. Even for v0.1+ zero-copy sends, `copy=False` is mandatory.

Headers (40 bytes) are always sent as a `bytes` object. The copy cost is trivial and not worth optimizing.

---

## 9. Known traps

The patterns that silently kill zero-copy. Every one of these has burned someone shipping a "zero-copy" implementation that turned out to copy on every call.

### Trap 1: `bytes(frame)` copies

```python
# WRONG
data = bytes(frames[1])           # copies the entire frame
activation = torch.frombuffer(data, ...)
```

`bytes()` on a ZMQ Frame copies. So does `frame.bytes`. Use `frame.buffer` to get a memoryview that shares the underlying storage.

### Trap 2: `memoryview.tobytes()` copies

```python
# WRONG
data = frames[1].buffer.tobytes()  # copies
```

`.tobytes()` on a memoryview is explicitly a copy. Pass the memoryview itself to `torch.frombuffer`.

### Trap 3: `recv_multipart()` without `copy=False` copies

```python
# WRONG (copies)
frames = socket.recv_multipart()

# RIGHT (no copy of payload frames)
frames = socket.recv_multipart(copy=False)
```

Default PyZMQ bindings copy on receive for "safety." `copy=False` returns `zmq.Frame` objects that view the underlying ZMQ buffer.

### Trap 4: `zmq.Frame(...)` without `copy=False` may copy

```python
# WRONG: relies on copy_threshold default
payload_frame = zmq.Frame(memoryview(buf))

# RIGHT
payload_frame = zmq.Frame(memoryview(buf), copy=False)
```

PyZMQ documents that `Frame(data, copy=None, copy_threshold=...)` copies small payloads by default. Decode activations are small enough to fall below the threshold. Always pass `copy=False` for payload frames.

### Trap 5: `torch.frombuffer` is not actually read-only

```python
activation = torch.frombuffer(frames[1].buffer, ...)
# The tensor shares memory with the frame buffer.
# Mutation in the Backend would corrupt ZMQ's buffer.
```

PyTorch does not enforce immutability on `frombuffer` tensors. The Speedwagon convention is that Backends MUST NOT mutate activation tensors. This is a contract, not a PyTorch invariant. Violating it produces silent data corruption.

### Trap 6: PyTorch tensor not contiguous

```python
# A non-contiguous tensor's .numpy() either fails or silently copies.
# Always ensure contiguous before viewing as numpy/bytes:
output_view = out[:n_tokens].contiguous().view(torch.uint8).numpy()
```

For the Receiver's `out` buffer this is normally fine (allocated contiguous, stays that way). For anywhere else in the data flow, the next stage will copy if contiguity is broken.

### Trap 7: C++ deallocator capturing-by-reference

```cpp
// WRONG: dangling reference if lambda runs after the enclosing scope returns
auto deallocator = [&tensor](void*, void*) { /* ... */ };

// SAFER: don't capture; rely on structural lifetime
auto deallocator = [](void*, void*) { };
```

ZMQ's send is asynchronous internally. The deallocator runs on ZMQ's IO thread, possibly after the constructing function returns.

### Trap 8: Headers small enough not to bother

The 40-byte header is small enough that copying it doesn't matter. Don't waste implementation effort zero-copying the header — write it into a stack buffer or fresh `bytes` object. The activation tensor is what matters (KB to MB range, scales with `n_tokens`).

### Trap 9: Numpy intermediate at C++/Python boundary

```python
# WRONG: round-trip through numpy creates a copy
activation_np = np.frombuffer(frames[1].buffer, dtype=np.float16)
activation = torch.from_numpy(activation_np)  # may share, may copy
```

`torch.from_numpy` shares storage when possible but the path is more fragile than `torch.frombuffer` directly. Skip the numpy intermediate where you can.

### Trap 10: BF16 + numpy is a known regression hazard

```python
# WRONG on many PyTorch/NumPy combinations
output_view = out[:n_tokens].numpy()   # throws on BF16
```

For v0 response paths the explicit byte copy avoids this entirely:

```python
# v0 default — one explicit byte copy, no zero-copy gymnastics
payload_bytes = out[:n_tokens].contiguous().view(torch.uint8).numpy().tobytes()
```

The `view(torch.uint8)` is zero-copy reinterpretation; `.numpy()` on uint8 is reliable across PyTorch/NumPy versions; `.tobytes()` is the one explicit copy v0 accepts. **Never use `tensor.tolist()`** — it converts every element to a Python scalar object and is orders of magnitude worse than a contiguous byte copy.

For v0.1+ zero-copy response, the byte copy is replaced by a `MessageTracker`-gated send, but that's a separate verification path.

### Trap 11: Accidentally enabling autograd

```python
# RIGHT: explicit requires_grad=False even though that's the default
activation = torch.frombuffer(
    frames[1].buffer, dtype=torch.bfloat16, count=N, requires_grad=False
)
```

`torch.frombuffer` defaults to `requires_grad=False`, so accidentally enabling autograd doesn't happen by default. The actual hazard is calling `tensor.requires_grad_()` later or running Backend compute inside a context that records gradients (e.g., inside an enclosing `torch.enable_grad()` block from upstream code). Autograd state on this path is unnecessary, allocates memory invisibly, and slows the hot path. Passing `requires_grad=False` explicitly at construction time is one half of the protection; the Backend's `compute()` should be wrapped in `torch.inference_mode()` or `torch.no_grad()` to seal the other half.

### Trap 12: Validating zero-copy is hard

A "zero-copy" path can silently degrade to a copy if any link in the chain regresses. v0 mandates the absence of intentional payload-sized copies on receive and activation handling; v0 also needs a way to confirm. Two practical methods:

1. **`tracemalloc` snapshots** around a steady-state batch of `expert_compute` calls. Expected per-call allocations: the `.tobytes()` materialization for the response (~8KB), PyZMQ/libzmq's internal copy of that bytes object during send, plus small Python bookkeeping. Anything materially larger means a receive-side or activation-side copy slipped in.
2. **System-level profiling.** `perf` or `py-spy` will show `memcpy` calls in the hot path. Expected: the `.tobytes()` materialization, PyZMQ's internal copy on send. Unexpected: any `memcpy` on the receive path or in activation handling — that's a regression.

The v0 test plan (separate doc) runs `tracemalloc` and profiling checks and asserts the observed allocation/copy profile is within a documented threshold, rather than asserting "exactly one copy." The threshold is calibrated to the target PyTorch/PyZMQ/NumPy versions during initial bringup.

---

## 10. Validation and forward compatibility

### What the Receiver validates on each `expert_compute` request

Header validation:

- `magic == "REOP"`. If not, the connection is corrupt; close it and let the Dispatcher reconnect.
- `reop_version == 1`. v0 only speaks version 1. Mismatch returns an error frame.
- **Frame 0 length MUST equal 40**, and `header_size` MUST equal 40. v0 rejects any other combination. (Future versions may accept `header_size > 40` and parse the first 40 bytes plus extension bytes; v0 does not.)
- `verb == 2`.
- `flags == 0`. **v0 rejects requests with any flag bit set.** Forward compatibility comes through `reop_version`, not through silent acceptance of unknown flag semantics.
- `wire_quant_scheme == 0`. v0 only handles uncompressed.
- `activation_dtype` matches what `describe` reported.
- `hidden_dim` matches the model's `hidden_size` from `describe`.
- `n_tokens > 0` and `n_tokens <= max_tokens_per_request` (default 8192).
- `n_assignments > 0` and `n_assignments <= max_assignments_per_request` (default 65536).
- `n_assignments <= n_tokens * router_top_k` (from `describe`'s `router_top_k`).

Frame count and size validation:

- Frame count is exactly 5 (header + activation + token_idx + expert_id + weight).
- `n_tokens * hidden_dim * element_size` does not overflow `size_t` / `u64`.
- `n_assignments * 4` does not overflow.
- Frame 1 size equals `n_tokens * hidden_dim * element_size`.
- Frame 2 size equals `n_assignments * 4` (u32 token indices).
- Frame 3 size equals `n_assignments * 4` (u32 expert IDs).
- Frame 4 size equals `n_assignments * 4` (fp32 weights).

Per-assignment semantic validation:

- `token_idx[i] < n_tokens` for all i.
- `expert_id[i] ∈ loaded_experts[layer_idx]` for all i.
- `weight[i]` is finite (not NaN, not ±Inf) for all i.
- No duplicate `(token_idx[i], expert_id[i])` pair.

Overflow checks come *before* allocation or `frombuffer` calls. Validation failures return an error response (frame 0 with error flag, frame 1 with descriptive message). The Receiver does not throw or hang on bad input.

### What the Dispatcher validates on each `expert_compute` response

Header validation:

- Frame 0 length equals 40; `magic == "REOP"`; `header_size == 40`.
- `reop_version == 1`.
- `verb == 2`.
- `request_id` matches an outstanding request.
- `flags` bits 1–15 are zero. **v0 rejects responses with bits 1–15 set as a protocol error.** Only bit 0 (error flag) is defined in v0.

Conditional frame validation:

- **If `flags` bit 0 (error) is set:** frame count must be exactly 2; frame 1 is UTF-8 error text with length ≤ 1024 bytes. The output-size check below does NOT apply.
- **If `flags` bit 0 is clear (success):** frame count must be exactly 2; `n_tokens` and `hidden_dim` echo the request; Frame 1 size equals `n_tokens * hidden_dim * element_size`.

### What the Receiver validates on `describe` requests

- Header magic, version, `header_size`, frame length, `verb == 1`, `flags == 0`.
- `n_tokens == 0`, `n_assignments == 0`, `layer_idx == 0`, `hidden_dim == 0`, `wire_quant_scheme == 0`, `activation_dtype == 0`. Dimensional fields are unused for `describe`; non-zero values indicate a malformed request from the Dispatcher.
- Frame count is exactly 1.

### What the Dispatcher validates on `describe` responses

- Header magic, version, `header_size`, frame length, `verb == 1`.
- `request_id` echoes the describe request's `request_id`. Low-frequency verb, but catches crossed-wire bugs cheaply.
- `flags` bits 1–15 are zero. **The Dispatcher rejects describe responses with bits 1–15 set as a protocol error**, consistent with the expert_compute response rule. Only bit 0 (error) is defined in v0.
- **If `flags` bit 0 (error) is set:** frame count is exactly 2; frame 1 is a UTF-8 error string (≤ 1024 bytes). No YAML parsing.
- **If `flags` bit 0 is clear:** frame count is exactly 2; frame 1 is a UTF-8 YAML document; YAML parses successfully.

### Error frame UTF-8 handling

Both `describe` and `expert_compute` error responses carry a UTF-8 error string in frame 1. The Dispatcher MUST NOT throw a secondary exception during error handling if frame 1 fails UTF-8 decoding.

Recommended pattern:

```python
try:
    error_message = frame1_bytes.decode("utf-8")
except UnicodeDecodeError:
    truncated = frame1_bytes[:64].hex()
    error_message = f"<non-UTF-8 error frame, first 64 bytes hex: {truncated}>"
panic(f"REOP error response: {error_message}")
```

This guarantees the panic path produces a useful error message even when the wire is corrupted or a peer is buggy.

### Forward compatibility

The `reop_version` field is the protocol version. v0 ships version 1. Bumping the version is the way to evolve the wire format. Adding fields to existing verbs requires a version bump; adding new verbs does not (the receiver gracefully ignores unknown verbs by replying with an error frame).

The `header_size` field lets future versions extend the header by adding fields at the end. Future receivers will tolerate `header_size > 40` from newer peers by skipping the unknown trailing bytes; **v0 receivers reject anything other than exactly 40**.

The `flags` field's bits 1–15 are reserved for future use. **v0 senders MUST write zero; v0 receivers MUST reject any non-zero bit other than bit 0 (response-only error flag).** Permissive flag acceptance is a forward-compatibility anti-pattern: an old Receiver silently accepting a flag whose semantics it doesn't understand will produce undefined behavior when the new flag changes how the request should be processed.

---

## 11. Open questions

- **REOP socket port conventions in `swarm.yaml` examples.** The protocol doesn't care, but examples should be consistent (e.g., management 5555, preload 5556, reop 5557 on the lowest-numbered Receiver, +10 per subsequent). Defer to `swarm.yaml` schema doc.
- **HWM tuning.** v0 picks 1000 for REQ/REP and 100 for PUSH/PULL based on intuition. Real numbers come from measurement.
- **Max-size defaults.** v0 picks 8192 tokens and 65536 assignments. Both are configurable via `ff-worker` flags or `swarm.yaml`. Real defaults pending workload data.
- **Checksum / corruption detection.** Adds CPU per frame; catches transport-level corruption (rare on `ipc://`, possible on `tcp://`). v0 says no for simplicity; v1 revisits if silent-corruption bugs surface.
- **Quant-on-wire header expansion.** When `wire_quant_scheme` becomes non-zero (Hadamard q4 first), the header may need per-tensor scale metadata. `header_size` provides the forward-compatibility mechanism, but the layout is post-v0.
- **Multi-frame batched requests.** v0 sends one `expert_compute` per intercept. Future optimization could batch multiple layers into one larger frame. Protocol-level change, not v0.
- **Correlation ID across REOP and ff seam spec telemetry.** When the C++ Scheduler publishes a telemetry event for a given intercept, the REOP `request_id` for that intercept goes in the telemetry payload for easy joining. Defer mechanics to ff seam spec doc.
- **Zero-copy verification (broadened).** The v0 test plan must cover:
  - `recv_multipart(copy=False)` returns `Frame` objects, not `bytes`
  - `Frame.buffer` is a memoryview that does not copy on access
  - `torch.frombuffer(frame.buffer, dtype=torch.bfloat16, requires_grad=False)` shares memory with the frame (verifiable via writing to a writable buffer and observing change through the tensor view, or via `tracemalloc` showing no payload-sized allocation)
  - Backend reads activation tensor without triggering copies (no `tracemalloc` growth across compute calls)
  - The v0 response path performs one explicit `.tobytes()` materialization; PyZMQ/libzmq may additionally copy internally under default send semantics. The test plan should measure the observed steady-state allocation/copy profile (e.g., `tracemalloc` snapshot deltas, `perf` memcpy counts) rather than asserting exactly one copy.
  - Output buffer reuse across calls is safe under the byte-copy response policy (no test failures from repeated calls reusing `out`)
  - Per-request steady-state allocation count is bounded and small (tracemalloc threshold check; the threshold accounts for the `.tobytes()` materialization plus PyZMQ's internal copy and Python bookkeeping)
- **BF16 activation receive verification.** `torch.frombuffer(zmq_frame.buffer, dtype=torch.bfloat16)` may behave differently across PyTorch versions. The test plan must confirm it works on the target stack; if not, the Receiver falls back to a single explicit byte copy on receive (much less ideal than on response — activation is read many times).

- **Receiver-side scheduling hints (priority / pass type on the wire).** Deliberately absent in v0 (see "Pass-type agnosticism"). Revisit only alongside a `reop_version` bump, and only with measurement showing Receiver-side reordering wins something.
- **HWM under multiplexed transports.** Current values assume no queuing; re-derive when Stage A lands.
- **Builder cross-check of `n_ubatch` vs `max_tokens_per_request`.** See "Batch-size provenance." Belongs in Builder validation (swarm.yaml v0v3); recorded here until measured defaults exist.

---

## 12. Quick reference: frame layout summary

| Verb | Direction | Frame 0 | Frame 1 | Frame 2 | Frame 3 | Frame 4 |
|------|-----------|---------|---------|---------|---------|---------|
| `describe` req | D→R | header | — | — | — | — |
| `describe` resp ok | R→D | header (flags=0) | YAML body | — | — | — |
| `describe` resp err | R→D | header (flags bit 0 = 1) | UTF-8 error string | — | — | — |
| `expert_compute` req | D→R | header | activation `[n_tokens, hidden_dim]` | token_idx `u32[n_assignments]` | expert_id `u32[n_assignments]` | weight `fp32[n_assignments]` |
| `expert_compute` resp ok | R→D | header (flags=0) | output `[n_tokens, hidden_dim]` | — | — | — |
| `expert_compute` resp err | R→D | header (flags bit 0 = 1) | UTF-8 error string | — | — | — |
| `preload` req | D→R | header | expert IDs `u32[n_assignments]` | — | — | — |
| `preload` (no response) | — | — | — | — | — | — |

All receives use `recv_multipart(copy=False)`. Request payload frames sent from C++ use zero-copy `zmq::message_t` construction with non-freeing deallocator. Python v0 response payloads are explicit `bytes` objects produced by one contiguous `.tobytes()` copy. v0.1+ zero-copy response sends must use `zmq.Frame(..., copy=False, track=True)` plus a `MessageTracker`-gated buffer pool or equivalent lifetime proof.
