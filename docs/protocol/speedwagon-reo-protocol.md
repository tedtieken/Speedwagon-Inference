# The Speedwagon Remote-Expert Opinion Protocol (REOP)

**The hot-path wire of Speedwagon-inference.** REOP is the protocol between the C++
Dispatcher (inside the modified `ff_llama.cpp` head binary) and the Python Receivers
(inside `ff-worker` processes). It carries one thing that matters — routed-expert FFN
compute — off the Head Box and onto remote workers, and carries the answer back, with the
head none the wiser that the math happened on another machine.

This document is the **public rendition** of the wire. It is faithful to the normative
byte layout but written to be read start-to-finish. Where it simplifies, it says so and
points at the normative tables; the byte-exact source of truth is the internal
`reo-p` specification, and any implementation that disagrees with the normative tables is
wrong.

> The protocol's magic bytes are the four ASCII characters `REOP` (`0x52 0x45 0x4F 0x50`).
> Read them aloud.[^pun] The bytes are normative and do not change; the name on the cover
> is the only thing that puns.

[^pun]: R.E.O. — as in the Speed Wagon, the 1915 REO flatbed truck the band took its name
    from. "Remote Expert Opinion Protocol" is the backronym; the magic bytes came first and
    stay first. The whole point is that the wire spells `REOP` on every frame — so the joke
    costs zero bytes.

---

## 1. What REOP is for

A large Mixture-of-Experts model spends most of its parameter budget in **routed experts** —
FFN weights that dominate the on-disk size but of which only a small top-k fire per token.
Speedwagon keeps the inference hot path (attention, KV cache, routing, dense layers,
sampling) resident on a small **Head Box**, and dispatches the intercepted MoE-FFN compute
over REOP to remote **Expert Box** workers. The workers run the head's *own* ggml kernel, so
the remote expert is the same math the head would have run locally.

REOP carries **three verbs over three ZeroMQ socket pairs**:

| Verb | Direction | ZMQ pattern | Socket | Hot path? |
|------|-----------|-------------|--------|-----------|
| `describe` | Dispatcher → Receiver | REQ/REP | management | No (startup only) |
| `expert_compute` | Dispatcher → Receiver | REQ/REP | reop | **Yes** |
| `preload` | Dispatcher → Receiver | PUSH/PULL | preload | No (no-op in v0) |

Connections are persistent: once a session starts, sockets stay open for its lifetime.
Transport is `ipc://` (Unix domain sockets) same-box or `tcp://` remote; **the wire format
is byte-identical across transports.**

---

## 2. Encoding conventions

- **Little-endian**, all multi-byte integer fields. v0 does not validate against big-endian
  peers and will silently corrupt if one joins — every current target (x86_64 Linux, ARM64
  macOS) is little-endian.
- **Packed structures, no padding.** Header structs are explicitly packed (`#pragma pack(1)`
  in C++, explicit-width `struct` format strings in Python). Cross-language ABI requires
  every field at a known offset.
- **Activation/output payloads** carry the exact standard bytes of the dtype the header
  declares: `bf16` (2 B/elt), `fp16` (2 B/elt), `fp32` (4 B/elt), all little-endian. The
  wire layout does not depend on either side's internal representation; a sender converts to
  this layout before send.

---

## 3. The common header (40 bytes, frame 0 of every message)

Every REOP message begins with this fixed 40-byte header; verb-specific frames follow.

```
offset  size  field              type      description
------  ----  -----              ----      -----------
  0      4    magic              char[4]   ASCII "REOP" (0x52 0x45 0x4F 0x50)
  4      2    reop_version       u16       v0 ships 1
  6      2    header_size        u16       40 in v0
  8      2    verb               u16       1=describe, 2=expert_compute, 3=preload
 10      2    flags              u16       bit 0 = error (response only); other bits reserved, MUST be 0
 12      2    wire_quant_scheme  u16       0=none (v0); reserved for future quant-on-wire
 14      2    activation_dtype   u16       0=bf16, 1=fp16, 2=fp32
 16      8    request_id         u64       opaque, Dispatcher-assigned; Receiver echoes
 24      4    layer_idx          u32       model layer; ignored for describe
 28      4    n_tokens           u32       batch dimension (>= 1 any pass type); 0 for describe/preload
 32      4    hidden_dim         u32       activation/output width; defensive validation
 36      4    n_assignments      u32       count of (token_idx, expert_id, weight) triples; 0 otherwise
```

Notes that matter:

- **`magic`** — receivers MUST reject frames whose first four bytes are not exactly `REOP`.
  Not endian-symmetric, human-readable in a hex dump.
- **`header_size`** — v0 sets 40 and **requires exactly 40**; the field exists so a future
  version can extend the header by appending fields, but v0 rejects any other value.
- **`activation_dtype`** — both sides validate this against what `describe` reported for the
  Receiver. There is **no `output_dtype` field**: the output dtype equals the request's
  `activation_dtype`, always. A backend may accumulate internally in fp32 (encouraged), but
  MUST cast back to `activation_dtype` before returning.
- **`wire_quant_scheme`** — 0 (uncompressed) is the only value v0 ships. It is distinct from
  the model's *weight* quantization (`q4_k_m`, `q8_0`, …), which travels in the `describe`
  body, not here.

---

## 4. `describe` — who are you and what do you have

Used once per Receiver at startup by the Builder to verify each worker against the swarm
config. Off the hot path.

- **Request:** a single frame — the common header with `verb = 1` and all dimensional fields
  zero. No payload.
- **Response:** frame 0 (header, `verb = 1`, `request_id` echoed) + frame 1, a UTF-8
  **YAML** document. YAML rather than packed binary because this verb is low-frequency and
  human-readable error messages matter more than wire efficiency.

The body reports the worker's identity, model metadata (`hidden_size`, `ffn_intermediate_size`,
`activation_fn`, `activation_dtype`, `weight_dtype_or_quant`, `n_routed_experts_per_layer`,
`router_top_k`), the lane runners and which `(layer, expert_ids)` each has loaded, and
`reop_version` / `supported_reop_versions`. The exact schema is owned by the `describe`
schema document; this rendition defers to it for field-level detail.

**`weight_dtype_or_quant` vs `activation_dtype`.** The first describes how expert weights are
stored on disk (`bf16`, `q4_k_m`, `q8_0`, … — standard llama.cpp quant tags); the second
describes what flows over REOP and what the backend computes in. **v0 policy: dequantize at
load time** — the backend loads a quantized shard, dequantizes into `activation_dtype` tensors
in memory, discards the quantized form, and thereafter sends/receives `activation_dtype`.
Computing directly on quantized weights is a post-v0 optimization.

---

## 5. `expert_compute` — the hot path

Sent on every intercepted MoE op. Five frames.

### 5.1 COO assignments in Structure-of-Arrays layout

Routing is sparse and ragged: token 0 might route to two experts on this Receiver, token 1 to
none (skip entirely), token 2 to one, token 3 to three. A rectangular `[n_tokens, k]` layout
can't represent that without padding, and padding wastes bandwidth for no win. REOP uses
**COO encoding in SoA layout**: three parallel arrays of length `n_assignments`, one per
field. The Receiver iterates by position across the three arrays and accumulates.

SoA (not AoS) because the Receiver is Python/PyTorch: three `torch.frombuffer` calls produce
three tensors directly, no struct parsing, no per-record Python loop, and the backend
vectorizes across all assignments.

**A Receiver that would receive zero assignments for an intercept MUST be omitted from the
dispatch entirely** — sending an empty `expert_compute` is a protocol error.

### 5.2 Assignment ordering (load-bearing for correctness)

Within one request, assignments MUST be ordered by (1) ascending `token_idx`, then (2) the
router's original top-k rank within a token. The Receiver MUST process assignments in frame
order — ascending array index — to produce deterministic floating-point output. **Reordering
inside the Receiver breaks correctness**, because floating-point summation is non-associative.
The ordering is preserved across all three SoA arrays: `token_idx[i]`, `expert_id[i]`, and
`weight[i]` are always the i-th assignment.

### 5.3 Request frames

```
Frame 0: common header (40 B), verb = 2
    request_id     = Scheduler-assigned u64 (per intercept, shared across fan-out Receivers)
    layer_idx      = the model layer
    activation_dtype = dtype of the activation payload
    n_tokens       = batch dimension; >= 1 for any pass type (see Pass-type agnosticism)
    hidden_dim     = activation/output width (must match describe)
    n_assignments  = count of assignments in frames 2–4

Frame 1: activation payload   [n_tokens, hidden_dim], row-major
                              total = n_tokens * hidden_dim * element_size
Frame 2: token indices        u32[n_assignments], LE, ordered per §5.2
Frame 3: expert IDs           u32[n_assignments], LE
Frame 4: routing weights      fp32[n_assignments], LE (IEEE-754 binary32)
```

### 5.4 Response frames

```
Frame 0: common header (40 B), verb = 2; request_id, layer_idx, activation_dtype,
         n_tokens, hidden_dim echo the request; n_assignments = 0;
         flags bit 0 = 1 on error, 0 on success.

Frame 1 (success): output payload [n_tokens, hidden_dim], same element size as the request.
Frame 1 (error):   UTF-8 error string, <= 1024 bytes.
```

The Receiver writes either the output frame or the error frame, never both; frame 0's flags
bit 0 says which.

### 5.5 The Receiver's computation contract

The Receiver zero-initializes the output buffer, then accumulates in frame order:

```
for i in range(n_assignments):
    out[token_idx[i]] += weight[i] * FFN(expert_id[i], activation[token_idx[i]])
```

Tokens with no assignment stay zero (the Dispatcher recombines across all Receivers). A
vectorized backend groups assignments by `expert_id` and runs one batched matmul per expert
— that is implementation detail; the contract describes the *result*, and the *order*.

### 5.6 Validation (fail-fast, exhaustively)

Every `expert_compute` request is validated before any allocation. Header checks:
`magic == "REOP"`; `reop_version == 1`; frame-0 length and `header_size` both exactly 40;
`verb == 2`; **`flags == 0`** (v0 rejects any flag bit set on a request); `wire_quant_scheme == 0`;
`activation_dtype` and `hidden_dim` match `describe`; `0 < n_tokens <= max_tokens_per_request`
(default 8192); `0 < n_assignments <= max_assignments_per_request` (default 65536);
`n_assignments <= n_tokens * router_top_k`.

Frame-count and size checks: exactly 5 frames; the multiplications
`n_tokens*hidden_dim*element_size` and `n_assignments*4` must not overflow `u64` (**checked
before allocation**); and each frame's byte length must equal its computed size.

Per-assignment semantic checks: `token_idx[i] < n_tokens`; `expert_id[i]` is in this
Receiver's `loaded_experts[layer_idx]`; `weight[i]` is finite; no duplicate
`(token_idx, expert_id)` pair; `token_idx` is nondecreasing.

**Signed-int32 safety.** The Python Receiver reads the u32 `token_idx` / `expert_id` arrays as
`torch.int32` (PyTorch has no native u32). A wire value with the high bit set becomes negative,
which would slip past a `>= n_tokens` check *and* index from the end of the tensor. The
Receiver therefore rejects negative values explicitly, and **valid v0 `token_idx` /
`expert_id` MUST be `< 2^31`** — far above any realistic batch or expert count, so it is only
a corruption guard.

A validation failure returns an error response with a descriptive message; the Receiver never
throws past the handler and never hangs on bad input.

### 5.7 Pass-type agnosticism (normative)

`expert_compute` has **identical semantics for prefill, decode, and multi-token (MTP /
speculative) decode.** Expert FFN compute is a pure, stateless function of
`(activation, assignments, layer_idx)` — position-independent and pass-independent.
Consequently:

- **There is no pass-type field on the wire, by design.** Pass type is a Seam/Scheduler
  concern, above the wire. A Receiver that behaves differently by inferred pass type is
  non-conformant.
- **A Receiver MUST NOT infer pass type from `n_tokens`.** Decode under MTP carries
  `n_tokens = 1 + n_draft`; prefill carries the engine micro-batch; the values overlap and
  carry no signal.
- **Future pass information, if ever needed, arrives via a `reop_version` bump with a new
  header field — never a repurposed `flags` bit.** The strict-flags rule keeps that door shut.
- **Retry idempotence holds under all pass types**, because Receivers hold no KV cache and no
  sequence state; recomputing a verification batch on retry is exactly as safe as recomputing
  a decode step.

Multi-sequence serving (continuous batching) arrives at REOP as a **larger `n_tokens` on one
intercept**, not as concurrent requests; sequence identity never crosses the wire.

---

## 6. `preload` — fire-and-forget (no-op in v0)

PUSH/PULL, no response. Two frames: the header (`verb = 3`, `request_id = 0`,
`n_assignments` = number of expert IDs) and a flat `u32[n_assignments]` array of expert IDs.
v0's Receiver validates the message (magic/version/`header_size`/zero dimensional fields/frame
count/size) and then discards it; a v1+ Receiver would warm caches via a dummy matmul.

---

## 7. Concurrency, retries, and the one-intercept invariant

### 7.1 One intercept in flight (v0)

v0 runs **at most one intercept in flight**, hence at most one outstanding `expert_compute`
per Receiver socket. **This constraint lives at the Seam** (the callback is synchronous and
the compute graph serializes intercepted ops) and secondarily in REQ/REP's strict alternation
— **it does not live in the wire format.** The protocol is durable to N outstanding requests
per Receiver; v0 simply never creates them. For v0's workload this costs nothing: layer L+1
depends on layer L's output, so consecutive dispatches serialize on data dependencies anyway.

### 7.2 `request_id` (normative)

The Dispatcher assigns `request_id` from a monotonically increasing u64, **one value per
intercepted MoE op**, never reused for a different intercept within a session. All fan-out
Receivers of a single intercept share that one value; response matching is by
`(socket, request_id)`. A timeout-retry deliberately **reuses** the same id — it is the same
intercept. "Opaque" means opaque *to the Receiver* (it echoes, never interprets); it does not
license the Dispatcher to assign carelessly. This makes telemetry correlation trivial: the
Scheduler publishes a telemetry event under the same `request_id`.

### 7.3 Retries and failures

- **Timeout** (no response within the per-intercept deadline): poison and close the REQ
  socket, open a fresh one, resend the *same* request **once**. A second timeout **panics**
  with a clear message (Receiver, layer, expert subset, elapsed). The retry gets a *fresh*
  deadline, so worst-case intercept latency is
  `2 × intercept_timeout_budget + socket_recreate_cost`.
- **Error response** (frame-0 error flag): log frame 1 and **panic immediately** — no retry.
  A well-formed error means the Receiver is alive and reported a real problem; resending would
  reproduce it.

v0 does not failover to other Receivers, does not silently continue, does not log-and-pretend.
"Fail fast and loud" is the contract; timeout-retry-once is the single concession to transient
hiccups (most commonly a Python GC pause on the Receiver).

### 7.4 Deterministic recombine

Responses arrive from multiple Receivers in indeterminate order. **The Dispatcher accumulates
in stable placement-plan Receiver order, regardless of arrival order** — buffering
out-of-order responses until their turn. Without this, floating-point non-associativity makes
the same input produce different outputs across runs, breaking the correctness oracle.

### 7.5 Timeout algorithm

The Dispatcher fans out, then waits on **one per-intercept deadline** via `zmq_poll` over all
outstanding sockets simultaneously — not per-socket serial timeouts (which would make the
worst case `N × timeout`). Per-socket `ZMQ_RCVTIMEO` remains set as a backstop; the
deadline-based poll is the contract.

### 7.6 What is transport policy vs. protocol invariant

**Transport policy** (replaceable without a wire change or version bump): the REQ/REP pattern,
the poisoned-socket retry procedure, the exact poll-loop formulation, the per-socket timeout
backstop. **Protocol invariants** (any transport must satisfy): responses matched by
`(socket, request_id)`; a response for a no-longer-outstanding request is silently discarded
by id lookup; on duplicate responses for one id, the first accepted wins; every request is
self-contained with no cross-request ordering on the wire. These invariants are stated so a
future multiplexed transport (Dispatcher-side DEALER, then Receiver-side ROUTER + worker pool)
inherits a sound design — out of scope for v0, but the wire is already durable to it.

---

## 8. Zero-copy discipline (summary)

The wire is engineered so the hot path makes **no intentional payload-sized copies on
receive, activation handling, or expert-weight access**:

- **Sender (C++):** `zmq::message_t` zero-copy constructor with a **non-freeing** deallocator
  wrapping the `ggml_tensor` data pointer — ggml owns the memory; the tensor must stay alive
  until the send completes (in practice, do not return from the Seam callback until the
  response arrives). Never capture the tensor by reference in the deallocator lambda; ZMQ may
  run it on its IO thread after the enclosing scope returns.
- **Receiver (Python):** `recv_multipart(copy=False)` → `zmq.Frame` objects; `frame.buffer`
  (memoryview) → `torch.frombuffer(..., requires_grad=False)` tensors that share ZMQ's memory.
  Hold the frames in scope until the backend returns. Backends MUST NOT mutate activation or
  assignment tensors (a convention, not a PyTorch guarantee).
- **The one documented exception is the response:** v0 performs a single explicit `.tobytes()`
  materialization of the output and hands the immutable `bytes` to `send_multipart`. This frees
  the `out` buffer for immediate reuse and dodges an entire class of async-send lifetime bugs.
  Zero-copy response send is a post-v0 option gated on a `MessageTracker` / buffer-pool proof.

The normative spec enumerates twelve known traps (`bytes(frame)` copies, `memoryview.tobytes()`
copies, `recv_multipart()` without `copy=False` copies, bf16+numpy regressions, and so on) and
the `tracemalloc` / `perf` verification methods; this rendition defers to it for the full list.

---

## 9. Version and error registries

**Wire version.** `reop_version` is the protocol version; v0 ships **1**, and
`supported_reop_versions` (reported in `describe`) is `[1]`. **Evolving the wire is a version
bump**, not a repurposed field: adding fields to an existing verb requires a bump; adding a new
verb does not (an unknown verb is answered with an error frame). The `header_size` field is the
forward-compatibility mechanism (future peers may append fields); **v0 rejects any
`header_size != 40`.** `flags` bits 1–15 are reserved — **v0 senders write zero, v0 receivers
reject any non-zero bit other than bit 0** (the response-only error flag). Permissive flag
acceptance is the anti-pattern the strict rule exists to prevent.

**Errors on the wire.** There is no numeric error registry; a REOP error is **frame-0 flags
bit 0 set + frame-1 UTF-8 message** (`<= 1024` bytes), for both `describe` and `expert_compute`.
The Dispatcher MUST NOT throw a secondary exception if that frame fails UTF-8 decode — it falls
back to a hex preview of the first 64 bytes. Receiver error frames are **terminal**: the
Dispatcher panics, it does not retry them (see §7.3).

### Frame-layout quick reference

| Verb | Direction | Frame 0 | Frame 1 | Frame 2 | Frame 3 | Frame 4 |
|------|-----------|---------|---------|---------|---------|---------|
| `describe` req | D→R | header | — | — | — | — |
| `describe` resp ok | R→D | header (flags=0) | YAML body | — | — | — |
| `describe` resp err | R→D | header (bit0=1) | UTF-8 error | — | — | — |
| `expert_compute` req | D→R | header | activation `[n_tokens, hidden_dim]` | token_idx `u32[n]` | expert_id `u32[n]` | weight `fp32[n]` |
| `expert_compute` resp ok | R→D | header (flags=0) | output `[n_tokens, hidden_dim]` | — | — | — |
| `expert_compute` resp err | R→D | header (bit0=1) | UTF-8 error | — | — | — |
| `preload` req | D→R | header | expert IDs `u32[n]` | — | — | — |

---

*The byte-exact source of truth is the normative `reo-p` specification. This public rendition
tracks it faithfully; where the two ever disagree, the normative tables win. See the companion
[ff-seam-wire (FFSW)](ff-seam-wire.md) document for the control-plane protocol that provisions a
session and streams telemetry.*
