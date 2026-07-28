**machine written, not yet human edited**

# Glossary

The dozen terms the rest of the docs lean on, one calibrated paragraph each. If a term
in [how-it-works.md](how-it-works.md), the [quickstart](quickstart.md), or the
[roadmap](roadmap.md) is unfamiliar, it is defined here.

### Head Box (the head)
The machine that runs the inference **hot path** — token embedding, attention, the KV
cache, the router, dense and shared layers, and sampling. Its canonical head file
retains every non-routed component and carries byte-less ghost tensor-info entries for
admitted routed experts; those expert bytes exist once in the complete bank. The head is
latency-sensitive, which is exactly why it stays local while the bulky expert tier is
pushed elsewhere. Everything left of the wire in the seam diagram is the head.

### Worker (Expert Box, `ff-worker`)
A process on an **Expert Box** that holds a slice of the routed-expert weights (its
assigned *shards*) and computes their FFN on demand. It receives a token's activation
plus the *final* expert ids and weights over the wire, runs the head's own kernel on the
matching experts, and returns the result. Workers are brought up manually and held open
for the session; `ff run` verifies and provisions them but does not launch them. A worker
box that only runs GPU/PyTorch lanes needs no C++ build.

### Seam
The pair of patch points inside the head's forward pass where routed-expert compute is
**intercepted**. In a canonical session every routed main-stack MoE layer intercepts;
legacy plans may still carry a local *decline* mode. The seam is the whole idea of the
project: a clean cut that lets the bulky expert weights live off-box while the hot path
stays put.
It is guarded by a build flag (`LLAMA_SPEEDWAGON`) so a flag-off build is stock
llama.cpp.

### REOP (Remote Expert Opinion Protocol)
The hot-path wire protocol (magic bytes ASCII `"REOP"`). It carries, per intercepted
layer per step, the outbound token activation plus expert assignments and the inbound
FFN result — kilobytes of activation, never the megabytes of weight the activation
exercises. It is fp32 on the wire and deliberately pass-agnostic (it does not care
whether it is carrying a prefill batch or a single decode token). One intercept is in
flight at a time in v0.1.

### FFSW (the ff seam / control-plane wire)
The **control-plane** protocol (magic bytes `"FFSW"`), separate from REOP. It is how the
Python control plane provisions a session: plan-sync (pushing the placement plan to the
head and gating inference on its acceptance) and telemetry. Where REOP is the per-token
hot path, FFSW is the once-per-session setup and monitoring channel. It is local-socket
only in v0.1.

### Split (`ff model split`)
The topology-free offline step that reads a complete source `.gguf` and writes one
canonical dense head, a complete routed-expert bank, and deterministic manifest v3.
Separate `dense_head_id` and `expert_bank_id` values identify source+recipe semantics;
per-object hashes bind bytes. Deployment topology and `swarm.yaml` never enter the split.

### Shard
One per-expert file (`.gguf_ff`) produced by the split — the worker's unit of assignment,
carrying one expert's weights plus `frankenfence.*` metadata. Workers load their assigned
shards (repacking quantized tensors for the fast path by default) and hold them resident
for the session. The whole routed-expert bank lives as shards on the Expert Boxes; this
is the "weights that never move" of the bandwidth story in
[how-it-works.md](how-it-works.md).

### Swarm (`swarm.yaml`)
The single declarative contract for a deployment: the model identity and metadata, the
boxes/nodes/lanes, the transport sockets, and the **placement** (which layers intercept,
which experts go to which lane). It is validated fail-fast against the model's own
metadata — any mismatch aborts naming the offending field. A reversible meta-package
binds one swarm's deployment choices to immutable canonical IDs/hashes; changing topology
does not require re-splitting. See the annotated [templates](swarm-templates/).

### Lane
A single compute unit inside a worker Node, declaring a **backend** (`ggml_cpu`,
`pytorch_cpu`, `pytorch_cuda`, `ggml_cuda`, `ggml_vulkan`) and, for device backends, a
`device_id`. Experts are assigned to lanes in the swarm's placement. `ggml_cpu` is the
measured deployed default (raw-quantized shards, repack). Of the GPU lanes, the
same-engine ggml pair (`ggml_cuda`, `ggml_vulkan`) is verified byte-identical to the
native CPU worker at the control-plane level; `pytorch_cuda` is a *different-engine*
lane, held to the in-envelope bar — verified for repeat determinism and functional
near-equality, not byte-equality with the native worker.

### Intercept / Decline
**Intercept** sends a layer's routed-expert FFN over REOP to a worker. **Decline** is
the legacy local-expert mode. Canonical heads do not contain those bytes, so canonical
sessions require complete intercept ownership and reject decline. A worker may be
co-resident with the head without changing this artifact or protocol boundary.

### Canonical prefill/decode
Canonical prefill and decode use one head and bank: prefill dispatches batched
activations and decode dispatches one-token activations. The historical
`--prefill-local` two-head bring-up is legacy/non-canonical; see [two-pass.md](two-pass.md).
