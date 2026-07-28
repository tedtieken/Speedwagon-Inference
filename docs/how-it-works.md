**machine written, not yet human edited**

# How Speedwagon works

Written for someone who has run llama.cpp but has never read an inference paper.
It explains the one idea the whole project turns on — **intercept the routed-expert
compute, ship exactly that, keep everything else put** — and then walks the diagram,
the bandwidth arithmetic, the correctness story, and the honest cost.

If you just want to run it, go to the [quickstart](quickstart.md). This page is the
"why and how."

---

## The 30-second version

A **Mixture-of-Experts (MoE)** model is mostly a big pile of "expert" feed-forward
(FFN) weights, but for any single token the router only switches on a **few** of them
(the *top-k*). The rest of the model — attention, the KV cache, the router itself, the
dense layers, sampling — is comparatively tiny and runs every token.

Speedwagon splits the model along exactly that line. It keeps the small, hot,
latency-sensitive part on your **Head Box**, and it strips the routed-expert FFN
weights out onto cheap **Expert Boxes**. At the point in each intercepted layer where
the model would compute its routed experts, a patch (the **seam**) intercepts that one
sub-computation, ships the token's activation over a wire — the **REOP** protocol — to
a worker that holds the expert weights, and splices the answer back in.

The result is **byte-exact in the proven configuration** — not an approximation, not a
quantization trick. The worker runs the head's *own* ggml kernel on the *same*
quantized weights, so the remote expert is the same math the head would have run
locally. You buy the ability to run a model whose expert tier doesn't fit on your Head
Box; you pay a latency tax for the wire round-trips.

---

## The seam, in one diagram

The seam is a pair of patch points inside the head's forward pass. Everything left of
the wire stays on the Head Box; only the routed-expert FFN of *intercepted* layers
crosses.

```
        HEAD BOX (the hot path stays here)                 EXPERT BOX(es)
  ┌───────────────────────────────────────────┐      ┌──────────────────────────┐
  │  token → embed                             │      │  ff-worker               │
  │    │                                       │      │   ├─ expert shards        │
  │    ▼   ┌───────────────────────────────┐   │      │   │  (this box's slice   │
  │  ┌───────────┐  for each layer:        │   │      │   │   of the experts)    │
  │  │ attention │  ┌─ dense / shared FFN ─┐│   │      │   └─ ggml_cpu lane       │
  │  │ + KV cache│  │                      ││   │      │      (head's own kernel) │
  │  │ + router  │  │   ┌── SEAM ──────────┼┼───┼──────┼──►  compute routed FFN   │
  │  └───────────┘  │   │  intercept? ──┐  ││   │ REOP │      for these expert ids│
  │    │            │   │   yes: send   │  ││   │ wire │            │             │
  │    │            │   │   activation+ │  ││   │◄─────┼────────────┘             │
  │    │            │   │   assignments │◄─┼┼───┼──────┼   result (FFN output)    │
  │    │            │   │   no: run it  │  ││   │      └──────────────────────────┘
  │    │            │   │   locally     │  ││   │
  │    ▼            │   └───────────────┘  ││   │      What crosses the wire per
  │  sampling → next token                 ││   │      intercepted layer per token:
  │                 └──────────────────────┘│   │        out: the token activation
  └───────────────────────────────────────────┘        in:  the routed-FFN result
                                                        (assignments = expert ids +
                                                         weights, computed head-side)
```

The same picture as a flow (renders where Mermaid is supported):

```mermaid
flowchart LR
  subgraph HEAD["Head Box — hot path"]
    A[attention + KV cache] --> R[router: pick top-k experts]
    R --> S{seam:<br/>intercept?}
    S -- no / decline --> L[run expert FFN locally]
    S -- yes / intercept --> OUT[send activation + expert ids/weights]
    IN[splice result back] --> N[next layer / sampling]
    L --> N
  end
  subgraph EXPERT["Expert Box — ff-worker"]
    W[compute routed FFN on shards<br/>head's own ggml kernel]
  end
  OUT -- REOP --> W
  W -- REOP --> IN
```

The head decides *which* experts fire (routing is head-side); the worker only receives
the **final** expert ids + weights and computes their FFN. That is why a model's
routing *scheme* can never break the worker — it never sees the routing, only its
result. See the [lifecycle walkthrough](lifecycle.md) for how a session is brought up
around this, and [two-pass.md](two-pass.md) for the canonical one-head prefill/decode
boundary.

---

## Why expert granularity, not whole-layer offload

The obvious alternative to a fine seam is to offload **whole layers** to another box
(this is roughly what stock llama.cpp's RPC backend does). Both approaches move
*activations*, not weights, across the wire — so why intercept at the expert-FFN
granularity instead of the layer?

Because the expert-FFN is where the weight bulk is, and the seam lets you move **only**
that bulk off-box while keeping the latency-critical hot path (attention, KV cache,
router, dense layers) local. The wire cost per token is set by the **activation size**,
which is tiny and essentially fixed — it does **not** grow with how big the expert
weights are (it grows only 12 bytes per additional selected expert). Here is the
arithmetic on the real, shipped split.

### The numbers (computed from the shipped SmallThinker split)

Using the quickstart donor **SmallThinker-4B-A0.6B** exactly as it ships in
[docs/swarm-templates/same-box-ipc.yaml](swarm-templates/same-box-ipc.yaml) and the
[quickstart](quickstart.md): hidden size `H = 1536`, per-expert FFN width `F = 768`,
`top_k = 4` experts fire per token, `32` routed experts per layer across `32` MoE
layers. The wire carries fp32 activations (`activation_dtype: fp32`). One detail the
file-level `q4_k_m` tag hides: the actual split is **mixed-quant** — 16 layers carry
all-Q4_K experts, and 16 layers carry Q4_K gate/up with a **Q6_K** down projection.
The arithmetic below uses the real per-shard byte counts, per half.

**What crosses the wire, per intercepted layer, per decode token:**

| Direction | Size | Formula |
|---|---|---|
| activation out | 6,144 B | `H × 4 bytes` |
| expert assignments | 48 B | `top_k × 12 B` (token idx + expert id + weight) |
| result back | 6,144 B | `H × 4 bytes` |
| **round-trip payload** | **12,336 B ≈ 12 KB** | + 2 × 40 B REOP headers if you count framing |

That ~12 KB is independent of how *big* the experts are; it grows only 12 bytes per
extra selected expert (`top_k`), which stays negligible at any realistic k.

**What that ~12 KB exercises on the far side.** Per expert the FFN is gate + up + down
= `3 × H × F ≈ 3.5 M` weights — **1,990,656 B** in the all-Q4_K layers, **2,294,784 B**
in the Q6_K-down layers:

| Thing moved per token per layer | Size | vs the 12,336 B wire |
|---|---|---|
| **Speedwagon: the activation round-trip** | ~12 KB | 1× (the baseline) |
| the `top_k = 4` active experts' *weights* | 7.96–9.18 MB | **~650–740×** more |
| the whole layer's expert bank (all 32) | 63.7–73.4 MB | **~5,200–6,000×** more |

The point in one sentence: **the seam ships kilobytes of activation to exercise
megabytes of remote weight, and those weights never move.** They sit pre-staged as
shards on the Expert Box. Summed exactly — 16 layers × 63,700,992 B + 16 layers ×
73,433,088 B — the whole routed-expert bank is **2,194,145,280 bytes**, which is
**equal, byte for byte, to the `Σ memory_footprint_bytes = 2194145280`** that
`ff verify` prints in the [quickstart](quickstart.md)'s own step 6: the arithmetic and
the tool's measured footprint agree exactly. That is the capacity win: ~2.2 GB of
expert tier lives on cheap boxes, and per token you pay only the small, essentially
fixed activation round-trip.

Whole-layer offload can't express this. To distribute the expert tier that way you must
ship the **entire** layer — attention, KV, router, dense, *and* all experts — onto the
remote box, which drags the latency-critical hot path across the wire and forces the
whole layer resident remotely. Speedwagon's own external-validation run found that
stock RPC, which offloads whole contiguous layers, **cannot name "just the routed-expert
FFN of layer L"** at all (see [RESULTS.md](../RESULTS.md), external-validation section).
That capability gap — fine-grained expert-FFN placement vs whole-layer offload — is the
finding.

> *These wire/weight figures are **arithmetic from the shipped split**, not a
> benchmark — corroborated at both ends: the summed bank equals the quickstart's
> tool-printed footprint exactly (above), and on the larger Qwen reference model the
> **computed** one-way activation size (`H = 2048`, `2048 × 4 = 8 KB`) is the workload
> the measured 8 KB RTT probe in [RESULTS.md](../RESULTS.md) was sized to. No REOP
> payload capture is cited here.*

---

## The correctness story, in plain language

Most distributed-inference schemes give you an *approximation* of the single-box answer
— a different kernel, a different precision, "close enough." Speedwagon's core claim is
stronger and narrower:

**In the proven configuration — the same ggml engine on both sides, same CPU precision,
the same quantized weights — the distributed token stream is byte-identical to a local
run.** The worker runs the head's *own* ggml kernel (delegating to stock
`ggml_mul_mat_id` on `ggml_backend_cpu`), so the routed-expert compute is the same math,
not a re-implementation. There is no second numeric kernel to drift out of sync.

How that is checked (the "oracle discipline," in operator terms — full detail in
[verifying-correctness.md](verifying-correctness.md)):

- **The reference is stock llama.cpp** at the pinned commit — never the fork with its
  patches turned "off." The unmodified engine is the oracle.
- **Decline-all == local.** A swarm that keeps every expert head-local (all `decline`)
  stands up the entire control plane but changes no math; its token stream must equal a
  stock local run. That isolates plumbing bugs from seam bugs.
- **Intercept == decline-all == local.** Turn on `intercept` for the remoted layers and
  the decoded token ids must be **identical** to that reference. Equal token streams in
  this same-engine, same-CPU config are a **byte-exact** match — proven on committed
  transcripts (`tests/evidence/todo-2-20g/`, e.g. DeepSeek-V2-Lite decoded through the
  seam byte-identical between compute paths).

Two honesty bounds, kept sharp on purpose:

1. **Byte-exact is a same-precision claim.** The REOP wire is fp32; the guarantee is
   that the distributed fp32 path matches the head's own fp32 path bit-for-bit. Point a
   *different* engine's bf16/fp16 kernel at it and the bar drops to *functional
   near-equality*, measured — a different precision is a different number, honestly
   labeled as such.
2. **Token equality is a canary, not the whole proof.** Matching decoded tokens (argmax)
   is a fast, binary "the plumbing is consistent" signal; the stronger byte-exact
   evidence comes from the dedicated rungs that compare through the production dispatch
   path. It is deliberately coarser than comparing logits, and it is *not* a blanket
   "zero numerical drift" claim across engines or precisions.

---

## What it costs

Speedwagon is a **capacity play, not a speed play.** You spend latency to gain the
ability to run a model your Head Box couldn't hold. Two honest cost figures, both from
[RESULTS.md](../RESULTS.md) and both flagged there as being refined under clinical
conditions:

- **The distributed decode is roughly 2× local latency.** On the reference models the
  all-experts-remote seam landed at **~8–11 tok/s** (combined ≈ 8.6, range 6–11) against
  a local ~19–20 tok/s — about half — while running a ~21 GB model off a ~2.5 GB
  head-resident footprint. That ~5× improvement over the naive early worker is the story;
  the wire round-trips are the price.
- **Same-box, the seam tax is small.** Measured against an undistributed floor on one
  machine, distributing a slice of layers cost **~+16–17%** (observed, not an upper
  bound). At batch-1 the per-token cost is **transport-bound** — the round-trip wire and
  framing dominate, and remote *compute* is the small term — so roughly half the
  per-token budget is "distribution tax" (~2×).

> *\*\*\* These tok/s numbers were measured in a **noisy shared-host + network**
> environment (concurrent video calls, network variability, page-cache-sensitive shards)
> and are honest **ranges / mean ± stdev**, not clinical point estimates. Definitive
> isolated-network profiling is planned — see the [roadmap](roadmap.md). Quote them as
> ranges, not guarantees; they are hardware- and model-specific. \*\*\**

The load-bearing consequence: **over the wire, both batch-1 and the batch-K marginal
are transport-dominated** (measured in the deployed topology — 2.5 GbE, one intercept
in flight), so the lever that pays there is the **wire** itself: faster NIC / RDMA /
fewer round-trips, *not* a GPU at the worker — a GPU flattens the compute term but
can't touch the transport term. **Co-located** (same box over local sockets, no wire),
the structure inverts: compute dominates, and that is where GPU/kernel work pays. Two
regimes, two levers — both measured — and that split is what steers the
[roadmap](roadmap.md).

---

## What this is NOT

> - **Not a training or fine-tuning system.** It runs inference on an existing MoE
>   model. Nothing here touches gradients.
> - **Not tensor parallelism.** It does not shard a single matmul across devices to go
>   *faster*. It moves a *whole sub-computation* (the routed-expert FFN) to another box
>   to fit a bigger model. The goal is capacity, and the honest cost is latency.
> - **Not an approximation or a quantization trick.** In the proven same-engine,
>   same-precision config the output is byte-exact, because the worker runs the head's
>   own kernel on the same weights. It does not trade accuracy for distribution.
> - **Not a production serving stack.** It is research-grade: single-stream, single-Head
>   Swarm, no concurrency, no auth on the wire. See the [roadmap](roadmap.md) non-goals.
> - **Not "offload the whole model to a fast box."** The hot path (attention, KV,
>   routing, dense) stays on your Head Box on purpose; only the routed-expert FFN of the
>   layers you choose is remoted.

---

*Terms in **bold** the first time they appear are defined in the
[glossary](glossary.md). For the measured evidence behind every number here, see
[RESULTS.md](../RESULTS.md).*
