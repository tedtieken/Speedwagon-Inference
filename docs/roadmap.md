**machine written, not yet human edited**

# Roadmap

Speedwagon's bet is simple and a little contrarian: **a lot of useful, cheap compute
is sitting idle in old and second-hand hardware, and the thing that stops you pooling it
for large MoE inference is that the expert weights don't fit — not that the compute isn't
there.** So the project moves *only the routed-expert weights* off the machine you're
running on, over a protocol that ships tiny activations rather than big weights, and
keeps the latency-critical hot path local. Cheap used boxes plus a wire that moves
kilobytes to exercise gigabytes: that is the "why."

This page says what ships today, what is being actively built, what is a longer bet, and
what the project deliberately does **not** try to do. It is written to let you tell what
is **measured** from what is merely **shipped**, **planned**, or an outright **hunch /
speculation** — each item carries one of those labels.

For how any of this works, read [how-it-works.md](how-it-works.md). For the numbers
behind the "measured" labels, read [RESULTS.md](../RESULTS.md).

---

## What v0.1 is (shipped, measured)

The shipped release is the **seam itself**, proven end-to-end:

- **Byte-exact routed-expert distribution.** In the proven configuration — the same ggml
  engine on both sides, same CPU precision, same quantized weights — the distributed
  token stream is bit-for-bit identical to a single-box run, not an approximation. Proven
  on committed transcripts across two architectures (Qwen3.5-A3B and DeepSeek-V2-Lite,
  full-decode byte-exact) plus a third run end-to-end (SmallThinker-4B); two more —
  gpt-oss and nemotron_h-MoE — are proven at the narrower **enabler rung** (a real
  routed-expert layer dispatched to the deployed worker, byte-identical to the
  head-local reference across 3 prompts × 256 tokens), not yet full-decode. *(Measured,
  at the rung stated per model.)*
- **CPU expert workers as the default, with verified GPU lanes.** The measured backend is
  the head's own ggml-Q4 kernel, reachable through `ff-worker` as the `ggml_cpu` backend.
  CUDA and Vulkan lanes (`ggml_cuda`, `ggml_vulkan`, including iGPUs) are **verified**:
  their control-plane end-to-end token stream is byte-identical to the native CPU worker.
  *(Measured; the ~8–11 tok/s headline was taken on CPU — see below.)*
- **A maintainable patch, not a hard fork.** The whole system rides a small, rebaseable
  patch against the pinned llama.cpp — **16 files, +1235/−325** lines, most of it a
  mechanical extraction of upstream's own MoE-FFN builder that rebases with upstream's
  function. Reach tracks llama.cpp's own by construction. *(Measured against the pin.)*
- **A capacity result.** Running the head's own ggml-Q4 kernel remotely took
  all-experts-remote decode from a naive-worker **~1.8 tok/s** (unusable) to **~8–11
  tok/s** (combined ≈ 8.6, range 6–11) — about half of local ~19–20 tok/s — off a
  **~2.5 GB** head-resident footprint for a **~21 GB** model. *(Measured, noisy-host
  ranges — see caveat below.)*
- **The toolchain around it:** offline split into head + per-expert shards, a
  `swarm.yaml` contract validated fail-fast against the model, self-provisioning session
  bring-up (plan-sync gates inference on a sha match), telemetry, and cache-control knobs
  on the worker. *(Shipped; see the [quickstart](quickstart.md) and
  [lifecycle](lifecycle.md).)*

> **The one honesty flag on the headline.** The ~8–11 tok/s numbers were measured in a
> **noisy shared-host + network** environment and are reported as honest ranges (mean ±
> stdev), not clinical point estimates. They are CPU-only and hardware- and
> model-specific (Qwen3.5 / 3.6-A3B on specific dev hardware). Definitive isolated
> profiling is a near-term item below. It is a **capacity play, not a speed play**: you
> trade ~2× decode latency to run a model that wouldn't otherwise fit.

---

## Near (actively planned)

The next work follows one measured fact: **over the wire, decode is
transport-dominated** — at batch-1 *and* in the batch-K marginal, in the deployed
topology — while the **co-located** (same-box, no wire) configuration is
compute-dominated. Two regimes, two levers, both measured; investment follows the
regime.

- **Clinical baselines on isolated hardware.** *(Planned.)* Re-take the seam tok/s on a
  quiet, isolated network to turn the noisy-host ranges into definitive numbers. This is
  the single biggest change to how confidently the performance story can be told.
- **The distribution-path levers the profiling points at.** *(Planned; the wire is the
  measured bottleneck over the network.)* Faster NICs (40–56 Gbps), lower-latency
  transport (RDMA), and above all **fewer round-trips** — the serial per-layer
  round-trips are the structural cost, not raw bandwidth.
- **Multi-box scale-out.** *(Planned.)* v0.1 is a single-Head Swarm you bring up by hand;
  the direction is more Expert Boxes hosting larger expert tiers — the capacity endgame,
  models that categorically don't fit one box.
- **Residency and cache strategy.** *(Planned; first version building on shipped knobs.)*
  A static residency policy as the substrate, then an expert cache above it (hot in VRAM,
  warm in CPU RAM, cold on NVMe), and the measured "move the work vs move the expert"
  decision folded in — serve cold experts where they already live when the wire, not
  compute, is the wall.
- **Toolkit and packaging gaps.** *(Planned.)* Ship the native library with the Python
  wheel so the fast CPU backend doesn't require a source build, and live-load a regular
  `.gguf` instead of requiring pre-split `.gguf_ff` shards.
- **Broaden the verified model set.** *(Planned.)* Execute more MoE architectures
  end-to-end (the loader admits several that aren't yet run here), and extend to a model's
  shared/always-on experts, which currently stay head-local by design.

---

## Later (longer bets)

- **Fused / bespoke kernels for e-waste GPUs — the P100-class thesis.** *(Hunch,
  evidence-shaped.)* The strategic bet the whole project points at: cheap, old,
  written-off accelerators (P100-class and similar) are abundant and nearly free, and a
  seam that already moves only expert compute is the right place to plug in per-device
  fused expert kernels *beneath* the shared graph builder. This pays **where the wire is
  gone or hidden** (co-located workers, or batched compute) — the decomposition shows
  compute dominates once transport is removed. It is a direction, not a committed
  deliverable, and it only earns its keep where measurement shows headroom the shared
  kernels leave on the table.
- **Speculative decode beyond a single head.** *(Speculation; the single-head lever is
  measured, and modest.)* The model's own trained MTP/NextN head is a real but **modest
  ~1.15–1.25×** lever that peaks early and loses past K=2 (measured). Multi-head
  "deep-branched" MTP (tree attention, Medusa/EAGLE-style) is genuinely speculative —
  revisit if batched GPU compute lands strong.
- **Throughput structure.** *(Planned, longer horizon.)* Pipelining and relaxing the
  one-intercept-in-flight rule, and the protocol migration (multiplexing DEALER/ROUTER)
  the wire was designed to absorb — the era that attacks the serial-round-trip ceiling
  itself rather than shortening each trip.
- **A self-serve architecture probe.** *(Speculation — no commitment.)* A
  "confirm-architecture" command that runs a few layers of whatever model a stranger
  brings, local-vs-remote, and reports byte-identical / within-envelope / catastrophic.
  Most of the internals exist as test machinery; productizing the verdict is genuinely
  speculative, not planned.
- **A second inference engine.** *(Speculation.)* The wire protocol is designed to
  be engine-agnostic; that stays an assertion until a second engine speaks it.

---

## Explicit non-goals

These are **deliberately out of scope** — recorded so they stay that way, not oversights.
Lifting any of them is a conscious decision, not a bug fix.

- **Concurrent / multi-user inference.** v0.1 is single-stream by design. Concurrency
  needs the throughput and migration work above as a prerequisite.
- **Dynamic placement.** Placement is a static input you provide; the system does not
  recompute or rebalance the expert layout at runtime in v0.1.
- **Remote MTP placement.** The speculative-decode block belongs head-local, by
  measurement — it is not a candidate to remote.
- **Un-authenticated exposure to hostile networks.** The control-plane channels are
  local-socket only; there is no auth/TLS on the wire yet. Running it across an untrusted
  network is not supported.
- **A production serving stack.** This is research-grade distributed inference. It is not
  a drop-in server, and it does not promise throughput, uptime, or a stable API surface.

---

*Where a summary here is thinner than you want, the shipped specification set (read in
the order the [README](../README.md) gives) is the per-domain authority. This roadmap is
direction, deliberately not a task list.*
