# Speedwagon Roadmap — High-Level (Draft 4)

**Status:** Draft 4.
**Scope:** A single-page navigation aid showing what's in v0 (shipping), planned for v1 and v2, deferred but expected, possible for someday-maybe, and explicitly out of scope as won't-do. This document is deliberately high-level; the ten frozen architecture specs are the source of truth for any in-scope item's actual contract.

**Purpose:** keep us tight on feature creep. When a new idea comes up, this is the document we point at to decide which bucket it belongs in — or to confirm we've already decided about it.

Changes from draft 3 (2026-07-03):

- Rename ripple REPO → REOP in forward-looking text (changelog notes retain historical wording).
- "Nine frozen architecture specs" → ten, counting the ff seam wire format (ff_seam_wire_v0_v1.md).
- **Not v0 / Deferred gains MTP execution**, recording the protocol/schema-ready vs engine-execution distinction.
- v2 concurrency and Someday socket-pattern entries cross-reference the recorded reo-p v0v8 migration stages.

Changes from draft 2:
- **Won't-do split into two buckets.** Draft 2's Won't-do conflated permanent architectural rejections with "not v0 / deferred to later" items. That weakens the roadmap: someone seeing "Replicated expert ownership" in Won't-do can argue v2's HA failover (which requires it) is incoherent. Now there's a separate **Not v0 / Deferred** section for things excluded from v0 but allowed/expected later, and **Won't-do** keeps only permanent architectural rejections.
- **Replicated expert ownership moved to v2.** Was in Won't-do (incoherent with v2 HA failover). Now an explicit v2 entry as the prerequisite for HA work, with a Not-v0 note about why v0 enforces exact ownership.
- **HA failover updated to point at v2 replicated ownership, not Someday-maybe.**
- **v0 "500B-class" wording softened.** Was a literal shipping promise; now framed as the north-star aspiration with v0 being the architecture-proof baseline.
- **v0 multi-Lane bullet reframed to Receiver/Box scoping**, avoiding the "Node" framing that risked reintroducing the confusion the describe schema explicitly resolved (Receiver is Box-scoped, not Node-scoped).
- **Synthetic multi-Lane test status made explicit:** test harness exercises ≥3-Lane recombination, but this does NOT mean production v0 accepts multi-Lane swarm.yaml deployments.
- **Dynamic placement v1 disambiguated.** Now explicit: v1 is mid-session expert residency changes within a validated availability model, not just startup-time planning.
- **NVMe fallback wording loosened.** Was "no protocol change required" (too absolute — Backend lifecycle may need v1 extensions). Now: no REPO change expected; Backend contract may need v1 extensions for residency/mmap/prefetch.
- **TLS wording reframed as transport wrapper** rather than implying native ZeroMQ TLS.
- **v0.x hardening bucket added** between v0 and v1 as a drift-control tool for the inevitable post-v0 stabilization work.

The buckets convey priority, not dates:

- **v0** = shipping. The current architecture pack covers it. The Code agent builds it next.
- **v0.x** = stabilization after v0 ships. Bug fixes, test reliability, packaging. No new topology, backend, transport, or placement semantics.
- **v1** = next planned release after v0.x. Concrete enough to enumerate; specs will be drafted after v0 ships.
- **v2** = the release after v1. Direction clear; details depend on what v0/v1 surface.
- **Not v0 / Deferred** = excluded from v0, but possible or expected in later versions. Lives outside the four release buckets because the actual landing version is TBD.
- **Someday-maybe** = we'd take it if it became cheap, or if a specific use case justified the work. No commitment, no specs in flight.
- **Won't-do** = explicit architectural decision against. Listed with brief rationale so we don't relitigate.

---

## v0 — Shipping

The **"500-500-500" north star**: make it plausible to run 500B-class MoE models on low-cost reused hardware at household-scale power (the "$500 e-waste at 500W" target). v0 is the software baseline that proves the distributed MoE path — single inference thread, no dynamic placement, single Expert Backend, token-for-token correctness against stock llama.cpp as the canary. The frozen ship gates (same-Box `ipc://`, remote `tcp://`, 50/50 split) are the actual v0 standard; running 500B-class production workloads is the trajectory the architecture enables, not a v0 deliverable.

- **Modified ff_llama.cpp** as the inference engine, with `LLAMA_SPEEDWAGON` build flag and the Seam, Scheduler, Dispatcher, Planner as new C++ components in the same binary.
- **Selective loading via split GGUF + ghost tensors.** `ff-split` produces `head_ghost` / `head_prefill_local` head files plus per-(layer, expert) shards. Patched GGUF loader gives ghost tensors no backing storage.
- **REOP byte protocol** over ZeroMQ — `ipc://` for same-Box workers, `tcp://` for remote. Verbs: `describe`, `expert_compute`, `preload`. Synchronous REQ/REP. Retry once, panic on second timeout.
- **One Expert Backend kind:** `pytorch_cpu` with dequantize-at-load. All experts resident in memory after preload.
- **Box-scoped Receivers** with Lane Runner fanout/recombination infrastructure built in. **v0 production validation enforces one active Lane Runner per worker Receiver/Box deployment**; multi-Lane production deployment is v1 work. The Receiver's sub-route and combine logic is present from day one and exercised degenerately on the one-Lane case. The §7.1 determinism tests bypass production validation under a synthetic placement to exercise the recombination path with ≥3 Lanes — this is test-harness-only and does NOT mean v0 accepts multi-Lane swarm.yaml in deployment. Exact expert ownership: each `(layer, expert_id)` on exactly one Lane Runner globally.
- **Static placement** via `swarm.yaml` rule expansion. Builder validates against `describe` responses at session start. No mid-session placement changes.
- **Master Planner is a no-op for placement decisions** in v0; the telemetry stream is published but unused.
- **Two-pass development sequence:** `--prefill-local` enabled (decode-only distributed dispatch) and disabled (prefill also distributed).
- **Reference hardware:** Strix Halo as Head Box, M1 Max as remote Expert Box, plus optional workstation.
- **Three ship gates:** single same-Box Receiver over `ipc://`, single remote Receiver over `tcp://`, and 50/50 split across both transports — each token-for-token against stock llama.cpp.

---

## v0.x — Hardening only

Stabilization bucket between v0 ship and v1 work. **No new topology, backend, transport, or placement semantics.** This bucket exists explicitly so that post-v0 implementation discoveries don't sprawl into accidental v1 scope.

In scope for v0.x:
- Bug fixes against the v0 specs and test plan.
- Test reliability improvements (flake reduction, additional coverage within v0's contract).
- Logging cleanup and error-message improvements surfaced during bringup.
- Packaging: CLI ergonomics, build scripts, install instructions, sample swarm.yaml templates.
- Diagnostic bundle export for support/debugging (collecting telemetry + describe responses + relevant config).
- Version compatibility policy: which combinations of `ff_llama.cpp` binary, `ff-worker`, REOP version, swarm.yaml schema, and `.gguf_ff` `file_kind` are supported across v0.x patch releases.

**Not in scope for v0.x:** anything that requires changing the REOP byte protocol, the Expert Backend contract, the describe schema, the ghost tensor patch, or the placement model. Those are v1.

---

## v1 — Next planned

The theme: **observability, storage tiering, and trusted transport**. v0 ships the plumbing; v1 makes the plumbing inspectable, reaches beyond memory, and stops requiring "be on a trusted network" as a deployment precondition.

### Observability
- **Augmented profiling.** Where the time is spent: per-component (Seam, Scheduler, Dispatcher, Receiver, Backend), per-phase (validation, materialization, send, network, compute, recombine, write-back), per-layer. Goal: produce a useful flame-graph-equivalent of a forward pass without manual instrumentation.
- **Expert activation chain tracking.** Cross-layer routing patterns: "layer 2 expert 33 → layer 3 expert 45 in 95% of tokens through this prompt class." Output is data, not policy — feeds into v1 placement algorithms below and into future Master Planner work.

### Storage
- **Multi-Lane-per-Node deployment.** Lift the v0 `len(lanes) == 1` validation rule. Enables heterogeneous memory tiers on a single Node (one Lane in CPU RAM, one on NVMe, one on GPU VRAM) with the Receiver sub-routing assignments to the appropriate Lane. The schema is already a list and the Receiver's fanout/recombine logic is already present from v0 — this is primarily a validation change plus the policy work to decide which experts live in which tier.
- **NVMe fallback for Lane Runners.** A Lane Runner backed by mmap'd NVMe shards instead of fully-resident memory. Slower than in-memory but lets a single Box hold experts that don't fit in RAM. No REOP wire-format change expected. The Expert Backend contract may need v1 extensions for residency state, mmap/cache lifecycle, prefetch hints, and latency/availability reporting — these are Backend-interface evolutions, not REOP evolutions. Most useful in combination with the multi-Lane-per-Node item above (NVMe Lane alongside RAM Lane).

### Optimizations
- **Basic prefill optimizations.** Optimal chunk size sweep — find the sweet spot between latency and throughput on the prefill batch dimension. No custom prefill algorithms; just calibrating what llama.cpp already does.
- **Cross-layer preloading.** Pre-warm expert weights for layer N+1 based on layer N's routing decisions, where the activation-chain data supports the prediction.

### Master Planner v1 (dynamic placement v1)
- **Decode preloading / roster / placement algorithms v1.** The Master Planner stops being a no-op. **Dynamic placement v1 means controlled mid-session expert residency changes within a validated ownership/availability model** — not just startup-time static planning. First-generation policies for which experts to keep resident, which to demote to NVMe (in NVMe-fallback configurations), and which to prefetch. Probably heuristic-driven rather than learned. The activation-chain tracking data is the input. Ownership remains exact (each `(layer, expert_id)` on exactly one Lane Runner at any given moment); what changes mid-session is which Lane Runner holds it and whether it's resident.

### Security & Transport
- **ZeroMQ CURVE authentication for REOP over `tcp://`.** v0 REOP over TCP is plaintext and unauthenticated — explicitly intended for trusted networks or SSH-tunneled deployment, per swarm.yaml v0v3. v1 adds optional ZMQ CURVE keypair authentication for the Dispatcher↔Receiver channel, configurable per-transport in swarm.yaml. Same wire format, just with the CURVE handshake layered on. `ipc://` remains unauthenticated (filesystem permissions are the access control).
- **TLS/mTLS transport wrapper for cross-cluster deployment.** Where CURVE isn't enough (e.g., bridging clusters across organizational boundaries), allow REOP over a TLS/mTLS-wrapped transport — likely via a tunnel, proxy, or alternate transport binding rather than changing the REOP frame format. The intent is to keep cryptography out of REOP itself; the wire protocol stays the same, the encryption lives in the transport layer below it.

---

## v2 — After v1

The theme: **smarter policies, broader backend support, and graceful degradation**. v1 ships the data; v2 uses it more aggressively, handles multiple simultaneous workloads, and stops treating any Receiver failure as session-fatal.

- **Decode preloading / roster / placement algorithms v2.** Whatever the v1 algorithms turn out to need — refined heuristics, possibly learned policies, more sophisticated use of activation-chain data. Specifics depend on what v1 surfaces.
- **Prefill algorithms and optimizations v1.** Custom prefill strategies beyond chunk-size sweeping. Possibly: speculative routing, batched prefill across multiple prompts, prefill-specific expert layouts.
- **Additional Expert Backends.** Concrete candidates: `pytorch_cuda` (NVIDIA GPU workers), `pytorch_metal` (Apple Silicon GPU workers), `ggml_cpu` (lower-overhead CPU alternative to PyTorch). Each is a new `backend_kind` value in the existing Expert Backend interface — no protocol change.
- **Multiple concurrent inference threads.** v0/v1 are single-threaded through the Seam. v2 enables parallel inference requests through a single ff_llama.cpp binary, requiring Seam-internal locking discipline, Scheduler request queueing, and Dispatcher multi-request socket multiplexing. (Transport side pre-mapped: reo-p v0v8 Migration Stages A/B; the Seam-side execution model is the open half.)
- **Replicated expert ownership.** Extend placement from `(layer, expert_id) → lane_name` to `(layer, expert_id) → set<lane_name>` with validation and dispatch policy. Required as the prerequisite for HA failover (next bullet). The describe response schema's coverage check is updated to permit multi-Lane ownership of the same pair; the Dispatcher gets a replica-selection policy.
- **High-availability replica routing and failover.** v0 policy on Receiver failure is retry-once-then-panic-fatally. v2 introduces graceful degradation: when a Receiver dies mid-session, the Dispatcher routes around it to a replica Receiver holding the same `(layer, expert_id)` set without crashing the Swarm. Uses replicated expert ownership (previous bullet) as its prerequisite and a per-dispatch policy for "which replica to try when." Distinct from dynamic placement v1 — failover is reactive routing within a static placement plan that includes replicas, not mid-session plan rewrite.

---

## Not v0 / Deferred

Things explicitly excluded from v0 but allowed or expected in later versions. The landing version (v0.x, v1, v2, or further) is TBD per item. The point of this section is to make clear that these are *deferred*, not *rejected* — someone proposing them mid-v0 should be told "not now," not "never."

- **Dynamic placement.** Reserved in the swarm.yaml schema as `dynamic` mode and rejected by the v0 Builder. v0 uses static placement; the Master Planner ships as a no-op. Landing version: v1 (see Master Planner v1).
- **Replicated expert ownership.** v0 enforces exact ownership: each `(layer, expert_id)` on exactly one Lane Runner globally. Replication requires extending placement to `(layer, expert_id) → set<lane_name>` plus a dispatch policy. Landing version: v2 (prerequisite for HA failover).
- **Production multi-Lane-Runner Receivers.** The Receiver's local fanout/recombine logic exists in v0 and is exercised by synthetic determinism tests, but v0 production validation rejects multi-Lane swarm.yaml. Landing version: v1 (multi-Lane-per-Node deployment).
- **Expert tensor sharding.** Splitting a single expert's tensors across multiple Lane Runners. Requires a different REOP verb shape and recombination model than v0 supports. Landing version: TBD; would be its own design effort.
- **Quantized-weight compute (no dequant-at-load).** v0 dequantizes to `activation_dtype` at load and discards the quantized form. Computing directly on quantized weights is a Backend-internal optimization, not a v0 cross-cutting concern. Landing version: depends on a Backend candidate that makes it cheap; could appear in any v1+ Backend without changing other components.
- **Asynchronous Seam dispatch.** v0 callback is synchronous. Hiding network latency behind unrelated graph compute is a real optimization but requires non-trivial graph-executor changes. Landing version: v2+ if measurement justifies.
- **Cross-platform bit-identical determinism.** v0 determinism is within-platform. Cross-platform bit equality requires dtype-promotion control and BLAS-version pinning, which conflicts with using each platform's preferred math library. Landing version: TBD; possibly addressed in v1+ correctness work, but not as a hard requirement.
- **Better correctness oracles.** Perplexity, KL divergence, cosine similarity, longer-context drift. v0 uses token-for-token match against stock llama.cpp as the directional canary — cheap, binary, catches plumbing bugs. Production-grade correctness rigor lands with v1+ correctness work.

---


- **MTP / multi-token-prediction execution** — the engine executing MTP or NextN heads (and intercepting their routed experts). The layers beneath are already shaped for it: REOP is pass-agnostic (reo-p v0v8); describe v0v5 and ff-split v0v8 carry the MTP block namespace; the Builder rejects MTP placement with an explicit "MTP execution is post-v0" scope error rather than a namespace error (swarm.yaml v0v3). Landing version TBD; gated on upstream llama.cpp MTP execution support (coffee-time research item).
## Someday-maybe

Things we'd take if they became cheap or if a specific use case justified the work. No timeline, no specs in flight, no committed direction.

- **Expert-over-wire.** When the cheaper move is to pull the expert weights back to the Head Box rather than send the activation out to a Receiver. Useful for expert sets that are routed rarely but live on a slow link. Requires REOP additions and a different placement/scheduling regime.
- **Worker Box fully in C.** Replace the Python `ff-worker` with a C/C++ Receiver+Backend stack. Reduces worker memory and startup overhead; trades development velocity for runtime efficiency. Worth doing if Python overhead becomes a measurable bottleneck.
- **Seam in additional inference engines.** vLLM, SGLang, and similar. Each is its own integration project — the REOP byte protocol and Expert Backend contract carry across, but the Seam patch points are engine-specific.
- **Seam in ik_llama.cpp.** Branch of llama.cpp with different optimization choices; would be a parallel fork of the Speedwagon patches.
- **Custom ZeroMQ socket patterns.** v0 uses REQ/REP and PUB/SUB. If specific performance characteristics require it: DEALER/ROUTER for asynchronous request multiplexing, or other patterns. Driven by measurement, not speculation. May get promoted by v2 concurrency work. (Stage A of the recorded migration path, reo-p v0v8 — wire-compatible with v0 Receivers.)
- **Multiple concurrent models.** A single Speedwagon session serving more than one model — e.g., a head Box swapping between Qwen3-30B and another model without restart. Requires session-level model identity to become first-class state rather than session-start invariant.
- **Dashboard / UI for telemetry.** A real-time visualization of the v1 observability data (per-component timing, activation chains, residency state). Only viable after v1 observability ships; v0 and v0.x stay on logs and artifact exports.

---

## Won't-do

Actually decided against. Architectural calls made; relitigation requires a deliberate scoped decision, not a drift.

- **Modify ggml internals.** The `LLAMA_SPEEDWAGON` flag is explicitly designed to avoid this. Reason: every upstream sync would conflict, maintenance burden compounds, and the existing extension points (custom ops, callbacks, host-side graph segmentation) are sufficient. See seam patch points spec §1.
- **Path A — single-file selective loading.** v0 chose Path B (split GGUF + ghost tensors) via ADR. Reason: Path A would have required deeper changes to ff_llama.cpp's tensor loading code path with broader rebase risk against upstream. See v0spec-5v11 §"selective loading."
- **Replace llama.cpp as the v0 head-Box inference engine.** v0 forks llama.cpp as ff_llama.cpp. Reason: llama.cpp is the de facto open-source reference, has the broadest model coverage, and the Speedwagon patches are mergeable as a fork rather than a rewrite. Alternative inference engines live in someday-maybe as parallel Seams (vLLM/SGLang/ik_llama.cpp), not as replacements.

---

## How to use this document

- **New feature request comes in:** does it match an existing bucket? If yes, the answer is "already classified." If no, propose which bucket it belongs in and update the doc.
- **Mid-implementation discovery:** "we found we need X." If X is in v0, fix the relevant spec. If X is in a later bucket, defer. If X isn't classified, classify it before doing the work.
- **External pitches** ("you should support vLLM"): point at the someday-maybe entry, explain it's not refused but not committed.
- **Maintenance:** when v0 ships, v0 items move to a "v0 shipped" list and v0.x becomes the active bucket. Similarly when v0.x and v1 ship. Items in Not v0 / Deferred get promoted into the appropriate release bucket as their landing version becomes concrete. Someday-maybe items may get promoted if they've become cheaper or more justified. **Won't-do items only move out if the underlying architectural call is being revisited — which should be a deliberate, scoped decision, not a drift.** The split between Not v0 / Deferred and Won't-do is what makes that distinction operable.

---

*End of roadmap. The buckets are: shipping (v0), hardening (v0.x), next (v1), after-next (v2), deferred (not v0, landing later), possible (someday-maybe), and decided-against (won't-do). The split between "deferred" and "decided-against" is the key restraint: things in won't-do are settled; things in deferred are scheduled-or-scheduling. The detail level is "what's in vs out," not "how it works." Anything finer-grained lives in specs, not here.*
