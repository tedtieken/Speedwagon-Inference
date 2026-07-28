# Speedwagon v0 — Architecture Spec (v0spec-5v12)

**Status:** Draft. Internal design doc.
**Changes from v5v9:** cleanup pass for ff-split output file naming — all references to `model-head.gguf` and `model-layer-N-expert-M.gguf` updated to `.gguf_ff` to match the ff-split spec's extension policy (deliverable item 10). Source-GGUF references (the unsplit input to ff-split) correctly retained as `.gguf`. No semantic changes.
**Scope:** Single-Head Swarm. ff_llama.cpp as the v0 Inference Engine. **No SMP — REOP only.** User is responsible for bringing up Expert Boxes manually; `ff run` verifies but does not start. ZeroMQ as the messaging library. The four-layer Head Box stack (Inference Engine, Scheduler, Dispatcher, Planner) is present from v0, with the Planner running in no-op mode (the "human manager" Planning Backend). The Builder is similarly present in stand-in form (user + `ff run` validation). No predictive Planner state, no NVMe spill, no tiering, no split-Head, no GPU Expert Backends, no batched multi-stream serving, no concurrent requests, no work queueing.

v0 proves the seam, REOP, the four-layer Head architecture in degenerate form, the Expert Box's Receiver / Lane Runner split, and the recombine path end-to-end on heterogeneous hardware. It is the smallest thing that runs.


**Changes from 5v10 (2026-07-03):**
- **Protocol renamed REPO → REOP** (Remote Expert Opinion Protocol; pronounce as in REO Speed Wagon). Both collisions fixed at once: ZMQ's REP socket type and git-repository vernacular. Wire magic is ASCII "REOP" — the one wire-visible change, made pre-implementation. `reop_version`, `reop:` transport key, `reop_timeout_ms`, `--reop-socket` follow.
- **§12 wire-format summary de-staled** to the COO/SoA layout; reo-p v0v8 declared source of truth; pass-agnosticism and statelessness named at the architecture level.
- **MTP scope honesty:** out-of-scope bullet now distinguishes engine-execution scope (excluded) from protocol/schema readiness (present: describe v0v5, ff-split v0v8, swarm.yaml v0v3 rejection error).
- **Concurrency framing:** one-intercept-in-flight recorded as a Seam-held constraint; Dispatcher-upgrade mentions cross-reference reo-p v0v8 Migration Stages A/B.
- **ff seam spec has a byte-level source of truth:** ff_seam_wire_v0_v1.md; telemetry payload description updated (full TelemetryRecord, not the minimal triple).
- **§19 open questions pruned:** seven resolved items annotated with their resolving specs; the handoff-API item collapsed into the ff seam wire spec.

**Changes from 5v11 (2026-07-15 — SI-009 ripple):**
- **§2 success-criteria comparison semantics** now point at the test plan’s two-reference fuzzy-canary framework (v0_test_plan v0v8 §1.6): cross-platform token-sha equality was empirically falsified at the pin; token equality remains the sharp same-box and toy criterion; never-PASS-on-fuzz with human-owned disposition. Wording change only — the test plan owns pass/fail, as ever.
---

## 1. Nomenclature

### Synonyms (any acceptable for v0; canonical chosen post-v0)

- **Head Box | Head Node | Attention Box | Attention Node | Controller Box | Controller Node** — the machine hosting the orchestration role.
- **Expert Box | Expert Node | Worker Box | Worker Node** — the machine hosting the expert-compute role.
- **Planner | Residency Planner** — the runtime placement agent.

This document uses **Head Box** and **Expert Box** as the working terms in prose, with the understanding that the slashed alternatives are equivalent until canonical names are chosen.

### Single terms

| Term | Meaning |
|------|---------|
| **Builder** | Bringup component. Singleton per Swarm — runs on the orchestration side, never on participating Boxes. Reads `swarm.yaml`, validates, produces initial placement plan, hands plan to Master Planner. Steps back. Not in hot path. v0: stand-in (user + `ff run`). |
| **Builder Backend** | A pluggable provisioning component the Builder uses to bring up a Box. The Builder may use multiple Builder Backends in parallel (one for SSH-launched local hardware, one for vast.ai, one for a credentials vault, etc.). v0: ships zero functional Builder Backends — bringup is fully manual. |
| **Inference Engine** | The role slot in the Head Box that does attention, dense layers, KV cache, routing, etc. Pluggable. v0 fills the slot with **ff_llama.cpp** (forked llama.cpp). Hypothetical future fills: ff_vllm, ff_sglang, etc. |
| **Seam** | The patched location inside the Inference Engine where the fused MoE op is intercepted. The Seam invokes the Scheduler via in-process C++ function call. Single named location per Inference Engine implementation. |
| **ff seam spec** | The protocol between the C++ hot-path components (Scheduler, Dispatcher, Planner) compiled into the modified ff_llama.cpp binary and the Python Control Plane process. **Not on the hot path.** Two channels, both over ZMQ IPC: (1) a plan-sync channel (REQ/REP) for placement plan updates pushed from the Control Plane to the C++ Planner, and (2) a telemetry channel (PUB/SUB) for per-MoE-op events published by the C++ Scheduler and consumed by the Control Plane.  Byte-level spec: ff_seam_wire_v0_v1.md. |
| **Control Plane process** | The Python process on the Head Box that hosts the Builder and the Master Planner. Runs continuously for the session's lifetime. Communicates with the C++ binary over ff seam spec — pushes the placement plan at startup, subscribes to telemetry from the hot path. Not on the per-MoE-op critical path; can pause, restart, GC without impacting inference. |
| **Scheduler** | C++ component compiled into the modified ff_llama.cpp binary. Called by the Seam via in-process function call. Given the routing decision and the placement plan (read from the C++ Planner), decides which Receivers get which experts. Microsecond timescale. Also publishes per-MoE-op telemetry on the ff seam spec telemetry channel. v0: degenerate static lookup; minimal telemetry payload. |
| **Dispatcher** | C++ component compiled into the modified ff_llama.cpp binary. Owns ZMQ sockets for REOP. Executes the Scheduler's decision: sends `expert_compute` requests, gathers responses, recombines across Expert Boxes, returns the combined tensor to the Seam via in-process return value. Zero-copy throughout — `ggml_tensor` data pointers are wrapped directly in `zmq::message_t` frames with non-freeing deallocators. |
| **Master Planner** | Swarm-level singleton. Lives in the Python Control Plane process. Owns the canonical placement plan. Pushes the plan to the C++ Planner over ff seam spec at session start (and, in v1+, when the plan changes). Subscribes to the telemetry channel. v0: pushes once, then subscribes and prints `(timestamp, layer, expert_ids)` events to the console. Not a no-op; it is the v0 proof that C++ → Python telemetry works end-to-end. |
| **Planner** | Per-Head Box C++ component compiled into the modified ff_llama.cpp binary. Holds the local placement plan, populated from the Master Planner over ff seam spec at session start. Exposes a `lookup()` method that the C++ Scheduler calls during the hot path. v0: receives the initial plan once and serves lookups; no in-session updates. |
| **Planning Backend** | The class implementing the Master Planner's update logic. v0: "human manager static no-op" backend — plan never changes after the initial push. Future backends: Zipf priors, EMA hotness, lookahead prefetch, e-max multinomial solvers. |
| **Receiver** | Front-end process inside an Expert Box. Owns three ZMQ sockets. Receives REOP requests, sub-routes to Lane Runners per the placement plan, combines Lane Runner outputs, sends one combined response. No compute, no placement discretion. |
| **Lane Runner** | A process or thread inside an Expert Box that runs an Expert Backend against a specific subset of expert weights in a specific memory tier. Bound to one Expert Backend and one expert assignment for its lifetime. |
| **Expert Backend** | The class implementing expert FFN compute on a specific hardware target. v0 ships exactly one: `pytorch_cpu`. Each Lane Runner is an instance of one Expert Backend. |

### Cardinality

| Component | Count per Swarm |
|-----------|-----------------|
| Builder | exactly 1 |
| Master Planner | exactly 1 |
| Head Box | ≥ 1 (exactly 1 in v0) |
| Planner | ≥ 1, equal to Head Box count (exactly 1 in v0) |
| Expert Box | ≥ 0 (zero exercised under `--prefill-local`; otherwise ≥ 1) |

| Component | Count per parent |
|-----------|------------------|
| Builder Backend | ≥ 1 per Builder, typically 1 (zero functional in v0) |
| Planning Backend | exactly 1 per Master Planner |
| Inference Engine | exactly 1 per Head Box |
| Control Plane process | exactly 1 per Head Box |
| Seam | exactly 1 per Inference Engine |
| Scheduler | exactly 1 per Head Box (C++, in the ff_llama.cpp binary) |
| Dispatcher | exactly 1 per Head Box (C++, in the ff_llama.cpp binary) |
| Receiver | exactly 1 per Expert Box |
| Lane Runner | ≥ 1 per Receiver |
| Expert Backend instance | exactly 1 per Lane Runner |

**A single Box may host both Head and Expert roles.** The roles are distinct; the underlying machine is one. Same-Box Expert Boxes use `ipc://` transport from the Head's Dispatcher.

**A `--prefill-local` Swarm does not send work to Expert Boxes during prefill.** Expert Boxes declared in `swarm.yaml` are still verified at startup. The Head Box must have the local weights for every layer whose intercept will be declined — see the Seam decline path in section 6.

**In v0, the Master Planner and the per-Head Planner live in different processes and different languages but in the same Swarm.** The Python Master Planner (in the Control Plane process) owns the canonical plan and pushes it to the C++ Planner (in the ff_llama.cpp binary) over ff seam spec at session start. Both are stubs in v0 — the Master Planner pushes once and then just prints incoming telemetry, the C++ Planner serves static lookups — but both exist as real code from v0. Multi-Head Swarms (post-v0) will have a Master Planner syndicating placement state to multiple C++ Planners, one per Head Box. The Scheduler always reads from its in-binary C++ Planner; it never reaches across IPC to the Master Planner during the hot path.

### Builder location

The Builder runs on the orchestration side — in v0, the same Control Plane process as the Master Planner. It does not run on participating Expert Boxes. The Builder is active only at startup; after handing the plan to the Master Planner it goes idle for the session.

### Master Planner physical location

The Master Planner is a Swarm-level singleton but must run somewhere. In v0 (single Head Box) the Master Planner runs in the Control Plane process on the same Box as the C++ binary, with `ipc://` ff seam spec sockets between them. Post-v0, the Master Planner may run on a dedicated Box, with `tcp://` ff seam spec sockets to each Head Box's C++ Planner.

---

## 2. Goal of v0

Run a single-Head Swarm end-to-end with one model loaded, routed experts offloaded to one or more Expert Boxes, attention/dense/shared experts staying on the Head Box. Validate that:

- The four-layer Head stack (Inference Engine, Scheduler, Dispatcher, Planner) hangs together with clean interface boundaries, even when most layers are degenerate.
- The Seam intercepts the fused MoE op cleanly in ff_llama.cpp.
- The Scheduler correctly reads the static placement plan and produces dispatch decisions.
- The Dispatcher partitions, sends, gathers, and recombines correctly.
- The Receiver sub-routes to Lane Runners and combines their outputs before responding.
- REOP works over ZeroMQ on `ipc://` and `tcp://`.
- Heterogeneous transport in a single intercept (some experts local, some remote) recombines correctly across both the Receiver (within Expert Box) and the Dispatcher (across Expert Boxes).
- Output of a distributed run matches output of a single-Box ff_llama.cpp run on the same model, token-for-token — **comparison semantics per the test plan’s two-reference framework (v0_test_plan v0v8 §1.6)**: token equality is the sharp criterion same-box and on toy legs; cross-platform comparison is a quantified report-only canary (cross-platform bit-equality was empirically falsified at the pin, stock-vs-stock); gates never pass on fuzz, and divergent-class gates are satisfied only by explicit human disposition.

A v0 Swarm produces correct tokens. It is not yet fast.

### Success criteria

v0 ships when all three pass:

1. **Head Box + one same-Box Expert Box.** ZeroMQ over `ipc://`. One Lane Runner with `pytorch_cpu` Expert Backend. Token-for-token match against a single-process ff_llama.cpp run on the same Box and model.
2. **Head Box + one remote Expert Box.** ZeroMQ over `tcp://`. One Lane Runner with `pytorch_cpu`. Token-for-token match against the same-Box reference.
3. **50/50 split: one same-Box Expert Box (`ipc://`) + one remote Expert Box (`tcp://`).** Half the experts on each. Per-layer dispatch fans out to both Receivers, the Dispatcher recombines across heterogeneous transports. Token-for-token match against the same-Box reference.

### Development sequence

The three success criteria are exercised twice:

1. **First pass: `--prefill-local` enabled.** Prefill runs entirely on the Head Box's local kernels; only decode goes through the distributed dispatch path. This is the gentler integration target — exercises the seam and REOP under decode-only traffic with `n_tokens=1` activations.
2. **Second pass: `--prefill-local` disabled.** Prefill also goes through the distributed dispatch path with `n_tokens >> 1` activations. Validates that the REOP multi-token shape works in practice, not just in spec.

The protocol shape supports `n_tokens >= 1` from day one. The development sequence reflects pragmatism: get decode right first, then exercise the protocol's batched-activation path. Whether `--prefill-local` remains as a long-term operational mode or becomes a v0-only development convenience is an open question — prefill and decode have meaningfully different physics, and the right long-term strategy may treat them differently.

### Correctness language

Token-for-token match between distributed and single-process runs is the v0 **directional canary** — a fast, binary signal that the plumbing is consistent. It is not a comprehensive correctness oracle. Numerical noise (order-of-summation, dtype rounding) makes exact match brittle as a long-term metric.

Deferred to future work: perplexity comparison, KL divergence between distributions, cosine similarity of hidden states across runs, longer-context drift analysis. These give a more honest picture of "is the distributed run producing the same model behavior" than per-token argmax equality.

v0 uses the canary because it's cheap and catches plumbing bugs early. Production correctness criteria will be more rigorous and arrive with the v1+ work.

v0 does not exercise multi-Lane-Runner Expert Boxes. The Receiver-as-orchestrator role is present from v0, but every Expert Box has exactly one Lane Runner. The Receiver's sub-route and combine logic operates degenerately on one Lane Runner.

---

## 3. The Head Box stack

The Head Box hosts two cooperating processes:

- **The ff_llama.cpp binary** (C++) runs the entire hot path. The Inference Engine code (forked llama.cpp) does attention, KV cache, routing, top-k selection, and the local MoE kernel for declined layers. The Seam intercept and three new C++ components — Scheduler, Dispatcher, Planner — are compiled into the same binary. The Seam invokes the Scheduler via in-process C++ function call. The Dispatcher owns ZMQ sockets directly and fires REOP requests to Expert Boxes. Zero-copy is natural because activation data stays in `ggml_tensor` buffers all the way to the wire.
- **The Control Plane process** (Python) runs alongside the C++ binary for the session's lifetime. Hosts the Builder (active only at startup) and the Master Planner (active for the whole session). Communicates with the C++ binary over ff seam spec — a low-frequency plan-sync channel and a real-time telemetry channel. **Not on the hot path.** The Control Plane can pause, GC, restart, or run arbitrary Python without affecting inference latency.

The hot path is one IPC hop: C++ Dispatcher → Receiver (over `ipc://` for same-Box Expert Boxes, `tcp://` for remote). The ff seam spec sockets between C++ and Python are not on the hot path.

```
┌──────────────────────────────────────────────────────────────────────────┐
│                              Head Box                                    │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  ff_llama.cpp binary (C++, modified)                               │  │
│  │                                                                    │  │
│  │   Inference Engine (forked llama.cpp)                              │  │
│  │     attention, dense, KV cache, shared experts,                    │  │
│  │     router/gate, top-k selection,                                  │  │
│  │     local kernel for declined layers                               │  │
│  │     ──── Seam (C++ function call to Scheduler) ────                │  │
│  │                                                                    │  │
│  │   Scheduler (C++)                                                  │  │
│  │     reads placement plan via Planner.lookup()                      │  │
│  │     returns dispatch plan to Dispatcher                            │  │
│  │     publishes (timestamp, layer, expert_ids) on telemetry          │  │
│  │     v0: static lookup; minimal telemetry payload                   │  │
│  │                                                                    │  │
│  │   Dispatcher (C++)                                                 │  │
│  │     owns ZMQ REOP sockets (one set per Receiver)                   │  │
│  │     fans out expert_compute requests                               │  │
│  │     gathers responses, recombines, returns to Seam                 │  │
│  │     zero-copy via zmq::message_t with non-freeing deallocator      │  │
│  │                                                                    │  │
│  │   Planner (C++)                                                    │  │
│  │     holds local placement plan                                     │  │
│  │     exposes lookup() to Scheduler                                  │  │
│  │     accepts plan updates via ff seam spec plan-sync channel        │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│         ▲                            │                                   │
│         │ plan-sync (REP socket)     │ telemetry (PUB socket)            │
│         │  ZMQ IPC                   │  ZMQ IPC                          │
│         │                            ▼                                   │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  Control Plane process (Python)                                    │  │
│  │                                                                    │  │
│  │   Master Planner                                                   │  │
│  │     pushes initial plan to C++ Planner (REQ side of plan-sync)     │  │
│  │     subscribes to telemetry (SUB socket)                           │  │
│  │     v0: prints (timestamp, layer, expert_ids) to console           │  │
│  │     v1+: runs Planning Backend, recomputes plan, pushes updates    │  │
│  │                                                                    │  │
│  │   Builder                                                          │  │
│  │     reads swarm.yaml, validates, constructs placement plan         │  │
│  │     hands plan to Master Planner at session start                  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│                                       │                                  │
└──────────────────────────────────────────────────────────────────────────┘
                                        │ REOP sockets (per Receiver)
                                        │ owned by C++ Dispatcher
                                        ▼
                                (to Expert Boxes —
                                 Python Receivers + Lane Runners)
```

### One IPC hop on the hot path

Every intercepted MoE op crosses one ZMQ boundary: C++ Dispatcher → Receiver. That's it. The Seam→Scheduler→Dispatcher→Planner traffic inside the C++ binary is all in-process function calls and `std::unordered_map` lookups — no IPC, no serialization, no Python.

The C++ Scheduler also publishes a small telemetry frame on a ZMQ PUB socket per intercept, but this is non-blocking (the publisher does not wait for subscribers) and runs after the dispatch decision is handed to the Dispatcher. It does not extend the hot path.

### ff seam spec: two channels

The protocol between the C++ binary and the Python Control Plane has two channels, both ZMQ IPC, both off the hot path:

**Plan-sync channel (REQ/REP).** Python Master Planner → C++ Planner. Pushes the placement plan at session start. In v1+, fires when the Master Planner recomputes placement.

**Telemetry channel (PUB/SUB).** C++ Scheduler → Python Master Planner. Real-time stream of per-MoE-op events. v0 events carry the full `TelemetryRecord` fields plus the distinct expert set, per the ff seam wire format spec (ff_seam_wire_v0_v1.md), which is the byte-level source of truth for both channels. v1+ will expand to include latency breakdowns, error rates, and other signals the Planning Backend needs.

v0 keeps both channels minimal — the goal is to prove that C++ ↔ Python communication works end-to-end, not to ship the full telemetry pipeline. The Control Plane's v0 behavior is "push plan once, subscribe to telemetry, print incoming events to console." This is the smallest behavior that exercises the wire. Byte-level layouts for both channels: ff_seam_wire_v0_v1.md.

### Layer responsibilities

| Layer | Timescale | Decides | State |
|-------|-----------|---------|-------|
| Builder | session-start, once | initial placement | swarm.yaml + capabilities |
| Master Planner | ms to s, background | placement over time | hotness models, residency state |
| Planner | ms (syndication) | exposes local snapshot | local copy of placement |
| Scheduler | μs per intercept | per-MoE-op routing | reads from local Planner |
| Dispatcher | μs per intercept | wire mechanics | ZMQ sockets, in-flight requests |

In v0 the Master Planner and the single Planner are the same object. The Planner is no-op (no updates after Builder produces the initial plan), so the local placement view is effectively immutable after bringup. The Scheduler reads from an unchanging structure.

### Why these are separate layers

The decomposition is not over-engineering. Each layer operates on a different timescale, with different information, doing different work:

- **Predictive prefetch, hotness tracking, eviction, multi-Head syndication → Master Planner.** v1+ work. Background, slow, smart, possibly distributed.
- **Local placement queries during the hot path → Planner.** Fast read of locally-cached state.
- **Decline-intercept decisions, anchor experts, top-k-of-n bonus, insurance → Scheduler.** v1+ optimizations. Hot path, fast, reads Planner state, applies policy.
- **DEALER/ROUTER pipelining, RDMA, async dispatch, retry, batching → Dispatcher.** v1+ wire optimizations. Hot path, fast, no policy. The first two steps are already mapped as reo-p v0v8 Migration Stages A (Dispatcher REQ→DEALER, wire-compatible) and B (Receiver ROUTER + worker pool).
- **Capability validation, weight distribution, role assignment, heterogeneous provisioning → Builder + Builder Backends.** v1+ bringup automation.

If these were one component, each future improvement would risk tangling with the others. With clean layer boundaries, improvements stay local.

### Scheduler ↔ Planner interaction

The C++ Planner holds the local placement plan. The C++ Scheduler queries via `Planner.lookup(layer_idx, expert_ids) → list of (Receiver, expert_subset)` — a plain in-process C++ method call. The Planner's internal data structures are private; the lookup method handles any necessary versioning or snapshotting when the plan can be mutated (via plan-sync updates from the Master Planner).

In v0, the plan never changes after the initial push from the Master Planner, so `lookup` is a `std::unordered_map` access with no synchronization needed. v1+ will add concurrency machinery (versioned snapshots, RW lock, or lock-free read) as the Master Planner starts updating the plan during the session.

### Master Planner ↔ Planner: plan-sync over ff seam spec

The Python Master Planner (in the Control Plane process) owns the canonical placement plan. The C++ Planner (in the ff_llama.cpp binary) holds a local copy that the Scheduler reads from.

Synchronization happens over the ff seam spec plan-sync channel:

- At session start, the Master Planner pushes the initial plan to the C++ Planner over a ZMQ REQ socket. The C++ Planner installs it and replies "applied, version 1."
- In v0, that's it. No further updates.
- In v1+, the Master Planner pushes updates whenever the Planning Backend recomputes placement. The C++ Planner installs each update atomically (likely via versioned snapshot) and replies with the new version number.

**The Scheduler never reaches across IPC to the Master Planner.** All hot-path lookups are against the in-process C++ Planner. This is the architectural invariant that keeps hot-path latency bounded regardless of how smart the Master Planner becomes.

### Builder → Master Planner handoff

At session start, the Builder reads `swarm.yaml`, validates it, constructs the placement plan in memory, and hands it to the Master Planner. The Master Planner then pushes the plan to the C++ Planner over ff seam spec plan-sync. After this, the Builder is idle for the session.

In v0: `ff run` launches the Control Plane process, which runs the Builder logic to parse `swarm.yaml` and build the plan, then instantiates the Master Planner with that plan. The Master Planner connects to the C++ binary's plan-sync REP socket and pushes the plan. The Master Planner then subscribes to the telemetry channel and enters its main loop (which in v0 is "receive telemetry event, print to console, repeat").

---

## 4. Bringup model: manual

v0 has no automated bringup. The user is responsible for:

1. Running `ff-split` against the source GGUF to produce `model-head.gguf_ff` and per-(layer, expert) shards.
2. Distributing shards to Expert Boxes (or providing a shared filesystem).
3. Starting each `ff-worker` manually with appropriate flags.
4. Running `ff` on the Head Box, which reads `swarm.yaml`, validates, and proceeds.

### `ff` command surface

- **`ff split --source model.gguf --manifest swarm.yaml --out /path/to/shards/`** — Runs the offline split, producing `model-head.gguf_ff` and per-(layer, expert) shards based on the layer intercept manifest derived from `swarm.yaml`. Run once before bringup.
- **`ff run --config swarm.yaml`** — Builder validates `swarm.yaml`, queries each Receiver via REOP `describe`, hands plan to Master Planner, starts Scheduler and Dispatcher, runs inference.
- **`ff run --config swarm.yaml --prefill-local`** — Head Box runs prefill against its local kernels; only decode goes through the distributed dispatch path. Expert Boxes in `swarm.yaml` are still verified at startup. Requires `ff-split` to have been run with the corresponding manifest (which keeps all routed expert weights in `model-head.gguf_ff`).
- **`ff verify --config swarm.yaml`** — Verification step alone, no inference start.

`ff` does not start, stop, or modify Expert Boxes.

### `ff-worker` invocation

The user starts an Expert Box like:

```
ff-worker \
  --expert-shard-root /path/to/shards/ \
  --experts "layer=3-60,ids=0-127" \
  --expert-backend pytorch_cpu \
  --management-socket tcp://0.0.0.0:5555 \
  --preload-socket    tcp://0.0.0.0:5556 \
  --reop-socket       tcp://0.0.0.0:5557
```

The Lane Runner loads only the per-(layer, expert) shards covered by `--experts` from `--expert-shard-root`. It does not load `model-head.gguf_ff` — the Head Box owns that. The user is responsible for making the relevant shards reachable on the Expert Box (file copy, shared filesystem, symlinks — operational choice).

For same-Box Expert Boxes, addresses use `ipc://`.

---

## 5. `swarm.yaml`

The user-authored description of the Swarm. No magic — every socket address explicit, every expert assignment explicit. Conceptually:

```yaml
model:
  source_path: /path/to/model.gguf      # original GGUF, used by ff-split
  head_path:   /path/to/model-head.gguf_ff # what the Head Box loads
  expert_shard_root: /path/to/shards/   # where Lane Runners find their shards
  identity: <hash or model+quant tag>

head:
  intercept_layers: [3, 4, ..., 60]
  decline_layers: [0, 1, 2]

expert_boxes:
  - name: mac
    sockets:
      management: tcp://expert-box.example:5555
      preload:    tcp://expert-box.example:5556
      reop:       tcp://expert-box.example:5557
    lane_runners:
      - expert_backend: pytorch_cpu
        holds:
          - layers: [3-60]
            expert_ids: [0-127]
  - name: same_box
    sockets:
      management: ipc:///tmp/ff-worker-local-management.sock
      preload:    ipc:///tmp/ff-worker-local-preload.sock
      reop:       ipc:///tmp/ff-worker-local-reop.sock
    lane_runners:
      - expert_backend: pytorch_cpu
        holds:
          - layers: [3-60]
            expert_ids: [128-255]
```

The Builder reads this file, validates internal consistency (every routed expert in every intercepted layer has exactly one home, no overlap, full coverage; every declined layer's expert weights are present in `model-head.gguf_ff` as required by `ff-split`), queries each Receiver via `describe`, and constructs the placement plan handed to the Master Planner.

---

## 6. The Seam

The Seam is the patched location in the Inference Engine where the fused MoE op is intercepted. In v0 this lives in ff_llama.cpp at the `-cmoe` / `-ncmoe` code path.

The Seam invokes the Scheduler via in-process C++ function call. The Scheduler, Dispatcher, and Planner are compiled into the same modified ff_llama.cpp binary as the Inference Engine. No IPC, no serialization, no language boundary on the hot path between the Seam and its co-located orchestration components.

Patches required:

1. **Ghost tensor loader patch.** When ff_llama.cpp's loader encounters a request for a routed expert tensor (`blk.*.ffn_*_exps.weight` and friends) that is absent from `model-head.gguf_ff` because `ff-split` stripped it, the loader instantiates a `ggml_tensor` with the architecturally correct shape but `data = nullptr`. The compute graph builds normally; segfaults are prevented by the Seam ensuring those tensors are never actually read. See section 13 for the full mechanism.
2. **MoE op intercept.** The fused MoE op's compute function calls into the C++ Scheduler if intercept is enabled for this layer (and not in `--prefill-local` during a prefill invocation). The Scheduler returns a dispatch plan to the Dispatcher; the Dispatcher executes it over REOP and returns a combined output tensor; the Seam writes the combined tensor into the op's output. **In the intercept path, the local kernel is bypassed entirely, so the ghost tensor's `nullptr` data pointer is never evaluated.** If the intercept declines, the local kernel runs as upstream against locally-resident weights (which `ff-split` preserved in `model-head.gguf_ff` for declined layers).
3. **Routing access.** The Scheduler needs the post-norm activation and the top-k routing decision. The patch exposes routing as a separately-callable step inside the C++ code so the Scheduler receives indices and weights as inputs alongside the activation. All in-process; no serialization.

The Seam's contract: it either runs the local kernel (decline path, against fully-resident weights) or hands `(activation, routing_decision, layer_idx)` to the in-process C++ Scheduler, receives a combined expert output tensor back through the Dispatcher, and writes that into the op's output tensor (bypassing the ghost tensor).

### Decline path weight requirement (explicit)

The decline path runs the local upstream kernel. **That means the Head Box must have the local expert weights loaded for every declined layer.** This is guaranteed by `ff-split`: routed expert weights for declined layers are preserved inside `model-head.gguf_ff` rather than stripped into per-expert shards. The Builder validates this invariant at startup: every layer in `swarm.yaml`'s `decline_layers`, and every layer if `--prefill-local` is set, must correspond to expert tensors actually present in `model-head.gguf_ff`. A `swarm.yaml` that declines a layer whose experts were stripped is rejected with a clear error before any inference starts.

In practical terms: when running with `--prefill-local`, `ff-split` must be invoked with a manifest that keeps all routed expert weights in `model-head.gguf_ff`. When running without `--prefill-local`, `ff-split` keeps only those expert tensors needed for explicitly declined layers in `model-head.gguf_ff` and strips the rest into shards for Lane Runners.

---

## 7. The Scheduler

The Scheduler is a C++ component compiled into the modified ff_llama.cpp binary. It is called by the Seam via in-process function call. Per intercept:

1. Receive `(activation, routing_decision, layer_idx)` from the Seam as a function argument. `activation` is a `ggml_tensor*` with shape `[n_tokens, hidden_dim]` where `n_tokens >= 1`. No copy, no serialization.
2. Call `Planner.lookup(layer_idx, routing_decision.expert_ids)` — a C++ method on the in-process Planner.
3. Partition the routing decision by Receiver per the lookup result.
4. Hand the dispatch plan (a small struct describing per-Receiver expert subsets) to the Dispatcher.
5. Publish a telemetry event `(timestamp, layer_idx, expert_ids)` on the ff seam spec telemetry PUB socket. Non-blocking; if no Control Plane subscriber is connected, the message is dropped per ZMQ's default PUB semantics. Telemetry publish runs after the Dispatcher has been handed the dispatch plan and does not extend the hot path.

In v0 the Scheduler is conceptually:

```cpp
DispatchPlan Scheduler::dispatch_decision(
    const ggml_tensor* activation,
    const RoutingDecision& routing,
    int layer_idx
) {
    DispatchPlan plan = planner.lookup(layer_idx, routing.expert_ids);
    publish_telemetry(now(), layer_idx, routing.expert_ids);
    return plan;
}
```

No policy work in v0 beyond reading the static plan. The interface boundary is the C++ method signature; v1+ policy work (decline policy, anchor experts, top-k-of-n bonus, insurance) extends `dispatch_decision` without changing its signature.

### Telemetry payload in v0

The v0 telemetry payload is minimal: timestamp, layer index, expert IDs that were routed. Encoded as a packed binary frame; exact byte layout in the ff seam spec protocol document. The v0 Control Plane subscribes and prints each event to console.

This is intentionally small. The point of v0's telemetry is not to capture everything — it is to prove that the C++ → Python pub/sub wire works end-to-end. v1+ will expand the payload with per-Receiver dispatch latencies, recombine latency, error rates, and other signals the Planning Backend consumes.

---

## 8. The Dispatcher

The Dispatcher is a C++ component compiled into the modified ff_llama.cpp binary. It executes the Scheduler's dispatch plan on the wire:

1. Receive dispatch plan from the Scheduler as a function argument. In-process, no IPC.
2. For each `(Receiver, expert_subset)` pair: send REOP `expert_compute` request via the Receiver's REOP socket. The activation tensor's data is wrapped in a `zmq::message_t` via `cppzmq`'s buffer constructor with a non-freeing deallocator — the underlying memory is owned by ggml's compute graph and lives for the duration of the op. No copy.
3. Wait on all outstanding responses, subject to timeout (see below).
4. Sum per-Receiver expert outputs into a single combined tensor. The output tensor is the Seam's MoE op output buffer; per-Receiver responses are summed directly into it as they arrive, no intermediate allocations.
5. Return control to the Seam (in-process). The Seam sees the output tensor populated and continues the graph.

The Dispatcher owns:
- The set of ZMQ sockets (one management, one preload, one REOP) per Receiver.
- The request/response correlation (via REOP request IDs).
- The recombine logic across Expert Boxes (summation).
- Timeout handling on all REQ sockets.
- Zero-copy buffer management on send and receive — see the REOP byte spec for the concrete patterns.

The Dispatcher does not own:
- Placement decisions (Scheduler's job).
- Policy (Scheduler's job).
- Per-Receiver sub-routing (Receiver's job).
- Telemetry publishing (Scheduler's job in v0).

### Timeouts and failure handling

REQ/REP in ZMQ is strictly synchronous: a hung Receiver, a dropped connection, or a Python GC pause on the Receiver side will block the Dispatcher indefinitely if no timeout is set. v0 mandates aggressive timeouts on every REQ socket:

- `ZMQ_RCVTIMEO`: set to a value tuned for the deployment's expected per-request latency budget (default candidate: ~5x the observed p99 latency on the slowest configured Lane Runner, with a hard floor on the order of 100ms for early development).
- `ZMQ_SNDTIMEO`: similar, lower bound on the order of 10ms (sends should be fast — they're going into the OS socket buffer).

On timeout, the Dispatcher does not retry, does not failover, does not silently continue. It panics with a clear error message identifying:
- The layer index that timed out
- The Receiver name (per `swarm.yaml`) that failed to respond
- The expert subset that was being requested
- The elapsed time before timeout

The session ends. The user investigates. v0 is allowed to be brittle here; "hangs forever" is unacceptable, but "fails fast and loud" is fine. v1+ adds retry and failover policy.

Recombination is always performed by the Dispatcher, even in the degenerate single-Receiver case.

---

## 9. The Planner and Master Planner

The Master Planner is a Swarm-level singleton in the Python Control Plane process. The Planner is a per-Head-Box C++ component in the modified ff_llama.cpp binary. They communicate over the ff seam spec plan-sync channel.

### Master Planner (Python, Control Plane process)

- Owns canonical placement state.
- Hosts the Planning Backend, which (post-v0) runs `update()` as a low-priority background task.
- Pushes the placement plan to the C++ Planner over ff seam spec plan-sync at session start.
- Subscribes to the ff seam spec telemetry channel.
- v0: pushes once, subscribes, and prints incoming telemetry events to console. Planning Backend is no-op (no in-session updates).

### Planner (C++, in the ff_llama.cpp binary)

- Holds the local placement plan, populated from the Master Planner over plan-sync at session start.
- Exposes `lookup(layer_idx, expert_ids) → list of (Receiver, expert_subset)` to the Scheduler. In-process C++ method call.
- Listens on the plan-sync REP socket for incoming plan updates (v1+).
- v0: receives the plan once at session start, then serves static lookups. No in-session updates.

### Planning Backend (in the Master Planner)

- Implements the placement-update logic.
- v0 ships "human manager static no-op" — the Master Planner doesn't compute updates; it just holds whatever plan the Builder produced.
- Future Backends: Zipf priors, EMA hotness, lookahead prefetch, e-max multinomial solvers.

### Concurrency

When the Master Planner becomes capable of runtime mutation (v1+), the Planning Backend runs as a low-priority background task in the Python Control Plane, computing new plans without blocking. Each new plan is pushed to the C++ Planner over plan-sync. The C++ Planner installs each update atomically (likely via versioned snapshot or RW-lock) such that the Scheduler's hot-path `lookup()` always sees a consistent view.

In v0 none of this concurrency matters — the C++ Planner receives the plan once and never sees an update. `lookup()` is a `std::unordered_map` access with no synchronization needed.

---

## 10. The Builder

The Builder runs once at session start inside the Python Control Plane process. It reads `swarm.yaml`, validates it, queries each Receiver via REOP `describe`, and constructs the placement plan. It hands the plan to the in-process Master Planner, which pushes it to the C++ Planner over ff seam spec plan-sync. After this handoff, the Builder is idle for the session.

The Builder may use one or more **Builder Backends** to provision Boxes. Each Builder Backend is a pluggable provisioning component — one might SSH-launch local hardware, another might spin up vast.ai instances, another might fetch credentials from a vault. The Builder coordinates them; the Builder Backends do the actual provisioning work.

In v0 there are zero functional Builder Backends — bringup is entirely manual.

---

## 11. The Expert Box: Receiver and Lane Runner

### Receiver

The Receiver is the orchestration process inside each Expert Box. Responsibilities:

- Bind three ZMQ sockets (management, preload, REOP) at the addresses given on the command line.
- Maintain the sub-route table built at startup from the Lane Runner / expert assignment configuration.
- For each REOP `expert_compute` request: look up the Lane Runner(s) for the requested `(layer, expert_subset)`, fan out, await all Lane Runner responses, sum into a single tensor, send one REOP response back to the Dispatcher.
- For `describe` requests: respond with the Expert Box's identity, model identity, expert holdings, Lane Runner inventory, Expert Backend types, supported activation dtypes, supported quant schemes, REOP version.
- For `preload` requests: v0 no-op.

Non-responsibilities: no compute, no placement decisions, no autonomous loading.

The Receiver always combines Lane Runner outputs before responding — even in the degenerate single-Lane-Runner case. From the Dispatcher's perspective, every Receiver returns one combined tensor per request.

### Lane Runner

A Lane Runner is one instance of one Expert Backend, holding a specific subset of expert weights in a specific memory tier on a specific execution resource. Bound to its Expert Backend and weight assignment for its lifetime.

Responsibilities:
- Load assigned expert weights at startup.
- Given `(activation, expert_indices_subset, weights_subset)`: compute the weighted expert FFN output for its subset and return.
- Report readiness to the Receiver.

Non-responsibilities: no networking, no placement decisions, no cross-Lane-Runner coordination.

### Process model for v0

The Receiver and the single Lane Runner live in one process in v0, communicating via in-process function call. The interface is designed as if they were separate processes (signature: `compute_experts(activation, indices, weights) → output`), so v1+ can split them without restructuring.

---

## 12. Remote Expert Opinion Protocol (REOP)

REOP is the only protocol in v0. High-frequency, packed binary, latency-critical. Built on ZeroMQ.

The name avoids two collisions at once: REP is a ZeroMQ socket type this very spec discusses constantly, and REPO reads as a git repository in a project whose working vocabulary is full of them. REOP — the Remote Expert Opinion Protocol — sidesteps both. Pronounce as in REO Speed Wagon: the speed wagon protocol. The wire magic is the 4-byte ASCII string "REOP".

### Verbs

- **`describe`** — Verification. Dispatcher → Receiver, REQ/REP, management socket. Used by Builder at startup.
- **`expert_compute`** — Hot path. Dispatcher → Receiver, REQ/REP, REOP socket. Activation + routing subset in; combined expert output out.
- **`preload`** — Reserved. Fire-and-forget, PUSH/PULL, preload socket. v0 no-op handler.

### Sockets

| Socket | ZMQ pattern | Verbs |
|--------|-------------|-------|
| management | REP | `describe` |
| preload | PULL | `preload` |
| reop | REP | `expert_compute` |

Dispatcher opens corresponding REQ / PUSH / REQ sockets per Receiver, persistent across the session.

### Transport

- **Same-Box Expert Box:** `ipc://` for all three sockets.
- **Remote Expert Box:** `tcp://` for all three sockets.

The wire format is identical across transports.

### Tensor shapes

REOP supports batched activations from day one. `expert_compute` carries `n_tokens × hidden_size` activations in one contiguous frame plus a COO (coordinate-format) assignment list in structure-of-arrays layout — parallel `token_idx[]` / `expert_id[]` arrays, one entry per (token, expert) pair, grouped by expert on the wire. The Receiver computes each expert's FFN over exactly the token rows assigned to it and returns per-assignment output rows; the Dispatcher recombines them with routing weights on the Head Box. There is no rectangular per-token expert matrix and no padding — top-k is a property of the router's output, not the wire. The byte-level layout of every frame in every verb, the ZeroMQ socket patterns, the zero-copy patterns on both sides, and the known traps are specified in the REOP byte protocol spec (reo-p_v0_v8.md), which is the source of truth for the wire. Two properties worth naming here because they shape everything above: the wire is **pass-agnostic** (identical semantics for prefill, decode, and multi-token decode; no pass-type field exists by design) and **stateless** (each request is a pure function of its frames; retry-idempotence follows).

### Wire format

Multipart ZMQ messages. For `expert_compute`:

1. Header frame (packed binary, fixed layout): REOP version, verb tag, layer index, request ID, n_tokens, hidden_dim, k_subset, quant scheme tag (v0: `none`), reserved bytes
2. Activation frame: `[n_tokens, hidden_dim]`, contiguous, little-endian, model's compute dtype (bf16 or fp16)
3. Indices frame: `[n_tokens, k_subset]`, packed integers
4. Weights frame: `[n_tokens, k_subset]`, fp32

Response:
1. Header frame: version, verb tag, layer index, request ID, n_tokens, hidden_dim, result code
2. Output frame: `[n_tokens, hidden_dim]`, contiguous, model's compute dtype

For `describe`: header frame plus YAML-encoded body frame.

For `preload`: header frame plus body with layer index, expert IDs, optional Lane Runner hint.

### Zero-copy mandate

The Head Box's Dispatcher is C++ (inside ff_llama.cpp). The Expert Box's Lane Runners use PyTorch in v0 (Python). Activation tensors crossing the wire pass through: C++ buffer → ZMQ (C library) → kernel sockets → ZMQ (C library) → Python ZMQ binding → PyTorch tensor.

Each boundary is an opportunity for unnecessary copies and allocations. REOP mandates zero-copy handling at every boundary it controls:

- **Sender side (Dispatcher, C++).** Activation tensors are sent as ZMQ frames over existing buffers without copy. The C++ tensor's data pointer is wrapped in a `zmq::message_t` with a custom deallocator that defers ownership rather than copying.
- **Receiver side (Receiver / Lane Runner, Python).** Incoming ZMQ frames are accessed via `memoryview` / Python buffer protocol. PyTorch tensors are constructed via `torch.frombuffer` (or equivalent) directly on the ZMQ frame's memory, without intermediate `bytes` objects or numpy copies.
- **Response side.** Symmetric: the Lane Runner's output PyTorch tensor is wrapped in a ZMQ frame via buffer protocol; the Dispatcher reads the response frame into the destination output tensor without intermediate copies.

This is a v0 mandate, not a v0 optimization. Getting it right from the start avoids a tax that compounds across every MoE op for every token. Validation: a v0 test that confirms no per-request Python allocation in the steady state (e.g., via `tracemalloc` or `objgraph` snapshots before/after a request).

### Quant pipeline (reserved)

REOP reserves header space for quant-send-dequant on activation and output. v0 ships uncompressed; the scheme is set at `describe` time once enabled (v1+).

### Versioning

REOP version negotiated at `describe` and fixed for the session.

### Authentication

v0: none.

---

## 13. Selective loading: split GGUF (locked)

v0 uses split GGUF preprocessing — what was previously called Path B in earlier drafts. The patched-loader-with-filter approach (Path A) is deprecated. Decision recorded as an ADR on May 11, 2026.

The decision is driven by C++ surface area: the split-file approach moves complexity from the loader into an offline tool, with only a minimal loader patch (the "ghost tensor" mechanism described below) needed for graph construction safety. Path A would have required deeper changes to ff_llama.cpp's tensor loading code path with broader rebase risk against upstream.

### Offline split tool: `ff-split`

A Python preprocessing script consumes the source `.gguf` and emits:

- **`model-head.gguf_ff`** — contains all non-routed-expert tensors plus the routed expert weights for any layer marked `decline_layers` in `swarm.yaml`. This is what the Head Box loads. Includes attention, dense layers, routers, shared experts, embeddings, output projection, norms, and the explicit decline-layer expert weights.
- **`model-layer-N-expert-M.gguf_ff`** — one shard per (layer, expert) tuple for routed experts whose layer is intercepted. These are what Lane Runners load.

The exact shard granularity (per-expert, per-layer-group, per-Lane-Runner) is an implementation choice that doesn't affect the architecture; the spec mandates that experts assigned to declined layers stay in `model-head.gguf_ff`, and that routed experts on intercepted layers do not.

**Requirement:** `ff-split` must leave the expert weights for explicitly declined layers (per `swarm.yaml`) inside `model-head.gguf_ff`. The Head Box runs the local upstream kernel for declined layers; that kernel needs the weights resident.

The `ff-split` tool takes the source GGUF and a `swarm.yaml` (or a layer-intercept manifest derived from it) as inputs. Running `ff-split` is part of the user's manual bringup workflow in v0, similar to how the user manually launches Expert Boxes.

### Loader patch: ghost tensor fallback

ff_llama.cpp's loader is patched at the tensor-validation phase. When the loader encounters a request for a routed expert tensor (`*exps.weight` and friends) that is absent from `model-head.gguf_ff` because `ff-split` stripped it, the loader no longer raises a fatal "tensor not found" error. Instead:

1. The loader dynamically instantiates a `ggml_tensor` struct.
2. It assigns the mathematically correct dimensional shape based on the model's architectural configuration (read from the GGUF metadata header — `n_experts`, hidden size, intermediate size for that layer).
3. It sets the `data` pointer to `nullptr`.

This produces a ghost tensor: shape-correct enough for the compute graph to build and validate, but with no backing memory. The graph constructs normally. ggml's shape checks and graph wiring see consistent dimensions everywhere. Any code path that would actually *read* the tensor's data will segfault — which is intentional, because the only legitimate readers are the local MoE kernel, and the Seam ensures that kernel only runs against ghost tensors when their data is in fact present (i.e., on declined layers, where `ff-split` preserved the weights).

The ghost tensor mechanism is the entire loader patch. No filter callback, no per-tensor-name conditional in the load path, no mmap intercepts.

### Execution safety via the Seam

The compute graph builds normally using shapes from ghost tensors. Segfaults are prevented by the Seam, which has two code paths:

- **Intercepted layers.** The Seam intercepts the fused MoE op, hands the activation and routing decision to the Scheduler, the Dispatcher executes the dispatch plan over REOP, the response is written into the op's output tensor. The local MoE kernel is bypassed entirely. The ghost tensor's `nullptr` data pointer is never evaluated.
- **Declined layers** (and all layers under `--prefill-local`). Because `ff-split` guaranteed that decline-layer expert weights remained in `model-head.gguf_ff`, the local MoE kernel executes against valid pointers. No ghost tensors are involved on declined layers — those tensors were loaded normally.

The Builder validates this invariant at startup: every layer in `swarm.yaml`'s `decline_layers`, and every layer if `--prefill-local` is set, must correspond to expert tensors that were preserved in `model-head.gguf_ff`. A `swarm.yaml` that declines a layer whose experts were stripped is rejected with a clear error before any inference starts.

### Lane Runner loading

Lane Runners load their assigned expert shards (`model-layer-N-expert-M.gguf_ff` files) directly. They do not load `model-head.gguf_ff` — they don't need attention, KV cache, routing, or shared expert weights. Each Lane Runner reads exactly its assigned subset and holds it in the memory tier appropriate to its Expert Backend (`pytorch_cpu` holds bf16 tensors in CPU RAM in v0).

The `ff-worker` `--experts` flag tells the Lane Runner which shards to load. The user is responsible for ensuring the shards exist on the Expert Box (typically by running `ff-split` on the Head Box and copying or symlinking shards to Expert Boxes, or by running `ff-split` once and serving shards from a shared filesystem — operational choice, not architectural).

---

## 14. Sharding strategy

Expert-level sharding within layers. Each Expert Box (via its Lane Runners) holds a subset of experts across all intercepted layers. Routing decisions partition naturally across Expert Boxes; Receivers run in parallel; per-token wall time is `max(per_Box_time)`.

The three success criteria progressively exercise:
- Criterion 1: single Receiver, degenerate Dispatcher recombine, degenerate Receiver combine.
- Criterion 2: same as 1, network transport.
- Criterion 3: real Dispatcher partition across Expert Boxes, parallel dispatch across heterogeneous transports, real Dispatcher recombine. Receiver combine remains degenerate (one Lane Runner per Box).

---

## 15. Correctness validation

The v0 directional canary: token-for-token match between distributed run and single-Box ff_llama.cpp run, same model, same prompt, same RNG seed, same sampling. (Ship-gate comparison semantics: v0_test_plan v0v8 §1.6 — the two-reference fuzzy-canary framework; the canary framing here anticipated exactly the role the committed oracle now plays.)

The `pytorch_cpu` Expert Backend on Lane Runners implements expert FFN with `torch.matmul` against bf16 weights. The reference ff_llama.cpp run uses hand-tuned CPU kernels against the same weights. Token-for-token match indicates:
- Expert FFN math is equivalent across two independent implementations.
- The Seam correctly extracts activation and routing.
- The Scheduler correctly partitions.
- The Dispatcher correctly serializes, transports, and recombines.
- The Receiver correctly sub-routes and combines.
- All of REOP is byte-correct.

This is a canary, not an oracle. Numerical noise (order-of-summation in floating-point summation, dtype rounding behavior across libraries, NUMA-dependent reduction order) makes exact token match a fragile long-term metric. **Deferred to future work:** perplexity comparison, KL divergence on output distributions, cosine similarity of hidden states, longer-context drift analysis. These give the more honest picture.

v0 uses the canary because it's cheap and catches plumbing bugs fast.

Per-MoE-op timing logs from the Dispatcher: time-to-send, time-on-wire, time-on-Receiver, time-to-recombine.

---

## 16. Out of scope for v0

- **SMP** (Swarm Management Protocol) — bringup is manual; SMP arrives in v1.
- **Real Builder, real Builder Backends** — v0 is stand-in; no automation.
- **Real Master Planner with active Planning Backend** — v0 Master Planner pushes plan once then just prints telemetry. No update loop.
- **Real Scheduler optimization** — v0 is static lookup; no decline-policy, anchor experts, top-k-of-n bonus, insurance.
- **Multi-Head Swarms** — single Head Box only. Multi-Head will require Master Planner to syndicate plan updates to multiple C++ Planners.
- **Dispatcher upgrades** — no DEALER/ROUTER, no pipelining, no RDMA, no async dispatch, no retry beyond panic-on-timeout. (Migration path pre-mapped: reo-p v0v8 Stages A/B.)
- **Multi-Lane-Runner Expert Boxes** — boundary exists, not exercised.
- **Heterogeneous Expert Backends** — only `pytorch_cpu` ships.
- **GPU Expert Backends** (CUDA, ROCm, MLX, Vulkan).
- **`llamacpp_cpu` Expert Backend** — possibly later, not v0.
- **Cross-Lane-Runner residency, eviction, prefetch** — static at startup.
- **Runtime placement discretion** — Builder produces, Master Planner holds, Scheduler reads, Lane Runners execute.
- **Predictive Planner state** (Zipf priors, EMA hotness, lookahead).
- **Multiple concurrent requests** — v0 handles one inference request at a time. No multi-user, no multi-stream, no batched serving, no continuous batching. The one-intercept-in-flight constraint is held at the Seam by design; the wire protocol itself is durable to multiplexed transports (reo-p v0v8, "Concurrency model and transport migration path").
- **Distributed prefill optimization** — the protocol supports `n_tokens >= 1`, but v0's second-pass exercise of prefill is for correctness, not performance. Prefill and decode have different physics and the right long-term strategy may treat them differently.
- **Rigorous correctness metrics** — token-canary only in v0. Perplexity, KLD, cosine similarity, drift analysis are post-v0.
- **Rich telemetry payload** — v0 telemetry is just `(timestamp, layer, expert_ids)`. v1+ will include per-Receiver dispatch latencies, recombine latency, error rates, activation chains.
- **ff seam spec formalization** — v0 keeps the protocol minimal. Formal protocol definition is post-v0, once implementation experience clarifies the right shape.
- Speculative decoding / multi-token prediction (MTP) **execution** — v0 does not execute MTP or draft heads. The protocol and schemas beneath are already shaped for multi-token decode (REOP is pass-agnostic; describe v0v5 and ff-split v0v8 carry the MTP block namespace), so this is an engine-execution scope line, not an architectural one. The Builder rejects MTP-block placement with an explicit "MTP execution is post-v0" error (swarm.yaml v0v3).
- Dynamic Expert Box add/remove.
- KV cache offload, draft models, encryption.
- Multi-model loading.
- Quant-on-wire (header reserved, no implementation).
- Split Head (pipeline parallelism, tensor parallelism).
- Expert Box failover, retry beyond panic-on-timeout.
- NVMe spill, Hot/Cold tiering, Wasteland.
- `ff setup` / `ff teardown` / `--stay-warm`.
- ZeroMQ CURVE authentication.

### v1 first-tier concerns (tracked, not built in v0)

These are out of scope for v0 but called out because they shape v1 priorities. They are not nice-to-haves — they are how Speedwagon learns what the model is actually doing, which the Master Planner eventually consumes:

- **Rich logging and profiling.** Structured per-MoE-op events with full latency breakdown (per-Receiver dispatch, per-Lane-Runner compute, recombine, telemetry-publish overhead). v0's telemetry channel carries the minimal `(timestamp, layer, expert_ids)` payload; v1 expands the payload and adds a structured logger consumer in the Control Plane.
- **Expert activation distribution analysis.** Empirical distributions of which experts get activated, conditioned on layer, context, token position, preceding routing decisions. The dataset that informs Zipf priors and EMA hotness.
- **Expert activation chains.** Sequences of (layer N → layer N+1 → layer N+2) routing decisions. The dataset that informs lookahead prefetch.
- **Hotness telemetry.** Real-time tracking of expert activation rates feeding into runtime residency decisions.
- **Replay and synthetic workloads.** Recorded routing traces replayable against the Swarm to test placement decisions without a real prompt-driven session.

The v0 telemetry wire is real (C++ Scheduler → Python Master Planner via PUB/SUB) but the payload and the consumer are minimal. v1's job is to enrich both ends without changing the protocol shape.

### Language migration path

- **v0:** C++ for the hot-path components (Inference Engine, Scheduler, Dispatcher, Planner) in the modified ff_llama.cpp binary. Python for the Control Plane (Builder, Master Planner). Python for the Expert Box (Receiver, Lane Runner, Expert Backend).
- **v1+ direction:** stay in C++ for the hot path. Python remains for the Control Plane and Expert side near-term. Expert side path forward: pure Python/PyTorch → Python ctypes wrapping native kernels → full C port in the distant future.
- **Rust is not currently planned.** Earlier drafts referenced "Rust-compiled hot path"; that framing is replaced with "stay in C++ or move to Rust" — both viable, no current commitment.

---

## 17. Reference hardware for development

- **Strix Halo**, 128 GB unified RAM, RDNA3.5 iGPU, Linux. Primary Head Box candidate — large unified memory pool handles big models comfortably, modern CPU has reasonable AVX-512 for the local kernels the Head Box runs.
- **MacBook Pro M1 Max**, 64 GB unified RAM, macOS. Primary Expert Box candidate — fast memory bandwidth (~400 GB/s) makes it good for the expert FFN compute that workloads the Lane Runner.
- **Ultra 7 + RTX 2000 Ada (16 GB VRAM) workstation**, 64 GB DDR5, Linux. Available but secondary for v0 — useful for cross-OS testing and potentially as a second Expert Box in criterion 3.

Initial v0 milestone (first-pass with `--prefill-local`): Qwen3-30B-A3B, Strix as Head Box, all routed experts on the Mac M1 Max as a single remote Expert Box (success criterion 2). Token-for-token match against single-Box ff_llama.cpp run on the Strix. Then criterion 3: 50/50 split with one same-Box Expert Box on the Strix and the remote Expert Box on the Mac.

Second pass (criteria 1-3 again, `--prefill-local` disabled): same hardware, prefill now distributed. Validates `n_tokens >> 1` REOP traffic.

The Strix-as-Head + Mac-as-Expert configuration reflects where this work belongs. The Strix's large unified memory and modern x86 CPU make it the natural orchestration node; the Mac's memory bandwidth makes it a strong expert-compute node.

---

## 18. Repository structure

The Speedwagon codebase spans C++ (modified ff_llama.cpp binary containing the Inference Engine fork plus the Scheduler / Dispatcher / Planner / Seam patches), Python (Control Plane process, `ff-split` tool, Expert Box binary, Expert Backends), and protocol specifications. A working repository layout for v0:

```
frankenfence/
├── cpp/
│   ├── ff_llama.cpp/        # fork of llama.cpp; Seam and ghost tensor patches live here
│   ├── ff_scheduler/        # C++ Scheduler component
│   ├── ff_dispatcher/       # C++ Dispatcher (cppzmq REOP client, recombine, timeouts)
│   ├── ff_planner/          # C++ Planner (holds plan, lookup, accepts plan-sync updates)
│   └── ff_seam_spec/        # C++-side ff seam spec server (plan-sync REP, telemetry PUB)
│
│   # All five compile and link into the single modified ff_llama.cpp binary.
│
├── python/
│   ├── ff/                  # the `ff` CLI: run, verify, split
│   │   ├── builder/         # bringup, swarm.yaml parser, validation, describe queries
│   │   ├── control_plane/   # Master Planner, ff seam spec client (plan-sync REQ, telemetry SUB)
│   │   └── split/           # ff-split tool
│   ├── ff_worker/           # the `ff-worker` binary: Receiver + Lane Runner driver
│   └── ff_backends/         # Expert Backend implementations
│       └── pytorch_cpu/     # v0's only Backend
├── proto/                   # protocol reference documents
│   ├── repo_v0.md           # REOP byte layout, zero-copy traps
│   ├── ff_seam_spec_v0.md   # ff seam spec wire format (plan-sync, telemetry)
│   ├── swarm_yaml_v0.md     # swarm.yaml schema
│   └── describe_v0.md       # describe response schema
├── tests/
│   ├── integration/         # the three v0 success criteria as runnable tests
│   └── reference/           # canonical single-process outputs for comparison
└── docs/
    ├── v0spec-5v12.md       # this document
    ├── nomenclature.md      # the locked vocabulary
    └── adr/
        └── 001-split-gguf-loading.md
```

Key boundaries:

- **`cpp/ff_llama.cpp/`** is the fork. Patches against upstream llama.cpp are applied here. The Seam intercept patch and the ghost tensor loader patch live here. The Seam calls into the in-process Scheduler.
- **`cpp/ff_scheduler/`, `cpp/ff_dispatcher/`, `cpp/ff_planner/`, `cpp/ff_seam_spec/`** are FF-specific C++ components that link into the modified ff_llama.cpp binary. They are not patches; they are new code that is compiled alongside the patched llama.cpp source and called via in-process function/method calls from the Seam.
- **`python/ff/control_plane/`** contains the Master Planner and the Python side of ff seam spec (plan-sync REQ socket, telemetry SUB socket). v0: pushes plan once, prints incoming telemetry events.
- **`python/ff/builder/`** is the bringup logic — `swarm.yaml` parsing, validation, REOP `describe` queries against Expert Boxes.
- **`python/ff_worker/`** is the Expert Box binary. Receiver code plus Lane Runner driver. Loads one or more Expert Backends from `python/ff_backends/`.
- **`proto/`** is wire-format reference documentation. Not code, but versioned alongside code as the source of truth for what bytes flow between components. Three protocols documented separately: REOP (over the network/IPC to Expert Boxes), ff seam spec (over IPC inside the Head Box, C++ ↔ Python), and the static `swarm.yaml`/`describe` schemas.
- **`tests/integration/`** has runnable scripts for the three v0 success criteria. Each script: invokes `ff-split`, launches `ff-worker` instances, launches the modified ff_llama.cpp binary, runs `ff run`, captures output, compares to a reference single-process run.

This layout is a starting point, not a strict mandate. The Code agent is free to adjust based on what's actually clean to build, as long as the high-level separation is preserved: C++ hot path in the modified ff_llama.cpp binary, Python Control Plane in its own process, Python Expert Box in its own process, protocol documentation separate from code.

---

## 19. Open questions for implementation

- **Receiver / Lane Runner process model** (v0 same-process default with IPC-shaped interface).
- **REOP header layout** — resolved: reo-p v0v8.
- **ff seam spec wire format** — resolved: ff_seam_wire_v0_v1.md (plan-sync and telemetry byte layouts; plan acceptance also provisions the Dispatcher’s sockets).
- **`describe` response schema** — resolved: describe v0v5.
- **ff_llama.cpp upstream pin** — resolved 2026-07-03: fork from ggml-org/llama.cpp release tag **b9867**, commit `152d337fadb93c2a099653c4072d5512c92c5bfd`. Oracle builds (v0 test plan §1.1) use the same commit, stock. A second llama.cpp checkout on a different commit exists in the dev environment for unrelated work; the two co-exist — ff_llama.cpp is its own checkout/worktree and shares no build directories with it.
- **`ff-worker` binary build matrix** (ARM64 macOS, x86_64 Linux; PyTorch dependency).
- **`ff-worker` flag schema.**
- **`swarm.yaml` schema and validation rules** — resolved: swarm.yaml v0v3.
- **`ff-split` shard granularity** — resolved: ff-split v0v8 (per-expert files).
- **ZeroMQ HWM and timeout configuration** — defaults recorded in reo-p v0v8 and swarm.yaml v0v3; HWM re-derivation deliberately deferred to Migration Stage A (reo-p v0v8 open questions).
- **Expert Backend interface contract** — resolved: expert_backend v0v4.
- **Planner internal data structure** for placement (v0 simple `std::unordered_map`, v1+ concurrency machinery).
- **Builder → Master Planner → C++ Planner handoff API** — resolved: the wire shape is ff_seam_wire_v0_v1.md `plan_push`; in-process shapes on each side follow it.
- **Zero-copy implementation patterns** — resolved: reo-p v0v8 (both directions, including the traps).
- **Long-term role of `--prefill-local`** — development convenience only, or permanent operational mode reflecting prefill/decode physics differences.
- **C++ Planner concurrency story** — when v1+ plan-sync updates start arriving mid-session, the Scheduler's hot-path `lookup()` needs a consistent view. Versioned snapshot, RW lock, or lock-free read.

---

*End of v0 spec. The hot path is C++ in a single modified ff_llama.cpp binary; the Control Plane is a separate Python process; the boundary between them is the ff seam spec over ZMQ IPC, off the hot path. Selective loading is split GGUF + ghost tensor. Architecture is nominally complete. All nine follow-on deliverables have shipped — the ff seam wire format (ff_seam_wire_v0_v1.md) completed the set on 2026-07-03.*
