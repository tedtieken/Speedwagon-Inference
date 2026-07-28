# ff seam Wire Format Spec — Version 0, Draft 2

**Status:** Draft — candidate for freeze with the 2026-07-03 merge set.
**Companion documents:** v0spec-5v12, REOP byte protocol v0v8 (reo-p_v0_v8.md), swarm.yaml schema v0v3, seam patch points v0v5, v0 test plan v0v6.
**Scope:** Byte-level specification for the **ff seam** protocol — the two channels between the C++ hot-path binary (modified ff_llama.cpp) and the Python Control Plane process: **plan-sync** (REQ/REP) and **telemetry** (PUB/SUB). Both run over ZeroMQ `ipc://` on the Head Box, both off the hot path. This document closes the last undelivered item in v0spec §"next deliverables" and resolves the "ff seam spec wire format" and "Builder → Master Planner → C++ Planner handoff API" open questions.

The design intent is deliberately boring: this is the low-frequency control channel, not the hot path. It borrows REOP's conventions wholesale (little-endian packed binary, fixed magic, strict versioning, fail-fast validation) so the C++ side has exactly one wire-parsing idiom to implement and test, and it introduces **zero new dependencies** on either side (cppzmq / pyzmq and standard struct packing are already required by REOP).

**Changes from draft 1 (2026-07-15):**
- **§3.2 scalar cross-check evidence sources restated per SI-008:** the check runs against the loaded model's architecture KVs and the engine's wire dtype; only `n_layers`, the MTP list, and `swarm_yaml_sha256` are head-file `frankenfence.*` keys. No wire change — frame layouts, verbs, and validation outcomes are untouched; `ffsw_version` remains 1.
- Companion cite: ff-split v0v9.

---

## 1. What this protocol does and does not do

### Does

- **Provisions the entire C++ control state in one message.** The `plan_push` payload carries the Receiver endpoint table, the per-block layer-mode table, and the full expert→Receiver assignment table. On acceptance, the C++ Planner builds its lookup structures and the Dispatcher creates its per-Receiver REOP sockets from the endpoint table. This is normative: **the plan-sync payload is how the Dispatcher learns Receiver addresses** — there is no separate address-configuration channel or CLI path for worker endpoints.
- **Gates inference start.** The C++ binary binds the plan-sync REP socket at startup and does not begin serving inference until a plan has been received, validated, and acknowledged. Model load may proceed in parallel; the gate is on serving, not loading.
- **Streams per-intercept telemetry** from the C++ Scheduler to the Python Master Planner as fire-and-forget PUB events carrying the full `TelemetryRecord` fields (seam patch points v0v5 §5) plus the distinct expert-id set.
- **Makes telemetry loss observable** via a per-publisher monotonic sequence number. PUB/SUB drops under HWM pressure and slow-joiner races by design; sequence gaps let the Control Plane report loss honestly instead of silently.

### Does not

- **Does not touch the hot path.** Plan-sync fires once per session in v0. The telemetry publish is a non-blocking call from the inference thread; it must never block, retry, or wait for subscribers.
- **Does not carry REOP traffic, activations, or expert compute.** Those are reo-p v0v8, Dispatcher ↔ Receiver.
- **Does not implement placement policy.** The plan arrives fully validated by the Builder; the C++ side re-validates structure and consistency (defense in depth) but never modifies or reinterprets placement.
- **Does not support `tcp://` in v0.** Both processes live on the Head Box; `ipc://` only. The framing is transport-agnostic if that ever changes.
- **Does not guarantee telemetry delivery.** Telemetry is diagnostics, never a correctness dependency. Nothing in the system may act on telemetry in v0.

---

## 2. Conventions

- All integers little-endian, packed, no implicit alignment padding — every byte is specified.
- Magic: ASCII `"FFSW"` (0x46 0x46 0x53 0x57), first 4 bytes of frame 0 of every message on either channel.
- `ffsw_version` u16 = 1 for this document. Version bump rules mirror reo-p v0v8: any field addition or semantic change bumps the version; there are no feature flags.
- **Strictness split by channel.** Plan-sync is strict: any malformed byte, unknown field value, or failed consistency check is a **fatal session error** (rejected plan → `ff run` aborts). Telemetry is best-effort: the Python subscriber **drops and counts** malformed, unknown-version, or unknown-verb events and never fails the session over them.
- Multipart ZMQ messages; frame lengths are carried by ZMQ itself. Frame counts per verb are exact — extra or missing frames are malformed.
- Strings are UTF-8, length-prefixed u16, ≤ 4096 bytes (error/failure strings ≤ 65535 via their own framing below).

### Common header (8 bytes, prefix of frame 0)

| offset | size | field          | type    | notes                                   |
|--------|------|----------------|---------|-----------------------------------------|
| 0      | 4    | magic          | char[4] | ASCII `"FFSW"`                          |
| 4      | 2    | ffsw_version   | u16     | 1                                        |
| 6      | 1    | verb           | u8      | 1 `plan_push`, 2 `plan_ack`, 3 `telemetry_event`, 4 `telemetry_hello` |
| 7      | 1    | flags          | u8      | 0. Plan-sync: nonzero fatal. Telemetry: nonzero → drop+count. |

---

## 3. Channel 1: plan-sync (REQ/REP)

**Pattern:** Python Master Planner holds REQ; the C++ binary binds REP. One outstanding request by construction; the poisoned-socket concerns of the REOP hot path do not apply at this frequency (on timeout, the Control Plane aborts the session rather than retrying).

**Addressing:** `ff run` selects the `ipc://` paths for both channels and passes them to both processes at launch (C++ side: `--plan-sync-socket`, `--telemetry-socket`; the Control Plane receives them internally from `ff run`). Suggested default shape: `ipc:///tmp/ff/<session>/plan-sync.sock`, `.../telemetry.sock`. Path selection is `ff run`'s job; neither process invents paths.

**v0 lifecycle:** bind → one `plan_push` → one `plan_ack` → (accepted) inference may start / (rejected) session aborts. `plan_epoch` is 0 in v0. v1+ dynamic placement reuses this channel with incremented epochs; the REP handler and the Planner's atomic-swap story for that are reserved (v0spec §19, C++ Planner concurrency).

**Timeout:** Control Plane default 10,000 ms on the ack (generous; model load may still be underway). Timeout is fatal.

### 3.1 `plan_push` (verb 1) — exactly 4 frames

**Frame 0 — header + plan scalars + MTP block list:**

| offset | size | field                | type    | notes |
|--------|------|----------------------|---------|-------|
| 0      | 8    | common header        |         | verb = 1 |
| 8      | 8    | plan_epoch           | u64     | 0 in v0 |
| 16     | 2    | n_receivers          | u16     | ≥ 1 unless no layer is intercepted |
| 18     | 2    | reserved0            | u16     | 0 |
| 20     | 4    | n_mode_entries       | u32     | entries in frame 2 |
| 24     | 4    | n_assignments        | u32     | entries in frame 3 |
| 28     | 4    | n_layers             | u32     | main-stack block count |
| 32     | 2    | n_mtp_layers         | u16     | 0 for v0-produced artifacts |
| 34     | 2    | reserved1            | u16     | 0 |
| 36     | 4    | n_routed_experts     | u32     | per intercepted layer |
| 40     | 4    | router_top_k         | u32     |  |
| 44     | 4    | hidden_size          | u32     |  |
| 48     | 1    | activation_dtype     | u8      | reo-p v0v8 dtype enum |
| 49     | 3    | reserved2            | u8[3]   | 0 |
| 52     | 32   | swarm_yaml_sha256    | u8[32]  | as recorded by ff-split |
| 84     | 4×n_mtp_layers | mtp_block_idx | u32[] | ascending, disjoint from [0, n_layers) |

Frame 0 length MUST equal `84 + 4 × n_mtp_layers`.

**Frame 1 — Receiver endpoint table.** Exactly `n_receivers` records, concatenated, no padding, no trailing bytes:

```
receiver_id   u16      # Builder-assigned, dense 0..n_receivers-1, unique
mgmt_len      u16      # then mgmt_len bytes UTF-8: management connect address
reop_len      u16      # then reop_len bytes UTF-8: reop connect address
preload_len   u16      # then preload_len bytes UTF-8: preload connect address
```

Addresses are the *connect* forms from swarm.yaml v0v4 (the Dispatcher dials them). Empty or non-UTF-8 addresses are fatal.

**Frame 2 — layer-mode table, SoA.** `block_idx` u32[n_mode_entries] followed by `mode` u8[n_mode_entries]. Modes: 0 `dense`, 1 `decline`, 2 `intercept`, 3 `dynamic` (reserved — fatal in v0). Frame length MUST equal `5 × n_mode_entries`.

**Frame 3 — assignment table, SoA.** `layer_idx` u32[n_assignments], `expert_id` u32[n_assignments], `receiver_id` u16[n_assignments]. Sorted ascending by (layer_idx, expert_id). Frame length MUST equal `10 × n_assignments`. Assignments address Receivers only — Lane sub-routing is Receiver-internal (swarm.yaml v0v4).

### 3.2 `plan_push` validation (C++ side; any failure → rejected ack; rejection is fatal to the session)

Structural: magic/version/verb/flags; frame count exactly 4; every frame-length equation above; reserved fields zero.

Consistency (defense in depth — the Builder already guarantees these; the C++ side re-verifies):

- The mode table covers **exactly** the model's block namespace — every index in `[0, n_layers) ∪ mtp_block_idx[]`, each exactly once, nothing else.
- `dynamic` mode present → reject (v0).
- For every `intercept` block: frame 3 contains **every** `expert_id` in `[0, n_routed_experts)` for that block, each exactly once (exact ownership, one Receiver per (layer, expert) globally).
- Frame 3 contains no entries for non-`intercept` blocks.
- Every `receiver_id` in frame 3 appears in frame 1; frame 1 ids are unique and dense.
- Scalar cross-check against the loaded model — **evidence sources restated 2026-07-15 per SI-008** (draft 1 wrongly implied head-file scalar keys that ff-split does not emit): `n_layers` from the engine's model API **and** the head's `frankenfence.n_layers` (the two must agree); the MTP block list from `frankenfence.mtp_layers`; `n_routed_experts`, `router_top_k`, and `hidden_size` from the **loaded model's architecture KVs** (they have no `frankenfence.*` counterparts); `activation_dtype` from the **engine's wire dtype** (an operational value with no model-file representation — SI-005 family). Only `n_layers`, the MTP list, and `swarm_yaml_sha256` are true head-file `frankenfence.*` keys (ff-split v0v9).
- `swarm_yaml_sha256` must equal the head file's `frankenfence.swarm_yaml_sha256` when that key is present.

### 3.3 `plan_ack` (verb 2) — 1 frame, or 2 on rejection

**Frame 0:** common header (verb = 2), then `status` u8 (0 accepted, 1 rejected), `reserved` u8[3] = 0, `plan_epoch` u64 echoed. 20 bytes exactly.

**Frame 1 (present iff status = 1):** UTF-8 rejection reason, ≤ 65535 bytes. The reason names the first failed check and the offending value — this string is the primary debugging surface for plan bugs, so it is worth being verbose.

On acceptance the C++ side is committed: Planner tables built, Dispatcher sockets created (`ZMQ_IMMEDIATE`, timeouts per reo-p v0v8). Socket *creation* happens at plan acceptance; connection establishment is lazy per ZeroMQ semantics, and reachability failures surface on first dispatch per REOP's timeout machinery, not here.

---

## 4. Channel 2: telemetry (PUB/SUB)

**Pattern:** the C++ Scheduler binds PUB; the Control Plane connects SUB with an empty subscription (receive everything). No topic prefixes in v0 (open question for v1+ filtering).

**Hot-path guarantee (normative):** the publish call must never block. `ZMQ_SNDHWM = 1000`, `ZMQ_LINGER = 0`; at HWM, libzmq drops for PUB sockets — that is the intended behavior. The inference thread owns the PUB socket exclusively; the plan-sync REP socket lives on the control thread; ZMQ sockets are never shared across threads. One ZMQ context per process.

**Slow-joiner handling:** the Control Plane connects and subscribes **before** sending `plan_push`; the plan round-trip provides a practical settling window, and the C++ side publishes nothing before plan acceptance (no intercepts can run without a plan). After acceptance and before the first intercept, the Scheduler publishes one `telemetry_hello`. Despite all this, ZeroMQ gives no delivery guarantee — early-event loss is tolerated, observable via `seq`, and never gates anything. The v0 ship-gate proof ("Control Plane prints incoming events") requires events to flow during steady state, not that event 0 survives startup.

### 4.1 `telemetry_hello` (verb 4) — 1 frame, 24 bytes

Common header (verb = 4), `seq` u64 = 0, `timestamp_ns` u64 (wall clock, ns since Unix epoch).

### 4.2 `telemetry_event` (verb 3) — 1 frame, or 2 on failure events

**Frame 0:**

| offset | size | field                  | type   | notes |
|--------|------|------------------------|--------|-------|
| 0      | 8    | common header          |        | verb = 3 |
| 8      | 8    | seq                    | u64    | monotonic per publisher, starts 1 |
| 16     | 8    | timestamp_ns           | u64    | wall clock, ns since Unix epoch |
| 24     | 8    | intercept_start_ns     | u64    | steady/monotonic clock |
| 32     | 8    | intercept_end_ns       | u64    | same clock as start; duration = end − start |
| 40     | 8    | dispatcher_request_id  | u64    | joins REOP-side records |
| 48     | 4    | layer_idx              | u32    |  |
| 52     | 4    | n_tokens               | u32    |  |
| 56     | 4    | n_assignments          | u32    |  |
| 60     | 2    | retry_count            | u16    |  |
| 62     | 1    | success                | u8     | 1 success, 0 failure |
| 63     | 1    | reserved               | u8     | 0 |
| 64     | 2    | n_expert_ids           | u16    | distinct experts this intercept |
| 66     | 2    | reserved               | u16    | 0 |
| 68     | 4×n_expert_ids | expert_ids     | u32[]  | ascending, distinct |

Frame 0 length MUST equal `68 + 4 × n_expert_ids`. `n_expert_ids ≤ n_routed_experts` (and ≤ 4096 defensively).

**Frame 1 (present iff success = 0):** UTF-8 `failure_reason`, ≤ 4096 bytes.

This event carries the full `TelemetryRecord` (seam patch points v0v5 §5) plus the expert set; it supersedes v0spec-5v10's "minimal `(timestamp, layer_idx, expert_ids_subset)`" description — the richer fields are already assembled by the Seam, and discarding them at the wire boundary saved nothing. v0spec-5v12 aligns its wording to this document.

**Subscriber policy (Python):** wall-clock timestamps are for humans; durations come only from the steady-clock pair. Wrong magic, unknown version, unknown verb, or a length equation failure → drop and increment a counter; the counter and any `seq` gaps are reported at session end. Nothing telemetry-related is ever fatal.

---

## 5. Test items (feed into v0 test plan v0v6)

1. Encode/decode round-trip for all four verbs at representative and boundary values, Python↔C++ cross-implementation (bytes produced by one side parsed by the other).
2. Plan rejection matrix, one case per validation rule in §3.2 — each yields status 1 with a reason naming the failed rule, and `ff run` aborts.
3. Structural rejects: wrong magic, wrong version, nonzero flags, wrong frame count, every frame-length equation off by one.
4. Exact-ownership violations: duplicate (layer, expert); missing expert on an intercept block; assignment on a `decline` block; unknown `receiver_id`.
5. Scalar and sha mismatch vs. head-file metadata.
6. Telemetry decode: success and failure events, zero and max expert-id tails; malformed events dropped and counted without session impact.
7. `seq` monotonicity across a run; forced HWM pressure produces observable gaps, inference unaffected.
8. Slow-joiner tolerance: SUB killed and restarted mid-run — inference unaffected; hello observed on a fresh session before the first event.

---

## 6. Open questions

- **v1+ plan updates: full push vs. diff.** At v0 plan sizes (≤ tens of thousands of assignments, ~10 bytes each) a full re-push is trivially cheap; diffs are complexity without payoff until measured otherwise. Default: full push per epoch.
- **Topic prefixes for SUB-side filtering** once telemetry volume or event variety grows (v1 latency breakdowns, error-rate events).
- **Whether telemetry gains per-Receiver latency fields when reo-p Stage A lands** (multiplexed dispatch makes per-Receiver timing first-class).
- **CLI flag naming** (`--plan-sync-socket`, `--telemetry-socket`) — coordinate with the open `ff-worker` flag-schema item so head-side and worker-side flags stay stylistically aligned.

---

## 7. Quick reference

Two channels, one framing family. **Plan-sync** (REQ/REP, Control Plane → C++): `plan_push` = 4 frames (scalars + MTP list / Receiver endpoints / block modes / expert→Receiver assignments), answered by `plan_ack`; strict validation, rejection fatal; acceptance provisions the Planner *and* the Dispatcher's sockets, and un-gates inference. **Telemetry** (PUB/SUB, C++ → Control Plane): `telemetry_hello` then per-intercept `telemetry_event` carrying the full TelemetryRecord + expert set; non-blocking, lossy by design, loss observable via `seq`; never fatal, never load-bearing. Magic `"FFSW"`, version 1, little-endian packed, zero new dependencies. Plan-sync is strict because it configures correctness; telemetry is forgiving because it only describes it.

---

*End of ff seam wire format spec, draft 1. The tenth deliverable: the boring protocol, on purpose. One message provisions the session; everything after it is commentary.*
