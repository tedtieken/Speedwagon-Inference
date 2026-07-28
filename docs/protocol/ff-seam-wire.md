# The ff-seam wire (FFSW) — Speedwagon's control-plane protocol

**Companion to [the Speedwagon Remote-Expert Opinion Protocol (REOP)](speedwagon-reo-protocol.md).**
Where REOP is the hot-path wire between the head and the workers, **FFSW** is the low-frequency
control channel between the C++ head binary and the Python Control Plane process. It provisions
the whole session in one message and then streams diagnostics. It is deliberately boring: it
borrows REOP's conventions wholesale so there is exactly one wire-parsing idiom to implement,
and it introduces zero new dependencies.

This is the public rendition; the byte-exact source of truth is the normative `ff_seam_wire`
specification, and where the two disagree, the normative tables win.

> The magic bytes are the four ASCII characters `FFSW` (`0x46 0x46 0x53 0x57`), first four
> bytes of frame 0 on either channel.

---

## 1. Two channels, one framing family

| Channel | Pattern | Direction | Purpose |
|---|---|---|---|
| **plan-sync** | REQ/REP | Control Plane → C++ | provision the session; gate inference start |
| **telemetry** | PUB/SUB | C++ → Control Plane | per-intercept diagnostics, fire-and-forget |

Both run over ZeroMQ `ipc://` on the Head Box, both off the hot path. `ff run` selects the
socket paths and passes them to both processes; neither process invents paths. v0 does not
support `tcp://` on these channels — both processes live on the same box.

**Strictness splits by channel.** Plan-sync is strict: any malformed byte, unknown field
value, or failed consistency check is a **fatal session error** — a rejected plan aborts
`ff run`. Telemetry is best-effort: the subscriber **drops and counts** malformed,
unknown-version, or unknown-verb events and never fails the session. Plan-sync configures
correctness; telemetry only describes it.

### Common header (8 bytes, prefix of frame 0)

```
offset  size  field         type      notes
  0      4    magic         char[4]   ASCII "FFSW"
  4      2    ffsw_version  u16       1
  6      1    verb          u8        1=plan_push, 2=plan_ack, 3=telemetry_event, 4=telemetry_hello
  7      1    flags         u8        0. Plan-sync: nonzero is fatal. Telemetry: nonzero -> drop+count.
```

Version-bump rules mirror REOP: any field addition or semantic change bumps `ffsw_version`;
there are no feature flags. All integers little-endian, packed, no padding. Strings are UTF-8,
length-prefixed.

---

## 2. Channel 1: plan-sync (REQ/REP)

The Python Master Planner holds REQ; the C++ binary binds REP. **One message provisions the
entire C++ control state.** The lifecycle is: bind → one `plan_push` → one `plan_ack` →
(accepted) inference may start / (rejected) the session aborts. `plan_epoch` is 0 in v0.

**This is normative: the plan-sync payload is how the Dispatcher learns Receiver addresses.**
There is no separate address-configuration channel and no CLI path for worker endpoints. The
C++ binary binds the plan-sync REP socket at startup and **does not begin serving inference
until a plan has been received, validated, and acknowledged** — model load may proceed in
parallel; the gate is on serving, not loading.

### `plan_push` (verb 1) — exactly 4 frames

- **Frame 0 — plan scalars + MTP block list.** A packed record carrying `plan_epoch`,
  `n_receivers`, the frame-2/3 entry counts, `n_layers`, `n_mtp_layers`, `n_routed_experts`,
  `router_top_k`, `hidden_size`, `activation_dtype` (the REOP dtype enum), and the
  `swarm_yaml_sha256` (32 bytes, as recorded by ff-split), followed by the ascending MTP
  block-index list. Frame length MUST equal `84 + 4 × n_mtp_layers`.
- **Frame 1 — Receiver endpoint table.** Exactly `n_receivers` records, each a dense
  `receiver_id` plus the length-prefixed UTF-8 *connect* addresses for the management, reop,
  and preload sockets (the Dispatcher dials them). Empty or non-UTF-8 addresses are fatal.
- **Frame 2 — layer-mode table (SoA).** `block_idx u32[]` then `mode u8[]`. Modes: 0 `dense`,
  1 `decline`, 2 `intercept`, 3 `dynamic` (**reserved — fatal in v0**). Length MUST equal
  `5 × n_mode_entries`.
- **Frame 3 — assignment table (SoA).** `layer_idx u32[]`, `expert_id u32[]`,
  `receiver_id u16[]`, sorted ascending by `(layer_idx, expert_id)`. Length MUST equal
  `10 × n_assignments`. Assignments address Receivers only; lane sub-routing is
  Receiver-internal.

### Validation (any failure → rejected ack; rejection is fatal)

Structural: magic/version/verb/flags; exactly 4 frames; every frame-length equation; reserved
fields zero. Consistency (defense in depth — the Builder already guarantees these, the C++
side re-verifies):

- The mode table covers **exactly** the model's block namespace — every index in
  `[0, n_layers) ∪ mtp_block_idx[]`, each once, nothing else.
- `dynamic` mode present → reject.
- For every `intercept` block, frame 3 contains **every** `expert_id` in `[0, n_routed_experts)`
  for that block, each exactly once (exact ownership: one Receiver per `(layer, expert)`
  globally); no entries for non-`intercept` blocks.
- Every `receiver_id` in frame 3 appears in frame 1; frame-1 ids are unique and dense.
- Scalar cross-check against the loaded model (see the normative spec §3.2 for exactly which
  value comes from which source — the model architecture KVs, the engine wire dtype, and the
  head file's `frankenfence.*` keys are distinguished carefully), and `swarm_yaml_sha256`
  must match the head file's `frankenfence.swarm_yaml_sha256` when present.

### `plan_ack` (verb 2) — 1 frame (2 on rejection)

Frame 0 (20 bytes): header, `status u8` (0 accepted / 1 rejected), reserved, echoed
`plan_epoch`. Frame 1 (present iff rejected): a verbose UTF-8 reason naming the first failed
check and the offending value — the primary debugging surface for plan bugs.

**On acceptance the C++ side is committed:** the Planner builds its lookup tables and the
Dispatcher **creates its per-Receiver REOP sockets from the endpoint table** (socket creation
at acceptance; connection is lazy per ZeroMQ, and reachability failures surface on first
dispatch via REOP's timeout machinery, not here).

---

## 3. Channel 2: telemetry (PUB/SUB)

The C++ Scheduler binds PUB; the Control Plane connects SUB with an empty subscription
(receive everything). **The publish call must never block** — `ZMQ_SNDHWM = 1000`,
`ZMQ_LINGER = 0`; at HWM, libzmq drops, and that is intended. The inference thread owns the
PUB socket exclusively; the plan-sync REP socket lives on the control thread; sockets are never
shared across threads; one ZMQ context per process.

- **`telemetry_hello` (verb 4)** — one 24-byte frame (header, `seq = 0`, wall-clock
  `timestamp_ns`), published once after plan acceptance and before the first intercept.
- **`telemetry_event` (verb 3)** — one frame (two on failure) carrying the full
  `TelemetryRecord`: a monotonic `seq` (starts 1), wall-clock and steady-clock timestamps
  (**durations come only from the steady-clock pair**; wall-clock is for humans), the
  `dispatcher_request_id` that joins REOP-side records, `layer_idx`, `n_tokens`,
  `n_assignments`, `retry_count`, a `success` byte, and the ascending distinct `expert_ids`
  tail. Frame length MUST equal `68 + 4 × n_expert_ids`. On `success = 0`, frame 1 is a UTF-8
  `failure_reason`.

**Loss is made observable, not prevented.** PUB/SUB drops under HWM pressure and slow-joiner
races by design; the per-publisher `seq` lets the Control Plane report gaps honestly at session
end. Nothing in the system may act on telemetry — it is diagnostics, never a correctness
dependency. Wrong magic, unknown version, unknown verb, or a length-equation failure → drop and
increment a counter; the counter and any `seq` gaps are reported, and nothing telemetry-related
is ever fatal.

---

## 4. Quick reference

Two channels, one framing family, magic `FFSW`, version 1, little-endian packed, zero new
dependencies. **Plan-sync** (REQ/REP, Control Plane → C++): `plan_push` (4 frames — scalars +
MTP list / Receiver endpoints / block modes / expert→Receiver assignments) answered by
`plan_ack`; strict validation, rejection fatal; acceptance provisions the Planner *and* the
Dispatcher's sockets and un-gates inference. **Telemetry** (PUB/SUB, C++ → Control Plane):
`telemetry_hello` then per-intercept `telemetry_event`; non-blocking, lossy by design, loss
observable via `seq`, never load-bearing.

*The byte-exact source of truth is the normative `ff_seam_wire` specification.*
