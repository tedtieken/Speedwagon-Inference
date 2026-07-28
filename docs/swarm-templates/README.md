**machine written, not yet human edited**

# Swarm templates

Annotated, copy-and-edit `swarm.yaml` starting points for the three topologies.
Every line is commented; the `model.metadata` block in each is validated against
canonical manifest/head facts and worker describe responses. Don't guess it: run
**`ff model inspect <your.gguf>`** and paste the `metadata:` block it prints.

| Template | Topology | Transport | Tested |
|---|---|---|---|
| [same-box-ipc.yaml](same-box-ipc.yaml) | Head + one worker on one machine | `ipc://` | **yes — the quickstart path (SmallThinker-4B, split + verify + distributed decode)** |
| [two-box-tcp.yaml](two-box-tcp.yaml) | Head Box + a separate Expert Box | `tcp://` | derived from the repo's proven two-box config (t2-6); the CPU-lane simplification is not separately re-run here |
| [n-lane.yaml](n-lane.yaml) | Experts partitioned across two workers | mixed `ipc://`+`tcp://` | assembled from the proven `expert_range` primitive + the spec's 50/50 topology; validate with `ff verify` before a real run |

Notes that apply to all three:

- **REOP** (the hot path: `management` / `reop` / `preload` worker sockets)
  supports `ipc://` and `tcp://`. The control-plane **ff seam** (plan-sync /
  telemetry, between the Control Plane and the head) is `ipc://`-only and is
  provisioned automatically — it does not appear in these files.
- **`ipc://`**: the parent directory of each `.sock` must exist before the worker
  binds (`mkdir -p`). **`tcp://`**: open the ports; run on a trusted LAN (v0 has no
  on-wire checksum).
- **Co-residency**: a same-box `ipc://` worker gets pinned onto disjoint physical
  cores from the head, and its thread count is capped at its core slice — keep
  `num_threads` modest on same-box swarms. A remote worker owns its box's cores.
- **Canonical placement:** `prefill_local` is false and every routed main-stack
  MoE expert is assigned exactly once to a worker lane. Same-box and remote lanes
  use the same bank; see [../two-pass.md](../two-pass.md).

See [../lifecycle.md](../lifecycle.md) for the split → start workers → verify → run
bring-up order (the workers must be listening before `ff verify` and before
`ff run` — both reach out to them).
