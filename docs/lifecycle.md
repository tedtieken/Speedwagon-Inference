**machine written, not yet human edited**

# The Speedwagon lifecycle

The canonical lifecycle is **split → verify immutable bytes → package deployment →
start workers → describe/validate → plan-sync → run**.

## 1. Canonical split — offline, once per complete source

```bash
ff model split --source model.gguf --out canonical-model/
ff model verify-split --manifest canonical-model/manifest.yaml --source model.gguf
```

The split is source-only. It emits one dense head, one complete routed-expert
bank, and deterministic manifest v3. Separate semantic IDs identify the head and
bank recipes; per-object SHA-256 fields bind bytes. No topology, swarm hash,
placement, selected roster, timestamp, path, UUID, or producer version enters the
canonical objects.

## 2. Deployment package — rebuild whenever topology changes

```bash
ff wip model create-meta-package \
  --manifest canonical-model/manifest.yaml \
  --config swarm.yaml \
  --out deployment-package/
```

This validates complete main-stack ownership and binds exact canonical objects to
worker/lane destinations. It never writes beneath or mutates the canonical root.
Same-box and remote workers use the same bank.

## 3. Start workers

```bash
FF_META_PACKAGE=deployment-package/meta-package.yaml \
  ff-worker --from-swarm swarm.yaml --as <worker-node>
```

Each worker resolves its assignments, validates assigned canonical shard hashes
and bank identity against manifest v3, loads its backend, and binds management,
REOP, and preload sockets. Workers are manual long-lived processes; `ff run` does
not launch them.

## 4. Diagnose and validate

```bash
ff wip doctor --config swarm.yaml
```

The Builder checks model facts, complete all-intercept ownership, worker describe
responses, lane capabilities, and canonical head/bank bindings. A missing
`frankenfence.swarm_yaml_sha256` is `not applicable` for canonical heads, not a
staleness warning. Explicit legacy v1/v2 sessions retain their old hash semantics
and are labelled `LEGACY/NON-CANONICAL`.

## 5. Plan-sync and run

```bash
FF_META_PACKAGE=deployment-package/meta-package.yaml \
  ff run cli --config swarm.yaml
```

The Control Plane launches `ff-head`, verifies manifest/head IDs, describes every
worker, builds the placement plan, provisions Dispatcher sockets, pushes the plan,
and gates inference on plan acceptance. Every routed main-stack MoE layer
dispatches in prefill and decode. Canonical decline, full/prefill-local heads, and
MTP placement are rejected before inference.

`--ready-wait-ms` and `--ack-timeout-ms` may need to be raised for cold real-model
loads. See [troubleshooting.md](troubleshooting.md).

## Why the order matters

- Verification proves immutable canonical bytes before deployment metadata exists.
- Packaging binds those bytes to exactly one complete worker roster.
- Workers must be serving before Builder describe/plan validation.
- Plan acceptance gates inference; a partial/mixed/legacy-canonical set fails
  closed rather than computing against inferred filenames.

See [canonical prefill and decode](two-pass.md) and
[verifying correctness](verifying-correctness.md).
