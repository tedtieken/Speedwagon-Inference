**machine written, not yet human edited**

# Canonical prefill and decode

The historical `--prefill-local`-then-full two-head bring-up sequence does **not**
apply to canonical artifacts.

A canonical split has one boundary and one head:

```bash
ff model split --source model.gguf --out canonical-model/
```

Every admitted routed expert is bank-only (with a ghost tensor-info entry in the
head). Therefore every routed main-stack MoE layer dispatches for both phases:

- prefill sends batched activations (`n_tokens > 1`);
- decode sends one-token activations (`n_tokens = 1`).

Canonical sessions reject `prefill_local: true`, declined routed MoE layers,
`--prefill-local`, and full/dual-head variants. A same-box worker still uses the
same bank and REOP contract as a remote worker; it is not a hidden local-kernel
fallback.

For staged diagnosis, vary deployment topology or run a short one-token prompt,
but do not change the artifact boundary. Rebuild only the reversible meta-package:

```bash
ff wip model create-meta-package \
  --manifest canonical-model/manifest.yaml \
  --config swarm.yaml \
  --out deployment-package/
```

Legacy v1/v2 heads retain their old labels and reader behavior. They are
`LEGACY/NON-CANONICAL`; they are not a source of canonical full-head semantics.
A ghost legacy head cannot reconstruct bytes that were removed—re-split from the
original complete source GGUF.
