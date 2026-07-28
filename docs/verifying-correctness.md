**machine written, not yet human edited**

# Verifying correctness (the oracle discipline, in operator terms)

Speedwagon's core correctness claim is strong and specific: **in the proven
configuration — the same ggml engine on both sides, same-CPU, same quantized
weights — the distributed output is byte-identical to a local run, not an
approximation of it.** The worker runs the head's *own* ggml kernel, so the
routed-expert compute is the same math the head would have run locally. Outside
that configuration (a different-engine or different-precision worker), the bar is
functional near-equality, measured — not assumed (see the bounds below).

This page is how you check that as an operator, and what "byte-exact" means here.

## The two operator checks

### 1. Canonical reproducibility and integrity

Run `ff model verify-split --manifest canonical-model/manifest.yaml` for copied-set
integrity, and add `--source model.gguf` to prove source-relative completeness. The
source-less result is deliberately labelled `CANONICAL/INTEGRITY-ONLY`; it cannot
prove that a dense source tensor was not removed and the manifest re-signed. When
practical, also split the same source into a second
output directory. Head, complete bank, manifest, IDs, and hash list must be
byte-identical without masking. This proves deployment topology never entered the
model cut.

### 2. Distributed token stream against the pinned stock oracle

Run the canonical all-intercept session and compare its saved token ids with the
stock llama.cpp reference produced at the pinned b9867 commit:

```bash
ff wip run-oneshot --config swarm.yaml --prompt-file p.txt --n-predict N \
       --tokens-out distributed.txt
# stock b9867 oracle -> local.txt
cmp distributed.txt local.txt && echo "BYTE-EXACT"
```

Equal token files are a **byte-exact token-stream match for this same-engine,
same-CPU config**. Two honesty bounds worth keeping in mind: token (argmax)
equality does not by itself establish equal logits — the committed byte-exact
evidence for the stronger statement comes from the repo's dedicated rungs, which
compare through the production dispatch path with dispatch witnesses; token-for-token (argmax) equality is the project's **directional canary** — a
fast, binary "the plumbing is consistent" signal, deliberately coarser than
comparing the logits themselves — and it is *not* a general "zero numerical drift"
claim across different engines or precisions (a different-engine bf16/fp16 worker is
held to functional near-equality, not byte-exactness — see below). The stronger
distributional oracles (perplexity, KL divergence) are a separate, more rigorous
bar (v0 uses the canary because it is cheap and catches plumbing bugs early).

## What the run itself tells you

Every `ff run` prints a session summary you should read even when tokens match:

```
SESSION mode=wire seq_published=480 drops=0
ff run: session complete — 480 telemetry events, 0 dropped, 0 seq gaps, hello_seen=True
```

- **`mode=wire` together with `seq_published>0`** — expert compute really
  went over the REOP wire. Canonical sessions reject an all-decline fallback.
- **`drops=0`, `0 seq gaps`** — no telemetry was lost; the dispatch stream was
  complete. (Telemetry is the one place the system drops-and-counts rather than
  fail-fast; a non-zero drop count is a signal, not necessarily a failure.)
- **`hello_seen=True`** — the worker handshake completed.

The per-token lines (`TOK <id> FNV <hash>`) give a running fingerprint of the
decode, useful for pinpointing the first divergent position when two runs differ.

## The oracle discipline (where "byte-exact" is proven)

The project's own test discipline is stricter than the operator checks above and
is where the byte-exact claim is actually established:

- **Reference outputs come from stock llama.cpp** at the pinned commit (b9867) —
  never from the fork with patches "off". The stock model is the oracle.
- **Byte-exact is claimed at the same precision.** The REOP wire is fp32; the
  claim is that the distributed path matches the head's own fp32 path bit-for-bit
  on the same quantized weights. (Against a *different* engine's bf16/fp16 kernels
  the bar is functional near-equality, not byte-exactness — a different precision
  is a different number.)
- **It is proven on committed evidence, cited by path.** The end-to-end
  byte-exact rung transcripts ship in `tests/evidence/todo-2-20g/` (for example
  `rung-ds2-second-arch-ab-v2.txt`: DeepSeek-V2-Lite decoded through the seam,
  token streams byte-identical between the two compute paths, with the worker's
  dispatch witness confirming the expert compute ran through the wire path). See
  [RESULTS.md](../RESULTS.md) for the measured-evidence trail.

## A note on determinism

Re-running the same distributed decode with the same swarm and prompt reproduces
the same token stream — the seam is deterministic. That is a useful smoke test
(run twice, `cmp` the two `--tokens-out` files) but it is weaker than the
local-vs-distributed check above: determinism proves the seam is *stable*, the
oracle comparison proves it is *correct*.
