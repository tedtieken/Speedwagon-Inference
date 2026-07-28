"""`ff yaml` — the agent-authoring instructions for a swarm.yaml v1 (Decision 17).

Bare `ff yaml` prints the prompt/instruction material a user hands to their AI agent so the agent
can author a `swarm.yaml` v1. This is the stable "agent-assisted front door": it describes intended
configuration. `ff yaml scaffold` is the mechanical helper (schema-valid starting document);
`ff yaml validate` checks an authored file. `ff swarm ...` describes live/discovered reality.
"""

from __future__ import annotations

import sys

_INSTRUCTIONS = """\
# Authoring a Speedwagon swarm.yaml (v1) — instructions for your AI agent

Give the text below to a capable coding agent along with:
  - the source model facts:            `ff model inspect --json <model.gguf>`
  - the canonical split manifest path (from `ff model split`)
  - the list of worker boxes you have (hostname/IP, ports, RAM/VRAM, CPU/GPU)

Ask the agent to produce a `swarm.yaml` that:

1. Declares ONE head box (attention/routing/dense/KV live here) and one or more worker boxes
   (each hosts a slice of routed experts, reached over the REOP wire).
2. Covers EVERY MoE layer's experts exactly once across the workers (no gaps, no overlap). Use the
   layer/expert counts from `ff model inspect`.
3. Points each worker at its canonical head + expert-shard artifacts (the `ff model split` output),
   NOT at placement-mutated copies — canonical weights are topology-independent.
4. Uses explicit, authenticated endpoints (host:port) — the recommended, secure path. LAN
   auto-discovery (`ff swarm discover`) is convenience-only and INSECURE; it is not admission.
5. Respects v0 limits: static placement only, single inference slot, no MTP execution.

Then VALIDATE it before use:
    ff yaml validate --config swarm.yaml     # offline schema/coverage check, no workers contacted

And when workers are up, confirm reality matches intent:
    ff swarm describe --config swarm.yaml    # live capability probe per box/node

Prefer emitting a starting point mechanically and editing it:
    ff yaml scaffold --source <model.gguf> --worker HOST:PORT [...] \\
                     --head-path <head> --shard-root <dir> --config swarm.yaml
"""


def print_authoring_instructions(out=None) -> int:
    out = out or sys.stdout
    out.write(_INSTRUCTIONS)
    if not _INSTRUCTIONS.endswith("\n"):
        out.write("\n")
    return 0
