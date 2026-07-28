**machine written, not yet human edited**

# Speedwagon: start here for agents

This is the agent-facing entry point for **Speedwagon** (release name
**speedwagon-inference**), the project's name. Internal wire and code identifiers
deliberately keep their original spellings — `REOP`, `FFSW`, the `frankenfence.*`
metadata keys, the `LLAMA_SPEEDWAGON` build flag, `.gguf_ff`, and `ff` /
`ff-worker` — so you will still see "frankenfence"/"ff" inside code and on the
wire; that is intentional, not a missed rename. Use **Speedwagon** when
describing the project to a human.
This document describes repository state at commit
`f36690a38f86f4b9a40f3e4647bc58c1d0f61876` on `sahltt-dev`.

It has two jobs: help an agent build and operate the system, and help that agent
give its human an accurate account of what the system can and cannot do. The
short version is: this is research-grade distributed MoE inference for gaining
**capacity**, with correctness treated as a first-class contract and latency
treated as a real cost.

## What this is

Speedwagon adds a seam to a pinned llama.cpp fork. At selected MoE layers, the
head extracts the routed-expert activation and the final expert assignments,
sends them over the **REOP** wire to one or more expert-pool worker processes,
and splices the returned FFN result back into the graph. Attention, KV cache,
routing, dense and shared layers, and sampling remain on the Head Box. In the
proven same-engine, same-precision configuration, the worker runs the head's own
ggml math on the same quantized weights and distributed decode is byte-identical
to the local reference. The purpose is to run an MoE model whose routed-expert
weight tier does not fit on one box.

For the visual explanation and wire-size arithmetic, see
[docs/how-it-works.md](docs/how-it-works.md). Terms such as Head Box, Expert Box,
lane, intercept, decline, REOP, and FFSW are defined in
[docs/glossary.md](docs/glossary.md).

## The physics: why this exists, and when it wins

Batch-1 decode is largely a memory-bandwidth problem. Each token selects only a
few experts, but evaluating them still requires reading their weights. A box
that cannot hold the routed-expert working set cannot make those reads locally.
Speedwagon lets other boxes contribute memory capacity and memory bandwidth by
keeping the weights there and moving the much smaller activations.

Distribution is not free. Every intercepted layer pays a fixed coordination
cost plus worker-side handling:

```text
intercept only when:
    local work avoided > wire/process boundary + remote serve/compute cost
```

That equation has a peak. If a layer's expert weights already fit in a useful
native placement, llama.cpp's local path avoids the seam's round trip and is
normally faster. If the weights do not fit, remote execution may be the only
feasible point in the configuration space. The honest product claim is
therefore:

- **Capacity play:** run a model that cannot otherwise be held in a usable
  single-box configuration.
- **Distribution play:** aggregate memory and bandwidth from several boxes.
- **Not a general speed play:** do not expect it to beat native execution when
  the model already fits, including when stock llama.cpp can use its own
  CPU/GPU-offload controls.

The public Era-1 result is the clean capacity headline. On the cited Qwen3.5 /
3.6-A3B rigs, a roughly **21 GB** model ran from a roughly **2.5 GB**
head-resident footprint. All-40-layer remote decode measured **about 8–11
tok/s** (combined about **8.6 tok/s**, range 6–11) against local **about 19–20
tok/s**: roughly twice the latency in exchange for shedding the expert tier.
Those are noisy shared-host/network measurements, not universal performance
promises. Keep the ranges and caveats intact when quoting them. Sources:
[README.md](README.md) and [RESULTS.md](RESULTS.md).

### The native-offload counterexample

The July 19 Qwen3.5-397B campaign is the useful antidote to overselling. On the
same `a-second-box` Head Box, stock llama.cpp with dense/attention/KV on two V100s and
all routed experts in local CPU RAM measured **5.30 ± 0.03 tok/s**. The two-box
Speedwagon run over GbE measured **1.27 tok/s warm**. The single-box option
won decisively. Source:
[_sahltt/research/2026-07-19-overnight-two-box-results.md](_sahltt/research/2026-07-19-overnight-two-box-results.md).

Use that result carefully. The later SI-041 decomposition found that the 1.27
tok/s distributed cell mixed real wire cost with worker-side RAM-tier expert
reloads, so it is **not** a clean measurement of a resident wire floor. The
result still proves the decision-level point: a distributed seam configuration
can lose badly when a viable single box has a strong native offload lever. It
does not prove that the wire alone caused the entire gap.

Also keep the rigs separate:

- The 397B campaign used the `a-second-box`, with **247 GB RAM**. Do not describe this as
  “397B on a 61 GB box.”
- The `the-reference-workstation` box, with **61 GB RAM**, hosted the later SI-041 budget-fix witness
  on a **35B** model.

### What the per-intercept cost really is

There are two relevant regimes, and an agent should not conflate them.

1. With a resident expert set, the seam still pays transport, framing, process,
   and any CPU/GPU boundary cost. Era-1's resident small-model topology measured
   transport/framing as the dominant batch-1 term. Native execution avoids this
   fixed cost.
2. With a RAM-tier budget smaller than the expert working set, the partial cache
   can LRU-thrash. In the diagnosed 397B capacity configuration, the worker
   re-opened/re-probed a shard and re-materialized roughly 7 MB of expert data
   into a fresh buffer on nearly every miss. That reload work—not REOP transport
   and not the target expert matmul—accounted for about 90% of the measured
   44–52 ms/intercept on the old DDR3 box.

SI-041 is only partially resolved. The **budget half** is fixed:
`ff-worker --kcache-ram-budget-bytes=auto` calculates the owned working set and,
when host RAM can hold it, takes the full-resident path. The 35B `the-reference-workstation` witness
was byte-identical and recorded zero reloads. When RAM genuinely cannot hold
the working set, the cheap miss-serve mechanism is still deferred; an explicit
sub-working-set budget is classified `capacity_limited`, and its result must not
be presented as a resident performance floor. Sources:
[_sahltt/research/2026-07-19-intercept-cost-decomposition.md](_sahltt/research/2026-07-19-intercept-cost-decomposition.md),
SI-041 in [_sahltt/SPEC_ISSUES.md](_sahltt/SPEC_ISSUES.md), and D-265 in
[_sahltt/IMPLEMENTATION_DECISIONS.md](_sahltt/IMPLEMENTATION_DECISIONS.md).

### Placement declines work that should stay native

The Route-A sizing logic behind D-266 is a **static, offline** calculator. It
uses a per-layer expert-hit-rate heatmap, memory budgets, and separate local and
remote intercept costs to compare native CPU, partial intercepted, and native
GPU choices. It declines a layer to native execution when interception does not
pay, and only emits an intercepted placement where the break-even calculation
favors it. Later fixes made the optimization exact and made unrealizable v0
placements fail loudly.

This is not a dynamic runtime re-placer. Full `dynamic` placement remains out of
v0 scope. The practical rule for an operator is simpler: **keep what fits on the
native path; intercept only the genuine spill.** Sources: D-266 and D-268/D-269
in [_sahltt/IMPLEMENTATION_DECISIONS.md](_sahltt/IMPLEMENTATION_DECISIONS.md).

## How to guide your human

Set expectations before discussing topology or benchmarks.

> The model's bulky expert weights live on other machines, while the small
> latency-sensitive part stays on the head. That lets the machines pool memory,
> but every remote layer adds a round trip, so the trade is capacity for latency.

Then help the human make the decision in this order:

1. Establish the best viable native baseline first, including llama.cpp's own
   CPU/GPU offload. If that configuration fits and is fast enough, use it.
2. Work out what genuinely does not fit: whole layers, the routed-expert tier,
   or only part of that tier. Do not remote weights merely because remoting is
   available.
3. Let the static placement calculation decline holdable layers to native
   execution. Treat an unrealizable placement as a design correction, not a
   prompt to bypass the refusal.
4. Size every worker's resident set before promising performance. Prefer
   full-resident operation where possible; label a below-working-set RAM tier
   `capacity_limited` and explain the current reload penalty.
5. Quote a measured range from the matching model, quant, topology, and hardware.
   Never turn the Era-1 8–11 tok/s range into a guarantee for a different rig.

The sentence to avoid is “this makes models faster by spreading them across
machines.” The accurate sentence is “this can make an otherwise infeasible
model runnable by spreading its expert memory across machines, at a measurable
latency cost.”

## Build and run it

The supported path is a source build. The Python wheel does not yet provide a
complete wheel-only installation of `ff-head`, `libffkggml.so`, and the private
frontend binaries.

### 1. Materialize the pinned fork and build the native pieces

From the repository root:

```bash
bash scripts/checkout_fork.sh

cmake -S cpp/ff_llama.cpp -B cpp/ff_llama.cpp/build-ff-on \
  -C cmake/portable-x86-64-v2.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SPEEDWAGON=ON \
  -DLLAMA_OPENSSL=OFF

cmake --build cpp/ff_llama.cpp/build-ff-on -j \
  --target ff-head ffkggml llama-tokenize _ff_llama-cli

bash scripts/check_x86_64_v2.sh --self-test cpp/ff_llama.cpp/build-ff-on

cd python
uv sync
```

`scripts/checkout_fork.sh` materializes the fork-as-patch checkout at the pinned
llama.cpp release (`b9867`, upstream commit
`152d337fadb93c2a099653c4072d5512c92c5bfd`). The flag-on build places the
native artifacts under `cpp/ff_llama.cpp/build-ff-on/bin/`, where the Python
wrappers look for them. The release baseline is **x86-64-v2** (SSE4.2; no
AVX/FMA/BMI2), tested down to 2012 Sandy Bridge. The release cache is mandatory:
ggml target-local `-m*` flags can override a global `-march`, so a configure that
omits it is not a portable release build. The objdump gate must pass over the
complete build tree: final ELF files, standalone objects, and every GNU regular/thin-
archive member. A box running a `ggml_cpu` lane needs `libffkggml.so`;
a Head Box needs the relevant head/frontend binary. See the narrower, exercised
recipe in [docs/full-start.md](docs/full-start.md) (the short-form build is
[docs/quickstart.md](docs/quickstart.md)).

UI build note (todo-2-43f, closed): `_ff_llama-server` builds from a clean checkout
with **zero UI network fetch**. The release cache pins `LLAMA_BUILD_UI=OFF` /
`LLAMA_USE_PREBUILT_UI=OFF`, so `llama-ui` provisions an **empty asset table** and no
embedded upstream web UI is compiled in — and a flags-OFF build is empty regardless of
any cached or hand-carried `tools/ui/dist` (the provisioning script's determinism guard
ignores it). A stranger's build is therefore unaffected: `ff chat` serves the branded
Speedwagon UI via `--path` and `ff serve` is headless, so no `ff` command needs an
embedded asset. The upstream embedded UI is a one-line opt-in
(`-DLLAMA_BUILD_UI=ON -DHF_UI_VERSION=b9867`). See
[docs/full-start.md](docs/full-start.md).

Run the remaining commands from `python/`, normally as `uv run ff ...` and
`uv run ff-worker ...`.

### 2. Inspect the source model

Canonical splitting is source-only; `swarm.yaml` is authored afterward and never
enters canonical bytes or identities.

```bash
uv run ff model inspect /absolute/path/model.gguf
```

Use the emitted model metadata when later authoring a topology template under
[docs/swarm-templates/](docs/swarm-templates/). Do not hand-invent model
dimensions when `ff model inspect` can read them from the GGUF.

### 3. Split and verify the artifacts

```bash
uv run ff model split \
  --source /absolute/path/model.gguf \
  --out /absolute/path/canonical-model

# Offline object integrity (explicitly not a completeness proof):
uv run ff model verify-split \
  --manifest /absolute/path/canonical-model/manifest.yaml

# Reopen the complete source to prove source-relative completeness:
uv run ff model verify-split \
  --manifest /absolute/path/canonical-model/manifest.yaml \
  --source /absolute/path/model.gguf
```

`ff model split` writes one dense head, the complete routed-expert bank, and the
canonical manifest. It takes no swarm, placement, or head-mode argument. Author
`swarm.yaml` separately, then use `ff wip model create-meta-package` to bind the
unchanged canonical objects to that deployment.

### 4. Start the existing workers

On every Expert Box, start one process for each declared worker node and wait
for its `serving Node` line:

```bash
uv run ff-worker --from-swarm /absolute/path/swarm.yaml --as <node-name>
```

The hyphen matters. **`ff-worker` exists today. `ff worker` does not.** The
latter is planned together with discovery but is still at spec-drafting state.
Do not write instructions that tell an operator to run it.

Workers must be running before both `ff verify` and a head frontend. The public
lifecycle is therefore:

```text
inspect source → canonical split → source-complete verify → author swarm/package
    → start ff-worker processes → ff verify → ff run | ff cli | ff chat | ff serve
```

This ordering corrects a tempting but invalid sequence: `ff verify` contacts
each worker's management socket, so it cannot be the step that precedes worker
startup.

### 5. Validate the live swarm

```bash
uv run ff verify --config /absolute/path/swarm.yaml
```

This runs describe/Builder validation without inference or a plan push. It
checks model facts, placement, lane ownership, worker readiness, and per-box
footprints. Fix every failure it names before launching a frontend.

### 6. Choose the head frontend

The actual `ff` subcommand surface in `python/ff/cli.py` is:

| Command | Purpose |
|---|---|
| `ff inspect` | Read a source GGUF and emit model/swarm facts. |
| `ff split` | Create a head, shards, and manifest. |
| `ff split-verify` | Check a split against its manifest. |
| `ff verify` | Run Builder/worker validation only. |
| `ff run` | Run the one-shot self-provisioning decode path. |
| `ff cli` | Run the interactive REPL through `_ff_llama-cli`. |
| `ff chat` | Run the branded browser chat and same-origin `/v1` API; default port **8985**. |
| `ff serve` | Run the headless OpenAI-compatible `/v1` API; default port **8967**. |

Examples:

```bash
uv run ff run --config /absolute/path/swarm.yaml \
  --prompt-file prompt.txt --n-predict 32

uv run ff cli --config /absolute/path/swarm.yaml
uv run ff chat --config /absolute/path/swarm.yaml
uv run ff serve --config /absolute/path/swarm.yaml
```

Port **8915** appears in `python/ff_tui/`, but the TUI marks its management/stats
feed as mocked/future and is not wired into `ff run`, `ff chat`, or `ff serve`.
Do not tell an operator that a universal management service is listening there.

### Namespace hygiene: never launch a bare llama.cpp frontend

Never invoke a seam-enabled binary as bare `llama-cli` or `llama-server`. The
project's private binaries are `_ff_llama-cli` and `_ff_llama-server`, and the
supported user entry points are the `ff` wrappers. The wrapper validates the
swarm, provisions the seam, and reports prerequisite failures under this
project's name. If a seam or provisioning path fails, support logs should
attribute it to Speedwagon rather than making it look like an upstream
llama.cpp crash.

The leading-underscore binaries are implementation details. Use `ff cli`,
`ff chat`, and `ff serve` unless diagnosing the wrapper itself.

## The required two-pass bring-up

Bring up a new model/topology in two passes. The passes require **different
splits**, not merely a different runtime flag.

### Pass 1: local prefill, distributed decode

Author a swarm with `operational.prefill_local: true`, split it with
`--prefill-local`, then run:

```bash
uv run ff run --config swarm-prefill-local.yaml --prefill-local \
  --prompt-file prompt.txt --n-predict 32
```

The head retains all expert weights, prefill runs locally, and only batch-1
decode crosses REOP. This is the gentler wiring/plan/dispatch test, but its
near-full-size head is not the capacity result.

### Pass 2: full dispatch

Author and split a second swarm with `operational.prefill_local: false`, then
run without the flag:

```bash
uv run ff run --config swarm-full.yaml \
  --prompt-file prompt.txt --n-predict 32
```

Now prefill and decode both dispatch for intercepted layers, exercising the
batched-activation path and the small head that creates the capacity win. A head
is bound to the swarm used to split it; do not reuse the pass-1 head with the
pass-2 swarm. Full detail: [docs/two-pass.md](docs/two-pass.md).

## Correctness is the contract

“It produced plausible text” is not the acceptance test. For the proven
same-engine, same-CPU-precision path, use a paired local reference and preserve
all inputs and sampling settings.

1. Produce a stock-local oracle at the pinned upstream commit. Do not use the
   patched fork with its feature flag disabled as the oracle.
2. Run an all-`decline` placement. It exercises the control plane while keeping
   expert math native; it must match local.
3. Run the intended `intercept` placement with the same prompt, model, quant,
   build, precision, and deterministic sampling.
4. Compare the saved token streams:

   ```bash
   cmp distributed_tokens.txt local_tokens.txt && echo BYTE-EXACT
   ```

5. Confirm that the distributed transcript shows actual dispatch:
   `mode=wire` **and** `seq_published>0`, with zero sequence gaps and normally
   `drops=0`. `mode=wire` by itself is not evidence of interception because an
   all-decline session also uses wire mode.

Token equality is a useful directional canary; by itself it is coarser than a
logit comparison. The repository's stronger byte-exact claims come from the
dedicated evidence rungs through the production dispatch path. Across a
different engine, device arithmetic, or bf16/fp16 precision, use the documented
functional near-equality envelope and do **not** relabel it byte-exact. See
[docs/verifying-correctness.md](docs/verifying-correctness.md).

For the stage ordering and failure semantics, see
[docs/lifecycle.md](docs/lifecycle.md). For real bring-up failures—swarm SHA
mismatch, cold-load timeouts, OOM, stale sockets, and co-residency pinning—see
[docs/troubleshooting.md](docs/troubleshooting.md).

## Honest scorecard

### What works at this repository state

- **Distributed MoE decode through REOP.** Multi-box execution is real, not a
  simulator; a three-box 35B swarm has a byte-identical single-box reference
  witness in the current project record.
- **Byte-exact same-engine correctness.** The CPU worker delegates to stock ggml
  numeric primitives, and the same-engine/same-precision production path has
  committed local-vs-distributed evidence.
- **The public capacity demonstration.** Roughly 21 GB of model was run from a
  roughly 2.5 GB head footprint at about 8–11 tok/s, versus local about 19–20
  tok/s on the named rigs. This is a capacity result, not a speed result.
- **Source-built worker backend.** `backend: ggml_cpu` reaches the measured
  quantized ggml worker through `ff-worker`; the old profiling harness is no
  longer the only way to reach that kernel.
- **Caching and residency machinery.** The worker has hot-expert cache budgets,
  roster/pinned modes, RAM and device residency tiers, residency controls, and
  working-set-aware `--kcache-ram-budget-bytes=auto`. These mechanisms do not
  erase the open capacity-spill miss cost described under SI-041.
- **CLI and server command surfaces.** `ff run`, `ff cli`, `ff chat`, and
  `ff serve` exist, and chat/serve use the private seam-enabled llama.cpp
  frontends. They are new integration surfaces with the hardening caveats below.

### Architecture reach: executed versus admitted

Do not turn loader admission into a public support claim. The current
[README.md](README.md) “Architecture reach” section makes this exact distinction:

- **Executed/verified:** Qwen3.5-A3B and DeepSeek-V2-Lite were run in byte-exact
  end-to-end A/B checks between the fork-reuse builder and the deployed mirror.
  DeepSeek's shared experts remained head-local. SmallThinker-4B ran end-to-end
  through the ReLU-capable mirror.
- **Admitted but not executed here:** `qwen2moe`, `qwen3moe`, and `olmoe`.
  Admission means the loader accepts them; it does not mean this project has an
  end-to-end public support witness for them.

The deployed mirror directly covers separate gate/up gated forms with SiLU,
GELU, ReLU, or SwiGLU-OAI, optional per-component bias, plus ungated ReLU². On a
CPU lane, shapes outside the mirror—such as fused gate/up, expert-scale
sidecars, or a SwiGLU clamp—can use the extracted `ff_build_moe_ffn` builder from
the fork. A non-CPU lane rejects an uncovered shape rather than silently using
that CPU fallback. Shared/always-on experts remain head-local by v0 design.

Quant and ISA reach beyond the exercised matrix is an architectural argument,
not a benchmark matrix. Q4_K/Q5_K/Q6_K were empirically exercised on the named
Qwen models; other ggml-supported quants and CPU ISAs are expected by
construction and must be described as unverified until run.

### What does not work, or is deliberately outside v0

- **No concurrent/multi-slot inference.** The frontends force a single slot;
  this is not a multi-user serving stack.
- **No dynamic runtime placement.** Route A is an offline heatmap/sizing
  calculation. General runtime rebalancing is future work.
- **One intercept is in flight.** REOP Migration Stages A/B, multiplexing, and
  pipelining are not v0 capabilities.
- **FFSW is local-only.** `tcp://` is excluded on the ff-seam control-plane
  channels; they use local IPC. Do not confuse that with REOP, which does support
  TCP to remote Expert Boxes.
- **No blanket GPU-backend claim.** `CLAUDE.md` records GPU backends as outside
  the original v0 baseline; later work added the explicitly documented
  `pytorch_cuda`, `ggml_cuda`, and `ggml_vulkan` lanes. Treat those as bounded,
  measured extensions, not permission to claim arbitrary GPU/backend support.
  The builder fallback for uncovered FFN shapes remains CPU-only.
- **MTP is not part of the normal v0 distributed contract.** The original v0
  scope admits schema hooks but excludes general MTP/NextN execution. Later
  profiling exercised a single trained head; remote MTP placement and
  deep-branched multi-head execution are not shipped promises.
- **Offline split artifacts remain the normal distributed path.** Workers consume
  `.gguf_ff` shards. A complete packaged split-set distribution experience is
  not yet available.
- **The Python wheel is incomplete as a standalone install.** Native head,
  worker-kernel, and private frontend artifacts still require a source build.
- **`ff worker` and zero-config discovery do not exist.** Use `ff-worker` and an
  explicit `swarm.yaml` today.

### Live issues an agent must disclose

- **SI-041 — partially resolved.** Auto-budgeting removes reloads when RAM holds
  the working set. Cheap serving when RAM is genuinely smaller than the working
  set is deferred, so `capacity_limited` results remain reload-contaminated.
- **SI-042 — fix implemented, review/release gate still open.** Release builds now load the
  repo-owned x86-64-v2 cache, explicitly disable post-v2 ggml ISA variants, and objdump-scan
  every distinct ELF; the exact bundle passes 99/99 CPU cases on Sandy Bridge without SIGILL.
  Do not call the release gate closed until both review lanes accept and canonical CI is rerun
  past its inherited todo-2-26 cited-path blocker.
- **SI-043 — resolved.** The live `router_top_k` scalar read now derives the
  architecture from the loaded model and fails loudly if top-k cannot be
  resolved. Do not continue describing SI-043 as open.
- **SI-044 — open and release-relevant.** The default llama.cpp fit probe can
  consume the one-shot live-ghost override before the real frontend model load,
  leaving the retained model without its `GhostState`. This affects live
  regular-GGUF frontend loading; it is distinct from the resolved SI-043 scalar
  read.
- **Frontend process debt.** The `ff_provision` extraction, private CLI/server
  targets, wrapper command family, and web UI were built without the project's
  normal planner, independent-review, and closeout passes. The project rates the
  wiring risk low because it sits over a byte-exact core, but it is not yet fair
  to call these surfaces fully hardened. The carried fork delta is the piece
  specifically marked for pre-release review.
- **Server-build asset debt.** The upstream UI asset fetch used during a fresh
  server build is recorded as broken; a portable stranger-facing workaround is
  still release work.

The authoritative status text for SI-041 through SI-044 is in
[_sahltt/SPEC_ISSUES.md](_sahltt/SPEC_ISSUES.md). The public project should not
be described as released or production-ready while the fix-before-release items
remain open.

## Current boundaries: where the edge is

These are directions, not promised dates.

- **In-process/in-graph seam for local speed.** Keep the seam abstraction but
  execute locally resident experts as native graph work rather than crossing a
  process and PCIe boundary. Remote experts would continue to use REOP.
- **Cheap genuine capacity-spill serving.** Finish SI-041 for machines whose RAM
  cannot hold their owned working set. The mechanism is intentionally undecided
  pending comparison of mmap views, cached shard metadata/resident bytes,
  in-graph gather, and tier/prefetch designs.
- **Lower-cost fabric.** Measure faster Ethernet and InfiniBand/RDMA, then attack
  serial round trips with fewer trips or pipelining. Ordinary GbE works for
  correctness; it is not the performance endpoint.
- **Zero-config discovery.** Turn the planned `ff worker` command and discovery
  protocol into a real, reviewed capability. Until then, topology and endpoints
  are explicit and workers are started manually.
- **Broader model coverage.** Execute the admitted architectures, broaden the
  small-model and frontier-model witness set, and keep public support limited to
  models with actual end-to-end evidence.
- **Distribution-friendly split sets.** Package split artifacts for common
  models or replace thousands of shards with a packed or base-file byte-range
  map. Qwen 35B is the planned pilot; there is no promised delivery date.
- **Release hardening.** Close the old-CPU build issue, the live-ghost frontend
  lifecycle issue, native-artifact packaging, server asset reproducibility, and
  the skipped frontend review work.

The direction and commitment level for these items are recorded in
[_sahltt/roadmap.md](_sahltt/roadmap.md); it is a boundary map, not a schedule.

## Public reading path

An agent does not need to copy every detail from this file into its answer. Point
the human to the document that owns the next question:

- First successful run: [docs/quickstart.md](docs/quickstart.md)
- Concept and data movement: [docs/how-it-works.md](docs/how-it-works.md)
- Session ordering: [docs/lifecycle.md](docs/lifecycle.md)
- Two-pass bring-up: [docs/two-pass.md](docs/two-pass.md)
- Correctness/oracle discipline:
  [docs/verifying-correctness.md](docs/verifying-correctness.md)
- Failure diagnosis: [docs/troubleshooting.md](docs/troubleshooting.md)
- Terminology: [docs/glossary.md](docs/glossary.md)
- Public measured evidence and caveats: [RESULTS.md](RESULTS.md)

When public prose and older results prose disagree about architecture reach, use
the newer “Architecture reach” section in [README.md](README.md). In particular,
do not repeat RESULTS.md's older statement that the graph is fixed to a single
SwiGLU-MoE shape; the `ff_build_moe_ffn` reuse fallback and the executed ReLU
path supersede it.
