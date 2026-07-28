**machine written, not yet human edited**

# Speedwagon quickstart

> **v0.1 is a research-grade, proof-of-concept, pre-alpha release.** It proves the core
> idea works; polish comes next (human ease-of-use is the 0.3/0.4 arc). **The supported
> v0.1 quickstart for humans is: point a coding agent at
> [`README-FOR-ROBOTS.md`](../README-FOR-ROBOTS.md) and ask it to get you running.**
> The commands below are the reference path that agent — or a determined human — will follow.

Run a distributed MoE on one box in a handful of commands. This is the short form;
the fully-explained walkthrough (every check, the stranger-test reference) is
[full-start.md](full-start.md).

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — install with
  `curl -LsSf https://astral.sh/uv/install.sh | sh`. uv provisions Python 3.12
  itself; you do not install Python separately.
- **git**.
- A **C++ compiler toolchain** — CMake, a C++17 compiler, and GNU binutils.

x86-64 Linux, plus enough RAM and disk for your model and its split head and expert bank.

## Setup and compile

```bash
# TODO(release flip): swap to the speedwagon-quickstart-0.1 repo when it is published.
git clone https://github.com/tedtieken/frankenfence-seam.git
cd frankenfence-seam
git switch --track origin/sahltt-dev          # until a release tag is published
bash scripts/quickstart.sh                     # checkout fork + build + uv sync
```

`scripts/quickstart.sh` is a thin, fail-loud wrapper over the exact steps in
[full-start.md §2](full-start.md#2-materialize-and-build-the-pinned-fork). Every `ff`
command below runs as `uv run --project python ff ...`.

## Single box, pre-cut model (VRAM+RAM tier)

You have a cut model directory `$MODEL` (a `head.gguf_ff`, its expert shards, and a
`manifest.yaml`) and its original `$SOURCE` GGUF.

```bash
export MODEL=/path/to/cut-model
export SOURCE=/path/to/original.gguf

# verify the cut against the original
uv run --project python ff model verify-split --manifest "$MODEL/manifest.yaml" --source "$SOURCE"

# generate + validate a same-box swarm.yaml (scaffold reads model facts from --source)
uv run --project python ff yaml scaffold \
  --source "$SOURCE" --worker 127.0.0.1:19001:19002:19003 \
  --head-path "$MODEL/head.gguf_ff" --shard-root "$MODEL" --config swarm.yaml
uv run --project python ff yaml validate --config swarm.yaml
```

Start the worker (leave it running), then one frontend:

```bash
# terminal 1 — the expert worker
uv run --project python ff worker --from-swarm swarm.yaml --as worker-0

# terminal 2 — pick a frontend (each prints `plan ACCEPTED` once the worker is ready)
uv run --project python ff run cli   --config swarm.yaml                 # terminal REPL
uv run --project python ff run chat  --config swarm.yaml --port 8985     # browser UI
uv run --project python ff run serve --config swarm.yaml --port 8967     # OpenAI-compatible API
```

> There is no `ff run --model <dir>` shortcut yet: today you generate a `swarm.yaml`
> from the model, then run with `--config`. Direct-model ergonomics are a recorded
> 2.1 wish (todo-2-47), not a current feature.

## Single box, cutting your own model

Start from one original MoE GGUF, produce the cut set yourself, then use it exactly
as above (`./cut` becomes your `$MODEL`):

```bash
export SOURCE=/path/to/original.gguf
uv run --project python ff model inspect "$SOURCE"                       # optional: see arch/layout
uv run --project python ff model split --source "$SOURCE" --out ./cut --checksum-manifest
uv run --project python ff model verify-split --manifest ./cut/manifest.yaml --source "$SOURCE"
```

## Multiple boxes (pre-cut, remote-RAM tier)

Head on one box, expert worker(s) on another. On each **worker box**, clone and build
as above, copy the cut set over, then serve its node from the shared `swarm.yaml`:

```bash
uv run --project python ff worker --from-swarm swarm.yaml --as expert-box-0
```

Draft the multi-box `swarm.yaml` from an annotated template
([swarm-templates/two-box-tcp.yaml](swarm-templates/two-box-tcp.yaml)); the
worker-onboarding checklist (SSH, endpoints, `diagnose-bindings` pre-flight) is in
[adding-workers.md](adding-workers.md).

## More complex topologies

Multi-lane expert partitioning, mixed backends, and larger fleets are beyond this
page. Read [full-start.md](full-start.md) for the fully-explained walkthrough — or,
suggested, have a coding agent read `README-FOR-ROBOTS.md` at the repo root and guide
you through standing up the topology you want.

See also [troubleshooting.md](troubleshooting.md).
