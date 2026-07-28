**machine written, not yet human edited**

# Troubleshooting

The real failure modes from this project's own bring-up history, with the symptom,
the cause, and the fix. Most are fail-fast by design: Speedwagon would rather
stop loudly than compute against the wrong weights.

---

## `Illegal instruction` / SIGILL in `ggml_cpu_init` on an older x86 CPU

**Symptom.** A worker or Head binary exits with SIGILL during startup, often in
ggml's fp16-table initialization, before it serves a request. This was reproduced
on 2012 Sandy Bridge Xeons when an apparently "portable" build leaked BMI2
`shlx` code.

**Cause.** The build did not use Speedwagon's release CPU cache. `GGML_AVX=OFF`
or a global `-march=x86-64-v2` alone is insufficient: ggml can append
post-baseline target-local flags (`-mbmi2`, `-mfma`, and related flags) later.

**Fix.** Reconfigure from a clean build directory with:

```bash
cmake -S cpp/ff_llama.cpp -B cpp/ff_llama.cpp/build-ff-on \
  -C cmake/portable-x86-64-v2.cmake \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_SPEEDWAGON=ON -DLLAMA_OPENSSL=OFF
cmake --build cpp/ff_llama.cpp/build-ff-on -j
bash scripts/check_x86_64_v2.sh --self-test cpp/ff_llama.cpp/build-ff-on
```

The supported release baseline is **x86-64-v2** (SSE4.2; no AVX/FMA/BMI2),
validated on Sandy Bridge. Do not distribute a CPU build unless the objdump scan
passes the complete build tree: final ELF files, standalone objects, and every
GNU regular/thin-archive member.

---

## Canonical manifest/ID/hash binding failure

**Symptom.** `ff run` or `ff worker` reports that a canonical manifest is missing,
a head/bank ID differs, an assigned shard hash differs, or filename-only inference
was refused.

**Cause.** Canonical GGUFs deliberately contain no swarm hash or placement. The
separate manifest/meta-package binds immutable model objects to one deployment.
The resolved `model.head_path` / `model.shard_root`, canonical manifest, and package
must describe the same head and complete bank.

**Fix.** First verify the immutable set:

```bash
ff model verify-split --manifest canonical-model/manifest.yaml
```

This is the integrity-only copied-set check. If source completeness is in doubt,
add `--source model.gguf`; only that mode can prove no dense source tensor is missing.

Then regenerate only the deployment package from the current swarm and pass its
path to every canonical worker and run process:

```bash
ff wip model create-meta-package \
  --manifest canonical-model/manifest.yaml --config swarm.yaml --out deployment-package
export FF_META_PACKAGE="$PWD/deployment-package/meta-package.yaml"
ff worker --from-swarm swarm.yaml --as NODE_NAME
ff run cli --config swarm.yaml
```

Do **not** re-split merely because topology, endpoints, tiers, or box count changed.
Do not hand-edit object hashes or IDs. An absent `frankenfence.swarm_yaml_sha256`
on a canonical head is correct (`not applicable`). The old `ffsw_sha_mismatch`
remains meaningful only for explicit legacy/non-canonical heads.

---

## `plan_ack timeout` on a cold load - raise frontend timeouts

**Symptom.** A large model reports a bounded plan/ack or readiness timeout while
the worker or head is still loading.

**Cause.** The plan ack is sent only after the private frontend finishes loading the
head and provisioning the Dispatcher. A cold, multi-gigabyte head can take minutes.
The direct `cli`, `serve`, and `chat` frontends default to 180 seconds; the internal
`ff wip run-oneshot` harness has shorter laboratory-oriented defaults.

**Fix.** Raise both windows on the exact frontend you are running, for example:

```bash
ff run serve --config swarm.yaml --ready-wait-ms 300000 --ack-timeout-ms 300000
```

`--ready-wait-ms` bounds worker readiness/describe; `--ack-timeout-ms` bounds the
post-launch plan handshake. Increase them deliberately for a cold large model, not
to hide a worker that never reaches its documented readiness marker.

---

## The worker is OOM-killed

**Symptom.** The worker process vanishes mid-load or mid-run; `dmesg` shows an
`Out of memory: Killed process ... ff-worker`. `ff run` then fails to reach the
worker.

**Cause.** A `ggml_cpu` worker loads and repacks its assigned shards into RAM
(the repacked fast-path buffers). Too many experts on one lane, or too little
free RAM, and the kernel kills it. Each frontend prints the Builder's per-box
footprint summary before launch; check it against free RAM before continuing.

**Fix.** Give the worker more RAM, or split the experts across more lanes/workers
(see [swarm-templates/n-lane.yaml](swarm-templates/n-lane.yaml)). Run
`ff wip doctor --config swarm.yaml` before launch, then compare the frontend's
printed footprint summary with free RAM.

---

## `worker never became ready` - stale sockets or a dead worker

**Symptom.** `ff wip doctor`, `ff swarm describe`, or a frontend waits out
`--ready-wait-ms`, then reports `worker never became ready within N ms` /
`describe timed out`.

**Causes and fixes.**

- **No worker running.** Diagnostics and frontends reach workers over their
  management sockets; the worker must be up first. Start it
  (`ff worker --from-swarm ... --as NODE`) and confirm it printed
  `ff-worker: serving Node 'NODE'`.
- **Stale `ipc://` socket files / zombie workers.** A worker that died uncleanly
  can leave `.sock` files or a process bound to the endpoint. Identify and stop
  the exact process for this swarm, then remove only that swarm's stale socket
  directory before restarting; do not use a broad `pkill`.
- **Missing socket directory.** For an `ipc://` swarm the parent directory of each
  `.sock` must exist before the worker binds — `mkdir -p` it.
- **`tcp://` unreachable.** For a two-box swarm, the worker's ports must be open
  and the `connect` address must be the Expert Box's real LAN IP.

---

## A same-box run is much slower than expected — co-residency pinning

**Symptom.** On one machine, decode is far slower than the raw kernel benchmark
suggests — sometimes several times slower.

**Cause.** When the head and a worker share a Box (same-Box **and** all endpoints
`ipc://`), the launcher pins them onto **disjoint physical cores** so they stop
fighting over the same silicon. The important refinement: an over-set `num_threads`
used to pin more worker threads than the worker's core slice — measured at
**410 ms/tok vs 107 unpinned**, a **4.1× regression**. A coherent pin now **caps**
the worker's threads at the number of cores in its slice.

**Fixes / knobs.**

- **Don't over-request threads on a same-box swarm.** Set `num_threads` at or
  below half your physical cores; more than the pinned slice can never help.
- The direct `ff run cli`, `ff run serve`, and `ff run chat` frontends apply the
  automatic policy and print each process's pinning decision on an observable
  transcript line. The experimental policy override belongs to the internal
  `ff wip run-oneshot` harness, not the stable frontend commands.
- Co-residency pinning only engages for `ipc://` same-box workers. A `tcp://` or
  remote worker is never pinned (it owns its own box's cores).

---

## First run of a cold model is ~1.5× slower than warm

**Symptom.** The first decode after a fresh split (or a reboot) is noticeably
slower than subsequent runs; a large `prefill_local` head takes minutes just to
`describe`.

**Cause.** Cold page cache. The head file and the shards are read from disk the
first time; the fast repack path and the OS page cache only pay off once the bytes
are resident. In this project's noisy-host measurements this cold/warm gap was
around **~1.5×**, and a cold `describe` of a ~2.6 GB head took a few minutes of
pure I/O (not a hang).

**Fix / expectation.** Warm the model first (a throwaway short run), or just
expect the first run to be slower. Shipped cache-control knobs on `ff worker` help
here: the hot-expert cache (`--kcache-layer-bytes N` sets an LRU byte budget,
`--kcache-roster PATH` pins a fixed expert set, `--kcache-pinned` keeps it
resident) and the CPU weight-residency modes (`--kggml-residency {legacy,prefault,
mlock-best-effort,mlock-required}` — `legacy` is the default, `mlock-required`
fails the load before bind if the lock can't be taken — plus `--kggml-drop-after-load`
to advise shards out of the page cache after load). See `ff worker --help`. (Fully
automatic pre-warm / LRU eviction *policy* tuning is still a roadmap refinement.)

---

## General: read the fail-fast message

Speedwagon names the offending field or the failing check in almost every error
(a metadata mismatch names the field; a sha mismatch names both shas; a placement
error names the layer). The error text is the fastest path to the cause — it is
written to be read.
