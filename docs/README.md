**machine written, not yet human edited**

# Speedwagon documentation

Operator-facing docs for running Speedwagon on your own hardware. For the
project overview (motivation / results / limitations / roadmap) start at the
[root README](../README.md); for the measured Era-1 evidence see
[RESULTS.md](../RESULTS.md).

## Start here

- **[quickstart.md](quickstart.md)** — the short form: prerequisites, a one-line
  build, and the fewest commands to a running box (verify → generate `swarm.yaml` →
  run), on one machine. Start here.
- **[full-start.md](full-start.md)** — the complete, every-check-explained
  walkthrough (the stranger-test reference). Every command was run in a clean shell
  this pass except two called-out steps (`uv sync` from an empty cache and the model
  download, both satisfied from a local artifact); it marks exactly what was and
  wasn't re-run. Reach for it when you want the reasoning behind each step or are
  debugging a specific stage.

## Reference

- **[adding-workers.md](adding-workers.md)** — bring an Expert Box into a swarm. The
  secure default (SSH keys + explicit endpoints) leads; `ff worker diagnose-bindings`
  is the pre-flight; zero-config LAN discovery is a loudly-fenced, INSECURE convenience.
- **`ff inspect <your.gguf>`** — the on-ramp: prints the paste-ready
  `model.metadata` block, the model's classification + proven-set status, and the
  layer map, so you author a `swarm.yaml` without guessing (metadata-only read, <2 s).
- **[swarm-templates/](swarm-templates/)** — annotated `swarm.yaml` starting
  points: same-box `ipc`, two-box `tcp`, and N-lane (experts partitioned across
  workers).
- **[lifecycle.md](lifecycle.md)** — the split → start-workers → describe/verify →
  plan-sync → run lifecycle and why the ordering is fixed.
- **[two-pass.md](two-pass.md)** — why canonical prefill and decode share one
  bank-only boundary and why full/dual-head modes are rejected.
- **[verifying-correctness.md](verifying-correctness.md)** — the oracle /
  byte-exact discipline in operator terms.
- **[troubleshooting.md](troubleshooting.md)** — the real failure modes (plan sha
  mismatch, ack timeouts on cold loads, OOM-killed workers, stale sockets,
  co-residency slowdowns, cold page cache).

## For implementers

- The eleven specification documents (the per-domain authority for anyone
  implementing against the wire or the artifacts) ship under
  [`docs/specs/`](specs/) in the public tree.
