"""T21 A.4 — the M1r/P1 Python worker launcher (test-side; ZERO ff_worker product edits).

The T21 profiling suite needs the PRODUCTION `ff_worker.Receiver` running under two backends,
launched identically so the only difference between the legs is the backend:

  * M1r (`--backend pytorch_cpu`) — the real shipped `PytorchCpuBackend` (the K_torch datum;
    the production worker path, re-referenced under the T21 profiling config).
  * P1  (`--backend null`)        — a test-side `NullBackend` that loads + describes exactly like
    the real backend (so plan-validation and the loaded-experts map are real) but computes NOTHING
    beyond `out.zero_()`. Isolates the Python worker-process tax (pyzmq recv/validate/views/GIL/
    response marshal) with no kernel compute — PY comes from Δ(P1)−Δ(P2), K_torch from Δ(M1r)−Δ(P1).

Mechanism (mirrors `_t14_fault_worker.py`, a proven zero-product-edit pattern): for the null leg we
substitute the backend the worker startup actually instantiates by patching the **`ff_backends.BACKENDS`
registry** entry — which `ff_worker.startup` now resolves the Lane Runner backend through (T20 D-122 (startup BACKENDS-registry dispatch)
made the registry dispatch first-class, retiring the earlier `startup.PytorchCpuBackend` hardcode +
its monkey-patch). Then hand off to the UNMODIFIED `ff_worker.cli.main`. No edit to any product file.

The null "compute" is a BACKEND SUBSTITUTION, not the seam DECLINE mode and not a wire verb (hld §2
hazard): layer mode stays INTERCEPT, the full 5-frame request is validated, and a FULL-SIZE
(n_tokens×hidden×esize) zero payload is marshaled back — `out.zero_()` guarantees the full bytes
(a no-op would leak stale buffer bytes; the Dispatcher panics on an undersized response, R8b).

Run:  python -m profile_worker --backend {pytorch_cpu|null} --from-swarm S --as N
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ff_backends.pytorch_cpu import PytorchCpuBackend


class NullBackend(PytorchCpuBackend):
    """P1: loads + describes like the real backend (real shard load at startup, real
    `loaded_experts` for validation) but computes NOTHING — `compute()` zero-fills the
    request-scoped `out` buffer and returns.

    The `out.zero_()` is load-bearing: the Receiver reuses one preallocated out buffer across
    requests, so a no-op `compute()` would leave stale bytes from a prior request in the response
    (the U-9 defeat proves this). Zeroing the WHOLE out buffer marshals the full-size payload the
    Dispatcher requires (never an undersized short-circuit)."""

    def compute(self, activation, token_idx, expert_indices, expert_weights,
                layer_idx: int, out) -> None:  # noqa: D401
        out.zero_()


def install_null_backend() -> None:
    """Substitute NullBackend in the `ff_backends.BACKENDS` registry — the mechanism
    `ff_worker.startup` now resolves the Lane Runner backend through (T20 D-122 (startup BACKENDS-registry dispatch)). No product
    file is edited."""
    import ff_backends

    ff_backends.BACKENDS["pytorch_cpu"] = NullBackend


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    backend = "pytorch_cpu"
    if "--backend" in argv:
        i = argv.index("--backend")
        backend = argv[i + 1]
        del argv[i:i + 2]

    if backend == "null":
        install_null_backend()
    elif backend != "pytorch_cpu":
        print(f"profile_worker: unknown --backend {backend!r} (pytorch_cpu|null)", file=sys.stderr)
        return 2

    # Hand off to the UNMODIFIED production worker CLI (--from-swarm/--as passthrough).
    from ff_worker.cli import main as worker_main
    return worker_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
