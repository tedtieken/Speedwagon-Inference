"""T14 §5.3.2 fault-backend shim (packet D4).

A subprocess entry point that registers a compute-raising backend into
``ff_backends.BACKENDS`` under the ``pytorch_cpu`` key, then hands off to the
real ff-worker CLI ``main``. The backend loads + describes normally (so describe
and plan validation succeed) but RAISES on the first ``expert_compute`` — the
worker then replies a REOP error frame, the Dispatcher panics, and ``ff run``
must terminate fatally with the worker's error string surfaced.

This is a TEST FIXTURE injected via the public BACKENDS registry — no product
registry change (D4). Run as:  python -m _t14_fault_worker --from-swarm S --as N
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ff_backends
from ff_backends.pytorch_cpu import PytorchCpuBackend


class _FaultOnComputeBackend(PytorchCpuBackend):
    """Loads/describes like the real backend; raises on the first compute()."""

    def compute(self, *args, **kwargs):  # noqa: D401
        raise RuntimeError("T14_FAULT_INJECTED: expert_compute deliberately failed")


def main() -> int:
    # The worker instantiates PytorchCpuBackend directly (ff_worker.startup binds the symbol
    # via `from ff_backends import PytorchCpuBackend`), NOT via the BACKENDS dict — so we patch
    # the name the worker actually calls. Registry update kept too (belt-and-suspenders).
    ff_backends.BACKENDS["pytorch_cpu"] = _FaultOnComputeBackend
    import ff_worker.startup as startup
    startup.PytorchCpuBackend = _FaultOnComputeBackend
    from ff_worker.cli import main as worker_main
    return worker_main()


if __name__ == "__main__":
    raise SystemExit(main())
