"""Workspace skeleton: imports, CLI help/stubs, dependency metadata."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import pytest


def test_import_all_packages():
    import ff  # noqa: F401
    import ff_swarm  # noqa: F401
    import ff_worker  # noqa: F401
    import ff_backends  # noqa: F401
    import ff.builder  # noqa: F401
    import ff.control_plane  # noqa: F401
    import ff.split  # noqa: F401
    import ff_backends.pytorch_cpu  # noqa: F401


def _run(module, *args):
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        capture_output=True, text=True)


def test_ff_help_lists_subcommands():
    r = _run("ff.cli", "--help")
    assert r.returncode == 0
    out = r.stdout + r.stderr
    # todo-2-35 family tree: the stable families + representative commands, plus the WIP pointer.
    for name in ("ff run", "ff model split", "ff model inspect", "ff yaml", "ff worker",
                 "ff swarm discover", "ff swarm describe", "ff wip help"):
        assert name in out, f"`ff --help` omits {name!r}"


def test_ff_worker_help_exits_zero():
    r = _run("ff_worker.cli", "--help")
    assert r.returncode == 0


# todo-2-35 family tree: `ff run` is the launcher front door (--config OPTIONAL) — bare `ff run`
# enters the launcher placeholder and exits 0, never a stub. `ff wip compare-tokens` is the
# byte-exact comparator and requires its inputs (arg error exits 1). Neither is an exit-2 stub.
def test_run_is_launcher_not_stub():
    r = _run("ff.cli", "run")
    assert r.returncode == 0                      # enters the launcher (placeholder), not a stub
    assert "not implemented" not in (r.stdout + r.stderr)
    assert "ff run cli" in (r.stdout + r.stderr)  # placeholder points at the direct frontends


def test_compare_tokens_missing_args_exits_1():
    r = _run("ff.cli", "wip", "compare-tokens")
    assert r.returncode == 1                       # F6: argparse arg-error exits 1 (was 2)
    assert "not implemented" not in (r.stdout + r.stderr)
    assert "--reference-dir" in (r.stdout + r.stderr) or "--config" in (r.stdout + r.stderr)


def test_runtime_deps_present_in_metadata():
    """D-019 (runtime dependency promotion): pyzmq/torch/gguf/numpy are now
    runtime deps of the ff-worker stack (T7), joining pyyaml."""
    reqs = importlib.metadata.requires("frankenfence") or []
    joined = " ".join(reqs).lower()
    for dep in ("pyyaml", "pyzmq", "torch", "gguf", "numpy"):
        assert dep in joined, \
            f"{dep} must be a runtime dep of frankenfence — D-019 (runtime dependency promotion)"


def test_worker_backend_modules_import_without_socket():
    """test 67: new modules importable; ff_worker/ff_backends import cleanly
    WITHOUT a bound socket; runtime deps importable under --frozen."""
    import torch  # noqa: F401
    import zmq  # noqa: F401
    import gguf  # noqa: F401

    import ff_worker  # noqa: F401
    import ff_worker.wire  # noqa: F401
    import ff_worker.validation  # noqa: F401
    import ff_worker.receiver  # noqa: F401
    import ff_worker.lanes  # noqa: F401
    import ff_worker.describe  # noqa: F401
    import ff_worker.startup  # noqa: F401
    import ff_backends  # noqa: F401
    import ff_backends.base  # noqa: F401
    import ff_backends.shard_io  # noqa: F401
    import ff_backends.pytorch_cpu  # noqa: F401

    from ff_worker.wire import pack_header, unpack_header  # noqa: F401
    from ff_backends import PytorchCpuBackend  # noqa: F401
