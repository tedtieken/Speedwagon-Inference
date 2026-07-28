"""Shared pytest fixtures for the toy-MoE GGUF generator (todo-4, hld §7).

Session-scoped: the full default set is generated ONCE into a session tmp dir and
shared across tests (regeneration is sub-second, but once is enough). Each fixture
returns a ``(path, spec)`` pair so tests read the GGUF header (primary source,
lesson-10) and compare against the same spec the swarm.yaml is rendered from.
"""

from __future__ import annotations

import os
import shutil

import pytest

import ff_fixtures
from ff_fixtures.spec import default_specs

# --- todo-2-43b: frozen release-collection boundary ------------------------------------
# The Speedwagon TUI (python/ff_tui/) is PARKED (human ruling: _sahltt/todos/todo-2-43/
# pre-notes.md; _sahltt/handoff.md "TUI is parked and nonblocking"). Its test module
# tests/test_tui.py imports ff_tui, which imports `rich`/`textual` — packages INTENTIONALLY
# absent from uv.lock (the parked TUI dependency debt is a separate release-wide item). So
# collecting test_tui.py requires ambient site-packages a genuinely clean `uv sync --frozen`
# env does NOT have: in a clean env it would ERROR collection, and in an ambient dev/.venv it
# creates an ambient-only FALSE GREEN. It is EXPLICITLY excluded from the default maintained
# collection here so the release surface is deterministic and lock-only (todo-2-43b). The TUI
# tests remain runnable on demand by naming the file directly (with the parked TUI extras
# installed). This exclusion is itself guarded by test_frozen_release_collection.py.
collect_ignore = ["test_tui.py"]


@pytest.fixture(scope="session")
def all_fixtures(tmp_path_factory):
    """Generate the full default set once; return {id: path}."""
    out = tmp_path_factory.mktemp("toyfx")
    return ff_fixtures.generate_all(out)


@pytest.fixture(scope="session")
def specs():
    return default_specs()


def _one(all_fixtures, specs, fid):
    return all_fixtures[fid], specs[fid]


@pytest.fixture(scope="session")
def pattern_b(all_fixtures, specs):
    return _one(all_fixtures, specs, "toy_moe_pattern_b")


@pytest.fixture(scope="session")
def pattern_a(all_fixtures, specs):
    return _one(all_fixtures, specs, "toy_moe_pattern_a")


@pytest.fixture(scope="session")
def shexp(all_fixtures, specs):
    return _one(all_fixtures, specs, "toy_moe_shexp")


@pytest.fixture(scope="session")
def fused(all_fixtures, specs):
    return _one(all_fixtures, specs, "toy_moe_fused")


def find_llama_cli():
    """Locate the stock (flag-off) llama-cli, or None if the fork isn't built.

    ci.sh stage 2 (build-off) precedes stage 6 (python), so in CI this is present
    and the smoke tests actually run; a bare dev checkout may lack it -> skip with a
    named reason (hld §9, lesson-7 spirit)."""
    env = os.environ.get("FF_LLAMA_CLI")
    if env and os.path.exists(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    cand = os.path.join(repo_root, "cpp", "ff_llama.cpp", "build-ff-off", "bin", "llama-cli")
    if os.path.exists(cand):
        return cand
    which = shutil.which("llama-cli")
    return which


@pytest.fixture(scope="session")
def split_pattern_b(pattern_b, tmp_path_factory):
    """One canonical head_ghost split of toy_moe_pattern_b (single-lane profile),
    shared by read-only ff-split tests. Tests that MUTATE artifacts must re-split
    into their own tmp dir instead (test-plan §"Existing patterns")."""
    from _split_helpers import do_split
    src, spec = pattern_b
    workdir = tmp_path_factory.mktemp("split_pb")
    res, sw, head, out = do_split(spec, src, workdir)
    return {"res": res, "swarm": sw, "head": head, "out": out, "source": src, "spec": spec}


@pytest.fixture(scope="session")
def llama_cli():
    path = find_llama_cli()
    if not path:
        pytest.skip("stock llama-cli not found (build-ff-off absent); ci.sh stage 2 "
                    "builds it before stage 6 so it runs in CI (hld §9)")
    return path
