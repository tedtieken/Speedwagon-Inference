"""todo-2-43b — frozen release-collection dependency-honesty guard.

The defect class: an ambient-dev package importable from the working ``.venv`` but ABSENT
from ``uv.lock`` lets ``uv run --frozen`` pass tests a genuinely clean ``uv sync --frozen``
environment could not even collect — a false green. The smoking gun was ``rich`` (pulled in
by the PARKED ``ff_tui``, imported at module scope by ``tests/test_tui.py``): importable
ambiently, not in ``uv.lock``.

These guards are STATIC (source + lockfile scans, using ``sys.stdlib_module_names``), so they
are deterministic in ANY environment — they hold whether or not ``rich`` happens to be
ambiently importable:

  1. the parked-TUI test module is EXPLICITLY excluded from the default collection
     (collection config in conftest.py, not accident);
  2. no maintained (non-ignored) ``tests/*.py`` module imports the parked/undeclared TUI stack
     (``rich``/``textual``/``ff_tui``);
  3. every third-party top-level import used by the maintained collection is backed by a
     distribution present in ``uv.lock``; an unrecognised third-party import fails loudly; and
     ``rich``/``textual`` are confirmed ABSENT from the lock (the parked TUI dependency debt is
     intentionally not declared here — _sahltt/handoff.md "TUI is parked and nonblocking").

The audit function is exercised NEGATIVELY (a synthetic ``import rich`` is flagged) so the
guard is proven load-bearing, not decorative (PN-6 / lesson-57).
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
PY_DIR = TESTS_DIR.parent
LOCKFILE = PY_DIR / "uv.lock"
CONFTEST = TESTS_DIR / "conftest.py"

# The parked/undeclared TUI stack that must never leak into the maintained collection.
PARKED_TUI_IMPORTS = frozenset({"rich", "textual", "ff_tui"})

# First-party import roots (this distribution's flat packages + local test helper modules on
# the tests/ path). These are not third-party and are never expected in uv.lock.
FIRST_PARTY = frozenset({
    "ff", "ff_swarm", "ff_worker", "ff_backends", "ff_fixtures", "ff_tui",
})

# Known third-party test imports -> the uv.lock distribution that provides them (import name
# != distribution name for some). Any third-party import NOT in this map fails the audit,
# forcing the map (and the lock) to be kept honest as new deps appear.
IMPORT_TO_DIST = {
    "yaml": "pyyaml",
    "zmq": "pyzmq",
    "gguf": "gguf",
    "numpy": "numpy",
    "torch": "torch",
    "pytest": "pytest",
}


def _collect_ignore() -> list[str]:
    """The literal ``collect_ignore`` list from conftest.py (parsed statically, no import)."""
    tree = ast.parse(CONFTEST.read_text(), filename=str(CONFTEST))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "collect_ignore":
                    return [ast.literal_eval(el) for el in node.value.elts]
    raise AssertionError("conftest.py defines no `collect_ignore` list")


def _top_level_imports(source: str) -> set[str]:
    """The set of top-level module names imported by a Python source string."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            # ignore relative imports (node.level > 0 -> local package, not third-party)
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def _maintained_test_files() -> list[Path]:
    """Every ``tests/*.py`` that is part of the default maintained collection (i.e. NOT named
    in conftest's ``collect_ignore``)."""
    ignored = set(_collect_ignore())
    return sorted(p for p in TESTS_DIR.glob("*.py") if p.name not in ignored)


def _lock_distributions() -> set[str]:
    data = tomllib.loads(LOCKFILE.read_text())
    return {pkg["name"] for pkg in data.get("package", [])}


def _local_test_modules() -> set[str]:
    """Sibling modules on the tests/ path (helper .py files and subpackages), imported by bare
    name because pytest puts tests/ on sys.path. These are first-party, never third-party."""
    local = {p.stem for p in TESTS_DIR.glob("*.py")}
    local |= {p.name for p in TESTS_DIR.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    return local


def _audit_module(name: str, imports: set[str]) -> list[str]:
    """Return a list of honesty violations for one module's import set (empty == clean)."""
    lock = _lock_distributions()
    local = _local_test_modules()
    problems: list[str] = []
    for imp in sorted(imports):
        if imp in PARKED_TUI_IMPORTS:
            problems.append(f"{name}: imports parked/undeclared TUI stack '{imp}'")
            continue
        if imp in sys.stdlib_module_names or imp in FIRST_PARTY or imp in local:
            continue
        dist = IMPORT_TO_DIST.get(imp)
        if dist is None:
            problems.append(
                f"{name}: unrecognised third-party import '{imp}' — add it to IMPORT_TO_DIST "
                f"AND to uv.lock, or it is an ambient-only dependency (false-green risk)")
        elif dist not in lock:
            problems.append(
                f"{name}: import '{imp}' maps to distribution '{dist}' which is ABSENT from "
                f"uv.lock — a clean `uv sync --frozen` env could not provide it")
    return problems


# --------------------------------------------------------------------------- guards

def test_parked_tui_test_module_is_explicitly_excluded():
    """(1) The exclusion is CONFIG, not accident: conftest.py's collect_ignore names the parked
    TUI test module, and it is genuinely absent from the tests/ working tree's maintained set."""
    ignore = _collect_ignore()
    assert "test_tui.py" in ignore, ("conftest.py must collect_ignore the parked TUI test "
                                     f"module; collect_ignore={ignore}")
    assert (TESTS_DIR / "test_tui.py").exists(), "guard is vacuous if the file is gone"
    assert TESTS_DIR / "test_tui.py" not in _maintained_test_files()


def test_no_maintained_test_imports_the_parked_tui_stack():
    """(2) No maintained test module imports rich/textual/ff_tui — the undeclared TUI deps can
    never break (or silently pass into) the maintained release collection."""
    offenders: list[str] = []
    for path in _maintained_test_files():
        imports = _top_level_imports(path.read_text())
        for tui in sorted(imports & PARKED_TUI_IMPORTS):
            offenders.append(f"{path.name} imports '{tui}'")
    assert not offenders, ("maintained tests must not import the parked TUI stack: "
                          + "; ".join(offenders))


def test_every_maintained_third_party_import_is_locked():
    """(3) Every third-party import in the maintained collection is backed by a uv.lock
    distribution (and unrecognised third-party imports fail loudly) — so `uv run --frozen`
    green is reproducible from a clean `uv sync --frozen`, not from ambient site-packages."""
    problems: list[str] = []
    for path in _maintained_test_files():
        problems += _audit_module(path.name, _top_level_imports(path.read_text()))
    assert not problems, "frozen-collection dependency violations:\n  " + "\n  ".join(problems)


def test_parked_tui_deps_are_absent_from_lock():
    """The parked TUI dependency debt is intentionally NOT declared here: rich/textual must stay
    out of uv.lock, so a clean frozen env genuinely cannot `import rich` (the invariant the
    clean-env transcript demonstrates), and the exclusion above is load-bearing, not cosmetic."""
    lock = _lock_distributions()
    for dist in ("rich", "textual"):
        assert dist not in lock, (
            f"'{dist}' is in uv.lock — the parked TUI dependency debt must remain undeclared "
            f"(todo-2-43b); declaring it would silently re-admit the parked TUI surface")


def test_audit_is_load_bearing_negative():
    """PN-6 / lesson-57 can-fail: the audit MUST flag a module that imports the parked stack or
    an unrecognised/unlocked third-party package — proving the positive guards above are not
    vacuous. (This is the static equivalent of the requested mutation: a maintained test that
    reached for `import rich` — or any ambient-only package — reds the guard.)"""
    assert _audit_module("synthetic", {"rich"}), "audit failed to flag an `import rich`"
    assert _audit_module("synthetic", {"os", "sys", "torch"}) == [], \
        "audit wrongly flagged a clean stdlib+locked import set"
    assert _audit_module("synthetic", {"some_undeclared_pkg"}), \
        "audit failed to flag an unrecognised third-party import"
    # and the extractor actually sees the offending import in real source
    src = "import os\nimport rich\nfrom textual.app import App\n"
    assert _top_level_imports(src) & PARKED_TUI_IMPORTS == {"rich", "textual"}
