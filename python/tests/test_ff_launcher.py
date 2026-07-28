"""todo-2-35 — `ff run` -> launcher boundary (`ff.launcher.launch`).

Directive 7 + Decision 8: `ff run` OPENS the existing TUI (`ff_tui`); it must NOT default to a
text placeholder. The direct-frontend pointer is a fallback reached ONLY when there is no
controlling TTY or `ff_tui` cannot be imported.
"""

from __future__ import annotations

import ff.launcher as launcher_mod
from ff.launcher import launch


def test_launch_opens_the_tui_when_interactive(monkeypatch):
    # With a TTY and ff_tui importable, the boundary OPENS the real TUI (ff_tui.app.main),
    # not a placeholder.
    import sys
    import types
    monkeypatch.setattr(launcher_mod, "_stdout_is_tty", lambda: True)
    seen = {}
    app_mod = types.ModuleType("ff_tui.app")
    def _main(argv):
        seen["opened"] = True
        return 0
    app_mod.main = _main
    pkg = types.ModuleType("ff_tui")
    monkeypatch.setitem(sys.modules, "ff_tui", pkg)
    monkeypatch.setitem(sys.modules, "ff_tui.app", app_mod)
    assert launch(config=None) == 0
    assert seen.get("opened") is True


def test_launch_falls_back_when_no_tty(monkeypatch, capsys):
    # No controlling TTY -> the boundary prints the direct-frontend pointer and exits 0 (never a
    # dead end, never a traceback). This is a fallback, not the default interactive path.
    monkeypatch.setattr(launcher_mod, "_stdout_is_tty", lambda: False)
    rc = launch(config=None)
    assert rc == 0
    err = capsys.readouterr().err
    assert "ff run cli" in err and "ff run chat" in err and "ff run serve" in err


def test_launch_falls_back_cleanly_when_tui_missing(monkeypatch, capsys):
    # TTY present but ff_tui not importable -> clean fallback, no traceback.
    import builtins
    monkeypatch.setattr(launcher_mod, "_stdout_is_tty", lambda: True)
    real_import = builtins.__import__
    def _no_ff_tui(name, *a, **k):
        if name.startswith("ff_tui"):
            raise ImportError("ff_tui not installed")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", _no_ff_tui)
    rc = launch(config="s.yaml")
    assert rc == 0
    err = capsys.readouterr().err
    assert "could not open the Speedwagon TUI" in err
    assert "ff run cli" in err
