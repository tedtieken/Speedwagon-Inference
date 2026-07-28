"""`ff run` → interactive launcher boundary (todo-2-35; action-wiring completed by todo-2-37).

This module is the STABLE boundary between `ff.cli` and the interactive launcher/TUI. The
CLI layer (`ff.cli._handle_run`) calls `launch(config=...)` and knows NOTHING about Textual
widgets, animations, menus, or wizard state — those all live behind this signature. The
contract is:

    launch(*, config: str | None = None) -> int

    * `ff run`                       -> launch(config=None)
    * `ff run --config swarm.yaml`   -> launch(config="swarm.yaml")  (launcher preselect)

Per the FINAL AUTHORITATIVE COMMAND TREE Directive 7 + Decision 8, `ff run` OPENS THE EXISTING
TUI (`ff_tui`, shipped in todo-2-26) — it must NOT show a text-only placeholder that merely
points at other commands. 2-35's obligation is satisfied by opening the real TUI; todo-2-37
owns wiring the TUI's menu ACTIONS to the finished `ff` CLI commands (adr-012: the TUI is a
one-way consumer of the CLI). The text fallback below fires ONLY when the TUI genuinely cannot
run — no controlling TTY, or `ff_tui` not importable — so `ff run` is never a dead end.
"""

from __future__ import annotations

import sys


class LauncherError(Exception):
    """A fatal launcher-boundary failure; ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        self.exit_code = exit_code
        super().__init__(message)


def _stdout_is_tty() -> bool:
    try:
        return sys.stdout.isatty() and sys.stdin.isatty()
    except Exception:  # noqa: BLE001 — a detached/odd stream is treated as non-interactive
        return False


def _print_non_interactive_fallback(config: str | None) -> int:
    # Only reached when the real TUI cannot open (no TTY, or ff_tui missing). NOT a placeholder
    # for the default interactive path — Directive 7 forbids that.
    print(
        "ff run: no interactive terminal available to open the Speedwagon launcher. "
        "Use a direct frontend instead:\n"
        "  ff run cli   --config <swarm.yaml>   (interactive terminal REPL)\n"
        "  ff run chat  --config <swarm.yaml>   (branded browser chat on :8985)\n"
        "  ff run serve --config <swarm.yaml>   (headless OpenAI /v1 API on :8967)"
        + (f"\n(you passed --config {config!r})" if config else ""),
        file=sys.stderr,
    )
    return 0


def launch(*, config: str | None = None) -> int:
    """Open the Speedwagon interactive launcher/TUI (animation → menu).

    Opens the existing `ff_tui` TUI (todo-2-26). The menu's command actions are wired to the
    finished `ff` CLI by todo-2-37; this boundary's job is to OPEN the TUI. Falls back to a
    direct-frontend pointer only when there is no controlling TTY or `ff_tui` is not importable,
    so `ff run` never dead-ends or dumps a traceback. `config` is accepted for launcher preselect
    (todo-2-37 consumes it; opening the TUI does not require it).
    """
    if not _stdout_is_tty():
        return _print_non_interactive_fallback(config)

    try:
        from ff_tui.app import main as _tui_main
    except Exception as exc:  # noqa: BLE001 — ff_tui not importable -> honest fallback, no traceback
        print(f"ff run: could not open the Speedwagon TUI ({exc}).", file=sys.stderr)
        return _print_non_interactive_fallback(config)

    try:
        return _tui_main([])
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001 — a TUI runtime failure becomes a clean LauncherError
        raise LauncherError(f"the Speedwagon TUI exited abnormally: {exc}") from exc
