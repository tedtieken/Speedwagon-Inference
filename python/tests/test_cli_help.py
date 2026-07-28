"""todo-2-35 Directive 13 — help-surface snapshot tests.

These FAIL on: a stable command registered in the parser but missing from `ff help`; a WIP command
leaked into the stable peer list; a stale/deprecated name in stable help; or a missing WIP-discovery
pointer. `ff help`, `ff --help`, and bare `ff` must agree.
"""

from __future__ import annotations

import pytest

import ff.cli as cli
from ff import cli_help


def _run(argv):
    try:
        return cli.main(argv)
    except SystemExit as e:
        return e.code if e.code is not None else 0


def test_ff_help_introduces_speedwagon_and_pointer(capsys):
    assert _run(["help"]) == 0
    out = capsys.readouterr().out
    assert "Speedwagon" in out
    # WIP-discovery pointer is mandatory and points at both spellings.
    assert "ff wip help" in out and "ff help --include-wip" in out


def test_ff_help_lists_every_stable_command(capsys):
    assert _run(["help"]) == 0
    out = capsys.readouterr().out
    for inv, _ in [c for _, cmds in cli_help.STABLE_GROUPS for c in cmds]:
        assert inv in out, f"`ff help` omits stable command {inv!r}"


def test_ff_help_does_not_list_wip_as_peer(capsys):
    assert _run(["help"]) == 0
    out = capsys.readouterr().out
    # WIP command invocations must not appear as stable peers in the default help.
    for inv, _ in cli_help.WIP_COMMANDS:
        assert inv not in out, f"`ff help` leaks WIP command {inv!r} as a stable peer"


def test_ff_help_has_no_stale_flat_spellings(capsys):
    assert _run(["help"]) == 0
    out = capsys.readouterr().out
    # No deprecated/flat spellings or bare upstream binary names in stable help prose.
    for stale in ("ff split ", "ff cli ", "ff chat ", "ff serve ", "ff verify ",
                  "ff describe ", "ff doctor ", "ff discover ", "llama-cli", "llama-server"):
        assert stale not in out, f"`ff help` shows stale/bare spelling {stale!r}"


def test_dash_dash_help_matches_ff_help(capsys):
    assert _run(["--help"]) == 0
    a = capsys.readouterr().out
    assert _run(["help"]) == 0
    b = capsys.readouterr().out
    assert a == b, "`ff --help` and `ff help` must present the same surface"


def test_bare_ff_shows_surface_and_exit2(capsys):
    code = _run([])
    err = capsys.readouterr().err
    assert code == 2
    assert "Speedwagon" in err and "ff wip help" in err


def test_wip_help_lists_every_wip_command(capsys):
    assert _run(["wip", "help"]) == 0
    out = capsys.readouterr().out
    for inv, _ in cli_help.WIP_COMMANDS:
        assert inv in out, f"`ff wip help` omits {inv!r}"
    assert "unstable" in out.lower() or "internal" in out.lower()


def test_include_wip_has_both_sections(capsys):
    assert _run(["help", "--include-wip"]) == 0
    out = capsys.readouterr().out
    # stable command present AND a WIP command present, in visibly separate sections.
    assert "ff model split" in out
    assert "ff wip run-oneshot" in out


def test_help_topic_drills_in(capsys):
    assert _run(["help", "model"]) == 0
    out = capsys.readouterr().out
    assert "ff model split" in out


def test_stable_parser_commands_are_all_in_help():
    # every top-level stable family the parser registers (except worker, help, wip) must be
    # documented in cli_help — a family added to the parser but not to help fails here.
    help_families = {inv.split()[1] for inv, _ in
                     [c for _, cmds in cli_help.STABLE_GROUPS for c in cmds]
                     if len(inv.split()) > 1}
    help_families.add("run")  # bare `ff run`
    documented = help_families | {"worker", "help", "wip"}
    parser = cli.build_parser()
    registered = set()
    for action in parser._subparsers._group_actions:  # the top-level subparsers action
        registered |= set(action.choices.keys())
    undocumented = registered - documented
    assert not undocumented, f"parser commands not in `ff help`: {undocumented}"
