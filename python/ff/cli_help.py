"""Deliberate, task-oriented public help for the `ff` surface (todo-2-35, Directive 13/14).

This is NOT a raw argparse dump: `ff help` / `ff --help` introduce Speedwagon, show the shortest
real workflow, group the stable commands by user task, and disclose the WIP namespace without
listing WIP commands as peers. `ff help <family-or-command>` drills in; `ff wip help` and
`ff help --include-wip` expose the unstable surface.

The command inventory here is the single source of truth for the help-surface snapshot tests
(`test_cli_help.py`) — a stable command added to the parser but missing here (or a WIP command
leaked into the stable list) fails those tests.
"""

from __future__ import annotations

import sys

# --- the resolved contract (FINAL AUTHORITATIVE COMMAND TREE, 2-35-call-sheet-notes.md) --------

# Stable public surface, grouped by user task. Each entry: (invocation, one-line purpose).
STABLE_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Run inference", [
        ("ff", "open the interactive launcher (same as `ff run`)"),
        ("ff run", "the interactive front door: animation, then a menu over these commands"),
        ("ff run cli", "chat in your terminal against the distributed model (REPL frontend)"),
        ("ff run chat", "chat in your browser — branded Speedwagon UI on :8985"),
        ("ff run serve", "expose an OpenAI-compatible /v1 API on :8967 (headless)"),
    ]),
    ("Prepare model artifacts", [
        ("ff model inspect", "read a source GGUF and print its model facts"),
        ("ff model split", "cut a source MoE GGUF into a canonical head + expert shards + manifest"),
        ("ff model verify-split", "verify canonical integrity; add --source for source completeness"),
    ]),
    ("Describe the swarm you intend", [
        ("ff yaml", "print the instructions to give your AI agent to author a swarm.yaml"),
        ("ff yaml scaffold", "mechanically emit a schema-valid starting swarm.yaml from explicit facts"),
        ("ff yaml validate", "validate an authored swarm.yaml without splitting or contacting workers"),
    ]),
    ("Offer a box's capacity", [
        ("ff worker", "start/diagnose/advertise this machine as an Expert Box, then wait for assignment"),
    ]),
    ("Observe the live swarm", [
        ("ff swarm discover", "list workers advertising on the LAN (INSECURE; discovery is not admission)"),
        ("ff swarm describe", "describe validated configured/live topology + worker capabilities "
                              "(--box / --node)"),
    ]),
]

# WIP surface: experimental / unstable / internal. Never listed as stable peers.
WIP_COMMANDS: list[tuple[str, str]] = [
    ("ff wip run-oneshot", "laboratory/evidence one-shot ff-head harness (drives the oracle/gate pipeline)"),
    ("ff wip doctor", "internal 'why won't this run' diagnostics; fast by default, --deep for integrity"),
    ("ff wip compare-tokens", "byte-compare two operator-supplied recorded token directories"),
    ("ff wip model create-meta-package", "bind verified canonical objects to one deployment without "
                                         "rewriting canonical bytes"),
]

_WIP_POINTER = (
    "Work in Progress commands: experimental, unstable, or only useful for internal development. "
    "Get documentation on these commands by running `ff wip help` or `ff help --include-wip`.")

_TAGLINE = ("Speedwagon runs one large MoE model transparently across a cluster of machines — the "
            "head box does attention/routing, expert FFNs are dispatched to worker boxes over the "
            "REOP wire, and the result is byte-identical to running it all in one place.")

_SHORTEST_WORKFLOW = """\
Shortest real workflow:
  1. ff model split   --source model.gguf --out ./artifacts   # canonical head + complete bank
  2. ff yaml scaffold --source model.gguf --worker HOST:PORT ...# describe your boxes
  3. create the deployment meta-package (`ff wip help` documents this unstable step)
  4. ff worker        --from-swarm swarm.yaml --as NODE         # on each expert box
  5. ff run           --config swarm.yaml                       # on the head box"""


def _all_stable_invocations() -> list[str]:
    return [inv for _, cmds in STABLE_GROUPS for inv, _ in cmds]


def _print_stable(out) -> None:
    print("Speedwagon — distributed MoE inference (the `ff` control CLI)\n", file=out)
    print(_TAGLINE, file=out)
    print("", file=out)
    print(_SHORTEST_WORKFLOW, file=out)
    print("", file=out)
    print("`ff run` is the interactive front door; `ff run cli` / `chat` / `serve` are the direct "
          "frontend modes.", file=out)
    print("`ff yaml` prints instructions for an AI agent to author your swarm.yaml; `ff yaml "
          "scaffold` is the mechanical helper.", file=out)
    print("", file=out)
    for title, cmds in STABLE_GROUPS:
        print(f"{title}:", file=out)
        width = max(len(inv) for inv, _ in cmds)
        for inv, purpose in cmds:
            print(f"  {inv:<{width}}  {purpose}", file=out)
        print("", file=out)
    print("Help:", file=out)
    print("  ff help                 this overview", file=out)
    print("  ff help <command>       details for one command or family", file=out)
    print("  ff <command> --help     the same per-command help", file=out)
    print("", file=out)
    print(_WIP_POINTER, file=out)


def _print_wip(out) -> None:
    print("Speedwagon — Work In Progress (`ff wip`) commands\n", file=out)
    print("These are experimental, unstable, or internal-development only. They are NOT part of the "
          "v0.1 stable compatibility promise and may change or disappear without a deprecation "
          "window.\n", file=out)
    width = max(len(inv) for inv, _ in WIP_COMMANDS)
    for inv, purpose in WIP_COMMANDS:
        print(f"  {inv:<{width}}  {purpose}", file=out)
    print("", file=out)
    print("Run `ff help` for the stable command surface.", file=out)


def print_help(*, include_wip: bool = False, out=None) -> int:
    """`ff help` / `ff --help` (stable) and `ff help --include-wip` (stable + WIP sections)."""
    out = out or sys.stdout
    _print_stable(out)
    if include_wip:
        print("\n" + ("-" * 70) + "\n", file=out)
        _print_wip(out)
    return 0


def print_wip_help(out=None) -> int:
    """`ff wip help` — list every WIP command, labelled unstable."""
    out = out or sys.stdout
    _print_wip(out)
    return 0


def print_topic(topic: str, out=None) -> int:
    """`ff help <family-or-command>` — point the user at the concrete per-command `--help`.

    The authoritative per-command flag detail lives in argparse (`ff <command> --help`); this
    keeps a single source for flags while giving `ff help <topic>` a useful, non-empty answer.
    """
    out = out or sys.stdout
    topic = topic.strip()
    matches = [(inv, purpose) for _, cmds in STABLE_GROUPS for inv, purpose in cmds
               if inv == f"ff {topic}" or inv.startswith(f"ff {topic} ") or inv == topic]
    if not matches:
        # family prefix? (e.g. "model", "yaml", "swarm", "run")
        fam = [(inv, purpose) for _, cmds in STABLE_GROUPS for inv, purpose in cmds
               if inv.startswith(f"ff {topic.split()[0]} ")] if topic else []
        if fam:
            matches = fam
    if not matches:
        print(f"ff help: no such command or family: {topic!r}. Run `ff help` for the surface.",
              file=sys.stderr)
        return 1
    for inv, purpose in matches:
        print(f"{inv}\n    {purpose}\n    (flags: `{inv} --help`)", file=out)
    return 0
