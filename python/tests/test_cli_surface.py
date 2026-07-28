"""todo-2-35 — uniform-surface conformance matrix for the `ff` FAMILY command tree.

Declarative checks applied to every stable command: `--help` exits 0 with non-empty stdout;
usage names the full `ff <family> <cmd>` path; help carries no stub/STEP/todo jargon; a bad option
exits 1 with a prog-scoped prefix and no traceback; the `--config` requirement matches the matrix;
and no frontend command construction shells out to a bare `llama-cli`/`llama-server`.

The FINAL AUTHORITATIVE COMMAND TREE (2-35-call-sheet-notes.md) is the contract; `cli_help` is the
single source of truth for the stable/WIP inventory (checked by test_cli_help.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ff.cli as cli

# Every stable command as its argv path (worker is a REMAINDER forwarder handled in main()).
STABLE_COMMANDS = [
    ["run"],
    ["run", "cli"], ["run", "chat"], ["run", "serve"],
    ["model", "inspect"], ["model", "split"], ["model", "verify-split"],
    ["yaml"], ["yaml", "scaffold"], ["yaml", "validate"],
    ["swarm", "discover"], ["swarm", "describe"],
]

# WIP commands as argv paths.
WIP_COMMANDS = [
    ["wip", "run-oneshot"], ["wip", "doctor"], ["wip", "compare-tokens"],
    ["wip", "model", "create-meta-package"],
]

# --config rule keyed by argv-path tuple: required | optional | absent
CONFIG_RULE = {
    ("run",): "optional",
    ("run", "cli"): "required", ("run", "chat"): "required", ("run", "serve"): "required",
    ("model", "split"): "optional",   # --config OR nothing; not argparse-required (guarded in handler)
    ("model", "verify-split"): "absent", ("model", "inspect"): "absent",
    ("yaml",): "absent", ("yaml", "scaffold"): "required", ("yaml", "validate"): "required",
    ("swarm", "discover"): "absent", ("swarm", "describe"): "required",
    ("wip", "doctor"): "required", ("wip", "compare-tokens"): "required",
    ("wip", "run-oneshot"): "optional",
}


def _main(argv):
    try:
        return cli.main(argv)
    except SystemExit as e:
        return e.code if e.code is not None else 0


# ── --help: exit 0, non-empty, names the full path, no stub jargon ──────────────────────────
@pytest.mark.parametrize("path", STABLE_COMMANDS + WIP_COMMANDS,
                         ids=lambda p: " ".join(p))
def test_help_exit0_and_prog(path, capsys):
    with pytest.raises(SystemExit) as ei:
        cli.build_parser().parse_args(path + ["--help"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert out.strip(), f"{path} --help wrote nothing to stdout"
    assert f"ff {' '.join(path)}" in out, f"{path} usage should name `ff {' '.join(path)}`"
    low = out.lower()
    # `create-meta-package` legitimately advertises itself unimplemented; exempt that one.
    if path != ["wip", "model", "create-meta-package"]:
        for bad in ("not implemented", "stub", " step ", "todo"):
            assert bad not in low, f"{path} --help leaks {bad!r}"


def test_worker_help_exits_zero_and_names_worker(capsys):
    # `ff worker --help` short-circuits to ff-worker's help (exit 0); it is the compat entry point.
    assert _main(["worker", "--help"]) == 0
    out = capsys.readouterr().out
    assert "ff-worker" in out or "worker" in out


# ── a bad/unknown option exits 1 with a prog-scoped prefix, no traceback ────────────────────
@pytest.mark.parametrize("path", STABLE_COMMANDS + WIP_COMMANDS, ids=lambda p: " ".join(p))
def test_unknown_option_exits_1_with_prefix(path, capsys):
    code = _main(path + ["--definitely-not-a-flag"])
    assert code == 1, f"{path} bad-option should exit 1, got {code}"
    err = capsys.readouterr().err
    # A command WITH a required flag errors at its own subparser (`ff <path>: error:`); a command
    # with no required flag lets argparse bubble the unrecognized arg to a parent parser — both are
    # prog-prefixed, both exit 1, neither is a traceback.
    assert "error:" in err and err.startswith("usage") is False or "ff" in err
    assert "ff" in err and "error:" in err, f"{path} prefix wrong: {err!r}"
    assert "Traceback" not in err


# ── --config requirement matrix ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("path", [list(k) for k, r in CONFIG_RULE.items() if r == "required"],
                         ids=lambda p: " ".join(p))
def test_config_required(path, capsys):
    # missing --config -> argparse usage error, exit 1. Supply the OTHER required flags so the
    # error is specifically about --config.
    extra = {
        ("run", "cli"): [], ("run", "chat"): [], ("run", "serve"): [],
        ("yaml", "scaffold"): ["--source", "s.gguf", "--head-path", "h", "--shard-root", "r"],
        ("yaml", "validate"): [],
        ("swarm", "describe"): [],
        ("wip", "doctor"): [],
        ("wip", "compare-tokens"): ["--reference-dir", "r", "--run-dir", "u"],
    }[tuple(path)]
    assert _main(path + extra) == 1
    capsys.readouterr()


@pytest.mark.parametrize("path", [list(k) for k, r in CONFIG_RULE.items() if r == "optional"],
                         ids=lambda p: " ".join(p))
def test_config_optional(path):
    # parses without --config (no SystemExit at parse time)
    args = cli.build_parser().parse_args(path)
    assert getattr(args, "config", None) is None


# ── namespace hygiene: no bare llama-cli / llama-server in frontend construction ─────────────
def test_no_bare_llama_binaries_in_runner():
    src = (Path(__file__).resolve().parents[1] / "ff" / "runner.py").read_text()
    assert "_ff_llama-cli" in src and "_ff_llama-server" in src
    assert '"llama-cli"' not in src and '"llama-server"' not in src
    assert "bin/llama-cli" not in src and "bin/llama-server" not in src


# ── retired flat spellings are gone from the parser ─────────────────────────────────────────
@pytest.mark.parametrize("retired", ["split", "cli", "chat", "serve", "verify", "split-verify",
                                     "inspect", "discover", "describe", "doctor"])
def test_flat_spellings_are_not_top_level(retired, capsys):
    # the old flat verbs must NOT be accepted as top-level commands (they moved into families).
    code = _main([retired])
    err = capsys.readouterr().err
    assert code != 0, f"retired flat verb {retired!r} still runs at top level"
    assert "invalid choice" in err or "error" in err


# ── resolved default frontend ports (real product contract, relocated by todo-2-43j) ────────
# `ff run chat` defaults to :8985 and `ff run serve` to :8967. These defaults are a CLI-facing
# product contract; they were previously asserted only in the parked-TUI registry mirror
# (`ff_tui.commands.PORT_CHAT/PORT_API`, dropped with the TUI collection). This asserts them
# against the REAL `ff` argparse defaults instead. NOTE (todo-2-43j honesty): the parked test also
# asserted a third `PORT_MGMT == 8915`; that port has NO surface in the real `ff` product (grep of
# python/ff finds no 8915), so it is a TUI-registry-only fiction and is NOT relocated.
@pytest.mark.parametrize(("path", "expected_port"), [
    (["run", "chat"], 8985),
    (["run", "serve"], 8967),
])
def test_frontend_default_port_is_the_resolved_default(path, expected_port):
    args = cli.build_parser().parse_args(path + ["--config", "swarm.yaml"])
    assert args.port == expected_port, f"{' '.join(path)} default --port should be {expected_port}"
