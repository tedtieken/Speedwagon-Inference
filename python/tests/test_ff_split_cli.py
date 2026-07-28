"""Group I — CLI + overwrite/dry-run behavior. Exercises the ff.cli handlers
in-process (exit codes, flag conflicts) and the §10 overwrite policy (spec OQ3:
non-interactive, refuse with exit 6 + --force). run/verify stay stubs (arch §5).
"""

from __future__ import annotations

import pytest

import ff.cli as cli
from _split_helpers import render_swarm


def _args(spec, src, tmp_path, *, out=None, head=None):
    out = out or (tmp_path / "out")
    out.mkdir(exist_ok=True)
    head = head or (out / "head.gguf_ff")
    sw = render_swarm(spec, tmp_path, src, head, out)
    return sw, head, out


def test_ff_split_cli_end_to_end(pattern_b, tmp_path):
    src, spec = pattern_b
    sw, head, out = _args(spec, src, tmp_path)
    rc = cli.main(["model", "split", "--source", str(src), "--out", str(out)])
    assert rc == 0
    assert head.exists() and (out / "manifest.yaml").exists()
    shards = sorted(out.glob("*.gguf_ff"))
    assert len(shards) == spec.n_layers * spec.n_experts + 1  # complete bank + head
    assert not list(out.glob(".ff-split-staging.*"))             # no residue


def test_refuse_overwrite_without_force_exit_6_then_force(pattern_b, tmp_path):
    src, spec = pattern_b
    sw, head, out = _args(spec, src, tmp_path)
    base = ["model", "split", "--source", str(src), "--out", str(out)]
    assert cli.main(base) == 0
    assert cli.main(base) == 6                            # refuse to clobber
    assert cli.main(base + ["--force"]) == 0             # --force overwrites cleanly
    assert not list(out.glob(".ff-split-staging.*"))


def test_dry_run_writes_nothing(pattern_b, tmp_path):
    src, spec = pattern_b
    sw, head, out = _args(spec, src, tmp_path)
    sibling = out / "pre-existing.txt"
    sibling.write_text("keep")
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    rc = cli.main(["model", "split", "--source", str(src), "--out", str(out),
                   "--dry-run"])
    assert rc == 0
    assert not head.exists()
    after = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    assert after == before                                # nothing added/touched


def test_checksum_manifest_flag_emits_sidecar(pattern_b, tmp_path):
    import hashlib
    src, spec = pattern_b
    sw, head, out = _args(spec, src, tmp_path)
    rc = cli.main(["model", "split", "--source", str(src), "--out", str(out),
                   "--checksum-manifest"])
    assert rc == 0
    sidecar = out / "manifest.yaml.sha256"
    assert sidecar.exists()
    want = hashlib.sha256((out / "manifest.yaml").read_bytes()).hexdigest()
    assert sidecar.read_text().strip() == want


# -- F6 (gap-fix-1): the ff-split v0v9 exit-code map exactly ------------------


def test_f6_missing_required_args_exit_1(capsys):
    """F6(1): missing/invalid arguments -> exit 1 (v9), not argparse's default 2. `ff
    split` without --swarm is an argparse arg error, overridden to exit 1."""
    # todo-2-35: --config (canonical) / --swarm (deprecated alias) are both optional at the
    # parser level; the handler fails loud with exit 1 when neither is given.
    assert cli.main(["model", "split"]) == 1
    assert "--source and --out" in capsys.readouterr().err


def test_f6_output_write_failure_exit_5(pattern_b, tmp_path):
    """F6(5): an output-write failure — here the output-dir creation hitting a FILE where
    the dir should be — maps to exit 5, not an uncaught traceback (rc 1)."""
    src, spec = pattern_b
    head = tmp_path / "head.gguf_ff"
    blocked = tmp_path / "blocked"          # a FILE where the shard-out DIR should be
    blocked.write_text("x")
    sw = render_swarm(spec, tmp_path, src, head, blocked)   # shard_root = the file
    rc = cli.main(["model", "split", "--source", str(src), "--out", str(blocked)])
    assert rc == 5


def test_run_and_verify_are_implemented_not_stubs(capsys):
    # Superseded (todo-11): run/verify are no longer exit-2 "not implemented" stubs. Without
    # --config they are an argparse usage error (2) naming the missing flag. The real
    # handlers are covered by test_ff47_cli.py; the live path by the ff-4.7-e2e ctest.
    # todo-2-35 family tree: `ff run` is the launcher front door (bare run enters the launcher,
    # exit 0, not a stub); the byte-exact comparator is `ff wip compare-tokens` and argparse-errors
    # (exit 1) without its inputs.
    assert cli.main(["run"]) == 0
    assert "ff run cli" in capsys.readouterr().err       # launcher placeholder pointer
    with pytest.raises(SystemExit):
        cli.main(["wip", "compare-tokens"])
    err = capsys.readouterr().err
    assert "reference-dir" in err or "config" in err
