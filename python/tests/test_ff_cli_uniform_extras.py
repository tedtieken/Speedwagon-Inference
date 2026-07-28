"""todo-2-35 — split `--config` alias + split-verify malformed-manifest hardening + prefixes."""

from __future__ import annotations

import pytest
import yaml

import ff.cli as cli
from ff.split import FFSplitError, verify_manifest


# ── split: source/out are canonical; topology flags are rejected ───────────────
def test_split_source_out_are_canonical(monkeypatch, capsys):
    captured = {}
    monkeypatch.setattr("ff.split.split",
                        lambda **kw: captured.update(kw) or _FakeSplitResult())
    parser = cli.build_parser()
    args = parser.parse_args(["model", "split", "--source", "m.gguf", "--out", "artifacts", "--dry-run"])
    assert cli._handle_split(args) == 0
    assert captured["source"] == "m.gguf" and captured["out_dir"] == "artifacts"
    assert "swarm" not in capsys.readouterr().err


def test_split_swarm_flag_is_rejected_loud(monkeypatch, capsys):
    # CS-4/Decision 5: `--swarm` (placement-driven split) is retired. It must fail loud with the
    # ruled guidance, never silently split. The deep hash-invariance rework is todo-2-41.
    called = {"n": 0}
    monkeypatch.setattr("ff.split.split", lambda **kw: called.update(n=called["n"] + 1))
    parser = cli.build_parser()
    args = parser.parse_args(["model", "split", "--swarm", "s.yaml", "--dry-run"])
    assert cli._handle_split(args) == 1
    err = capsys.readouterr().err
    assert "rejects topology/full-head options" in err
    assert called["n"] == 0  # the split never ran


def test_split_missing_config_errors(capsys):
    parser = cli.build_parser()
    args = parser.parse_args(["model", "split", "--dry-run"])
    assert cli._handle_split(args) == 1
    assert "ff model split:" in capsys.readouterr().err


class _FakeSplitResult:
    dry_run = True
    head_path = "/x/head"
    shard_paths = []
    manifest_path = "/x/m.yaml"


# ── split-verify: malformed manifest is a named FFSplitError, never a traceback ──────────────
def test_verify_manifest_non_mapping_root(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text("- a\n- b\n", encoding="utf-8")   # list root
    with pytest.raises(FFSplitError) as e:
        verify_manifest(str(m))
    assert e.value.exit_code == 1


def test_verify_manifest_missing_head_file(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text("shards: []\n", encoding="utf-8")   # no head_file
    with pytest.raises(FFSplitError):
        verify_manifest(str(m))


def test_verify_manifest_bad_shard_entry(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text(yaml.safe_dump({
        "head_file": {"path": str(tmp_path / "h"), "sha256": "0" * 64},
        "shards": ["not-a-mapping"],
    }), encoding="utf-8")
    with pytest.raises(FFSplitError):
        verify_manifest(str(m))


def test_split_verify_handler_prefixes_lines(tmp_path, capsys):
    # a manifest whose head file is missing -> MISSING line, prefixed `ff split-verify:`, exit 1
    m = tmp_path / "m.yaml"
    m.write_text(yaml.safe_dump({
        "head_file": {"path": str(tmp_path / "nope-head"), "sha256": "0" * 64},
        "shards": [],
    }), encoding="utf-8")
    parser = cli.build_parser()
    args = parser.parse_args(["model", "verify-split", "--manifest", str(m)])
    rc = cli._handle_verify_split(args)
    assert rc == 1
    assert "ff model verify-split: MISSING" in capsys.readouterr().err
