"""todo-2-35 — `ff verify` = the seam-invisibility byte-exact oracle (ff == stock).

Unit tests over the D-014 (token-hash serialization) byte-compare service (no binary): exact-match pass,
one-token mismatch → first-divergence report, length mismatch, missing inputs → exit 3.
"""

from __future__ import annotations

import pytest
import yaml

from ff.verify import VerifyError, sha_ids, verify_oracle


def _swarm(tmp_path):
    from ff_fixtures.spec import default_specs
    from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict
    spec = default_specs()["toy_moe_pattern_b"]
    d = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/x/src.gguf",
                         head_path="/x/head.gguf_ff", shard_root="/x/shards")
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return str(p)


def _write_tokens(root, name, ids):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "tokens.txt").write_text("".join(f"{i}\n" for i in ids), encoding="ascii")


def test_d014_matches_compare_oracle_convention():
    # the ff.verify byte convention must equal the oracle harness's (compare_oracle.sha_ids).
    import importlib.util
    from pathlib import Path
    co_path = Path(__file__).resolve().parents[2] / "tests" / "integration" / "compare_oracle.py"
    spec = importlib.util.spec_from_file_location("compare_oracle", co_path)
    co = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(co)
    ids = [1, 22, 333, 4, 5]
    assert sha_ids(ids) == co.sha_ids(ids)


def test_exact_match_seam_invisible(tmp_path):
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    for name in ("p1", "p2"):
        _write_tokens(ref, name, [1, 2, 3, 4])
        _write_tokens(run, name, [1, 2, 3, 4])
    report = verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert report.ok
    assert all(p.match for p in report.prompts) and len(report.prompts) == 2


def test_one_token_mismatch_reports_first_divergence(tmp_path):
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3, 4])
    _write_tokens(run, "p1", [1, 2, 9, 4])   # diverges at position 2
    report = verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert not report.ok
    p = report.prompts[0]
    assert p.match is False and p.first_div == 2
    assert p.ref_tok == 3 and p.run_tok == 9


def test_length_mismatch_is_divergent(tmp_path):
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3, 4])
    _write_tokens(run, "p1", [1, 2, 3])
    report = verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert not report.ok
    assert report.prompts[0].first_div == 3   # shared-prefix length


def test_missing_run_tokens_exit_3(tmp_path):
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3])
    (run / "p1").mkdir(parents=True)          # dir exists, no tokens.txt
    with pytest.raises(VerifyError) as e:
        verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run), prompts=None)
    # no comparable prompts (intersection empty) -> exit 3
    assert e.value.exit_code == 3


def test_missing_reference_dir_exit_3(tmp_path):
    cfg = _swarm(tmp_path)
    run = tmp_path / "run"
    _write_tokens(run, "p1", [1])
    with pytest.raises(VerifyError) as e:
        verify_oracle(cfg, reference_dir=str(tmp_path / "nope"), run_dir=str(run))
    assert e.value.exit_code == 3


def test_b2_asymmetric_prompt_set_fails_not_false_green(tmp_path):
    # B2 (false-green oracle): the reference has p1+p2, the run has ONLY p1 (a worker crashed
    # mid-batch and p2's tokens never landed). The OLD intersection logic would compare just p1,
    # see it match, and report 100% PASS — silently dropping p2. The oracle must instead FAIL loud.
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3, 4])
    _write_tokens(ref, "p2", [5, 6, 7, 8])
    _write_tokens(run, "p1", [1, 2, 3, 4])   # p2 missing on the run side
    with pytest.raises(VerifyError) as e:
        verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert e.value.exit_code == 3
    assert "p2" in str(e.value) and "missing" in str(e.value).lower()


def test_b2_extra_run_prompt_also_fails(tmp_path):
    # The mirror case: the run has a prompt the reference doesn't — also asymmetric, also a fail
    # (never silently drop evidence in either direction).
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3, 4])
    _write_tokens(run, "p1", [1, 2, 3, 4])
    _write_tokens(run, "p2", [9, 9, 9])      # extra on the run side
    with pytest.raises(VerifyError) as e:
        verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert e.value.exit_code == 3


def test_m9_malformed_tokens_file_is_clean_verify_error(tmp_path):
    # M9: a malformed tokens.txt (non-integer content) surfaces as a clean VerifyError(exit 3),
    # never a raw ValueError traceback.
    cfg = _swarm(tmp_path)
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1, 2, 3])
    (run / "p1").mkdir(parents=True)
    (run / "p1" / "tokens.txt").write_text("1 2 not-an-int\n", encoding="utf-8")
    with pytest.raises(VerifyError) as e:
        verify_oracle(cfg, reference_dir=str(ref), run_dir=str(run))
    assert e.value.exit_code == 3
    assert "malformed token file" in str(e.value)


def test_broken_swarm_exit_3(tmp_path):
    ref, run = tmp_path / "ref", tmp_path / "run"
    _write_tokens(ref, "p1", [1]); _write_tokens(run, "p1", [1])
    bad = tmp_path / "bad.yaml"
    bad.write_text("swarm_version: 1\nschema_version: 99\n", encoding="utf-8")
    with pytest.raises(VerifyError) as e:
        verify_oracle(str(bad), reference_dir=str(ref), run_dir=str(run))
    assert e.value.exit_code == 3
