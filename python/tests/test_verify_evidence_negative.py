"""verifier-negative tests — verify_t223_evidence.py must FAIL on each corruption of the the-reference-workstation
correctness evidence (a green gate must verify what it claims, PN-8). Origin: gap-fix-3 item 1
(the raw/derived correctness checks) + issue-10 B1/B2 (unsuccessful-transcript + non-finite).

Count (issue-10 B3, honest; gap-fix-1, D-192 (narrow the B1 abort marker)): ELEVEN corruption cases —
each forces the verifier to a NONZERO exit — plus TWO positive cases (`test_positive_passes`, `test_benign_abort_mention_passes`)
that must exit 0. The corruption cases are:
  raw min_cos < floor, raw max_abs > ceiling, missing regime, empty transcript, missing transcript,
  duplicate VERIFY record, raw-vs-derived disagreement, failure-marker-after-VERIFY (B1),
  a real `Aborted` line after VERIFY (F1 — isolates the narrowed `^Aborted` marker),
  bare-NaN derived literal (B2), and a stringy-"NaN" derived value (B2).

Each case copies the committed evidence tree, applies ONE corruption, runs the verifier as a
subprocess, and asserts a nonzero exit (a validation failure). If the the-reference-workstation evidence isn't present
(clean checkout without the measured tier), the whole set SKIPs — never a silent pass.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_VERIFIER = _REPO / "tests" / "integration" / "verify_t223_evidence.py"
_EVIDENCE = _REPO / "tests" / "evidence" / "todo-2-23"
_STRIX = _EVIDENCE / "the-reference-workstation"

pytestmark = pytest.mark.skipif(
    not (_STRIX / "derived" / "baselines.json").is_file()
    or not (_STRIX / "verify-bs1.txt").is_file(),
    reason="the-reference-workstation measured evidence not present (clean checkout without the hardware tier)",
)


def _run(root):
    r = subprocess.run([sys.executable, str(_VERIFIER), str(root)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def _copy(tmp_path):
    dst = tmp_path / "todo-2-23"
    shutil.copytree(_EVIDENCE, dst)
    return dst


def test_positive_passes(tmp_path):
    ev = _copy(tmp_path)
    rc, out = _run(ev)
    assert rc == 0, f"uncorrupted evidence should PASS, got rc={rc}\n{out}"


def _bl(ev):
    return ev / "the-reference-workstation" / "derived" / "baselines.json"


def test_bad_cosine_in_raw_fails(tmp_path):
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs1.txt"
    txt = raw.read_text()
    # drop min_cos below the bs1 floor (0.999) in the RAW transcript
    txt2 = re.sub(r"min_cos=[\d.eE+-]+", "min_cos=0.900000", txt, count=1)
    raw.write_text(txt2)
    # also update baselines so the failure is the ENVELOPE (not the cross-check)
    b = json.loads(_bl(ev).read_text()); b["correctness"]["bs1"]["min_cos"] = 0.9
    _bl(ev).write_text(json.dumps(b))
    rc, out = _run(ev)
    assert rc != 0 and "min_cos" in out, out


def test_bad_max_abs_in_raw_fails(tmp_path):
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs12.txt"
    txt = re.sub(r"max_abs=[\d.eE+-]+", "max_abs=9.9e-01", raw.read_text(), count=1)
    raw.write_text(txt)
    b = json.loads(_bl(ev).read_text()); b["correctness"]["bs12"]["max_abs"] = 0.99
    _bl(ev).write_text(json.dumps(b))
    rc, out = _run(ev)
    assert rc != 0 and "max_abs" in out, out


def test_missing_regime_fails(tmp_path):
    ev = _copy(tmp_path)
    b = json.loads(_bl(ev).read_text()); b["correctness"].pop("bs12")
    _bl(ev).write_text(json.dumps(b))
    rc, out = _run(ev)
    assert rc != 0 and "bs12" in out, out


def test_empty_raw_fails(tmp_path):
    ev = _copy(tmp_path)
    (ev / "the-reference-workstation" / "verify-bs1.txt").write_text("")   # no VERIFY record
    rc, out = _run(ev)
    assert rc != 0 and "VERIFY" in out, out


def test_missing_raw_file_fails(tmp_path):
    ev = _copy(tmp_path)
    (ev / "the-reference-workstation" / "verify-bs12.txt").unlink()
    rc, out = _run(ev)
    assert rc != 0 and "verify-bs12.txt" in out, out


def test_duplicate_verify_record_fails(tmp_path):
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs1.txt"
    raw.write_text(raw.read_text() + "\nVERIFY n=224 max_abs=6.635e-04 min_cos=0.999701 argmax_mismatch=6/224\n")
    rc, out = _run(ev)
    assert rc != 0 and ("VERIFY records" in out or "ambiguous" in out), out


def test_raw_disagrees_with_derived_fails(tmp_path):
    ev = _copy(tmp_path)
    # keep the RAW inside the envelope but make baselines.json disagree with it
    b = json.loads(_bl(ev).read_text()); b["correctness"]["bs1"]["max_abs"] = 1.0e-4
    _bl(ev).write_text(json.dumps(b))
    rc, out = _run(ev)
    assert rc != 0 and "disagree" in out, out


def test_failure_marker_after_verify_fails(tmp_path):
    # B1 (issue-10): a VALID VERIFY record FOLLOWED by a later failure must NOT pass. Append a
    # CUDA-error/abort line after the (still-valid, in-envelope) VERIFY record — the marker scan
    # must reject it. The whole point: a real partial-failure run cannot slip through silent-green.
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs1.txt"
    raw.write_text(raw.read_text()
                   + "\nCUDA error: an illegal memory access was encountered\n"
                     "GGML_ASSERT(...) failed\nAborted (core dumped)\n")
    rc, out = _run(ev)
    assert rc != 0 and "failure marker" in out, out


def test_benign_abort_mention_passes(tmp_path):
    # F1 (gap-fix-1, D-192 (narrow the B1 abort marker)): the B1 marker must not OVER-reject. A
    # benign, whole-word `abort` mention
    # in an otherwise-green transcript (a diagnostic filename, a flag, prose) must still PASS — the
    # narrowed marker keys on the glibc SIGABRT line (`^Aborted`), not the standalone word. This is the
    # regression guard for the false-RED the old `\babort(?:ed|ing)?\b` marker introduced.
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs1.txt"
    raw.write_text(raw.read_text()
                   + "\nwrote diagnostic file /tmp/abort.log successfully\n"
                     "abort_on_error=0\nno aborts observed during the run\n")
    rc, out = _run(ev)
    assert rc == 0, f"benign 'abort' mention must PASS (F1 over-rejection guard), got rc={rc}\n{out}"


def test_real_aborted_line_after_verify_fails(tmp_path):
    # F1 (gap-fix-1, D-192 (narrow the B1 abort marker)): the narrowed marker must still catch a
    # GENUINE SIGABRT. A real glibc
    # `Aborted` line after the VERIFY record — appended WITHOUT any other marker so this isolates the
    # `^Aborted` marker itself (not `core dumped`/`GGML_ASSERT`) — must FAIL.
    ev = _copy(tmp_path)
    raw = ev / "the-reference-workstation" / "verify-bs1.txt"
    raw.write_text(raw.read_text() + "\nAborted\n")
    rc, out = _run(ev)
    assert rc != 0 and "failure marker" in out, out


def test_bare_nan_literal_in_derived_fails(tmp_path):
    # B2 (issue-10): a bare `NaN` literal in the derived JSON must be REJECTED at load (stock
    # json.load would silently accept it, and NaN compares always-false → a silent "agree").
    ev = _copy(tmp_path)
    b = json.loads(_bl(ev).read_text())
    b["correctness"]["bs1"]["max_abs"] = float("nan")   # json.dump emits the bare `NaN` literal
    _bl(ev).write_text(json.dumps(b))
    assert "NaN" in _bl(ev).read_text(), "fixture must write a bare NaN literal"
    rc, out = _run(ev)
    assert rc != 0 and ("non-finite" in out or "NaN" in out), out


def test_stringy_nan_in_derived_fails(tmp_path):
    # B2 (issue-10, second layer): a "NaN" STRING loads fine but float() parses it to nan — the
    # math.isfinite() guard must FAIL it before the tolerance compare (which nan would defeat).
    ev = _copy(tmp_path)
    b = json.loads(_bl(ev).read_text())
    b["correctness"]["bs1"]["min_cos"] = "NaN"
    _bl(ev).write_text(json.dumps(b))
    rc, out = _run(ev)
    assert rc != 0 and "non-finite" in out, out
