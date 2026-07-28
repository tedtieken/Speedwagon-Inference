"""todo-2-14a — focused tests for tests/integration/final_gate_common.sh.

The PN-8 compose-only final-gate driver. This todo is ABOUT harness honesty, so the
harness under test must be exemplary: every check ships a POSITIVE test (real input ->
PASS) AND a forced-FAIL NEGATIVE (the negative MUST make the check exit nonzero — a check
with no proven failure mode is unproven, lesson-57 / PN-6).

The fold is exercised in isolation with a FAKE `scripts/ci.sh` — injected ONLY through the
fenced TEST-ONLY hook (env FF_FGC_TEST=1 + FF_FGC_TEST_REPO_ROOT=<throwaway git repo>), which
CANNOT be reached in production (gap-fix-1 #1). These fake-ci.sh runs are LABELED
fault-injection; they are NOT the compose-only proof. The compose-only proof is the packet's
T2 acceptance invocation folding the REAL 8-stage ci.sh green (run at HEAD, committed under
tests/evidence/todo-2-14a/), never here — a test that ran the real ci.sh would recurse
(ci.sh stage-6 runs this very suite).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DRIVER = REPO / "tests" / "integration" / "final_gate_common.sh"


# --------------------------------------------------------------------------- helpers
def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_fake_repo(tmp_path: Path, ci_rc: int = 0, ci_missing: bool = False) -> Path:
    """A throwaway git repo whose scripts/ci.sh is a FAKE that exits ci_rc.

    Lets the fold be exercised without the real 8-stage ci.sh. It is a real git repo so
    the driver's self-authenticating provenance (rev-parse/dirty/fork-count) has something
    to read.
    """
    root = tmp_path / "fakerepo"
    (root / "scripts").mkdir(parents=True)
    (root / "README").write_text("fixture repo\n")  # ensures a non-empty commit
    if not ci_missing:
        ci = root / "scripts" / "ci.sh"
        ci.write_text(
            "#!/usr/bin/env bash\n"
            "echo '=== fake ci.sh (test fixture) ==='\n"
            "echo '=== CI PASSED (declared-skips: 0) ==='\n"
            f"exit {ci_rc}\n"
        )
        ci.chmod(0o755)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "fixture")
    return root


def injection_env(root: Path, corrupt: str | None = None,
             pythonoptimize: bool = False) -> dict:
    """Env that activates the FENCED test-only repo-root injection (never a production lever)."""
    env = os.environ.copy()
    env["FF_FGC_TEST"] = "1"
    env["FF_FGC_TEST_REPO_ROOT"] = str(root)
    if corrupt:
        env["FF_GATE_SELFTEST_CORRUPT"] = corrupt
    if pythonoptimize:
        env["PYTHONOPTIMIZE"] = "1"
    return env


def run_driver(root: Path, out: Path, *legs: str, gate_id: str = "todo-test",
               corrupt: str | None = None, override_driver: Path | None = None,
               extra: tuple[str, ...] = (), pythonoptimize: bool = False,
               ) -> subprocess.CompletedProcess:
    drv = override_driver or DRIVER
    cmd = ["bash", str(drv), "--gate-id", gate_id, "--out", str(out), *legs, *extra]
    return subprocess.run(cmd, capture_output=True, text=True,
                          env=injection_env(root, corrupt, pythonoptimize))


def load(out: Path) -> dict:
    return json.loads(out.read_text())["gate"]


# --------------------------------------------------------------------------- T4 static
def test_bash_n_clean_parse():
    """T4: the driver parses cleanly under bash -n."""
    r = subprocess.run(["bash", "-n", str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- COMPOSE-ONLY PROOF
def _assert_real_ci_evidence(g: dict, repo: Path) -> None:
    """Path-INDEPENDENT verification (todo-2-43d) that a committed gate artifact is REAL
    compose-only ci evidence — produced by folding the verbatim `bash scripts/ci.sh` green in an
    ACTUAL checkout of THIS repository, NOT a tmp fake-repo injection.

    Provenance rides the artifact's captured HEAD under TWO checks (todo-2-43d + todo-2-43j):
    (1) EXISTENCE — the HEAD must resolve to a commit that exists in ``repo``'s object database, so a
    `make_fake_repo` throwaway git repo (whose commits are unrelated shas `git cat-file` cannot
    resolve here) is rejected; and (2) ANCESTRY — the HEAD must be an ancestor of the current tip.
    An accepted T2 run records the repo HEAD it was generated at, which is BY CONSTRUCTION an
    ancestor of any later commit that carries the evidence, so ancestry holds for real evidence
    while a real-but-non-lineage commit (a stale branch, an unrelated/never-merged sha) is rejected
    (D-331 (ancestry-of-HEAD provenance check)). This REPLACES the former ``repo_root == <one
    absolute path>`` assertion, which coupled
    the proof to the single checkout where the evidence happened to be generated and so RED-failed
    in any git worktree or alternate clone (todo-2-43d). ``repo_root`` is still validated as a real
    absolute path, but the identity of the producing repo now rides its git history, not its
    filesystem location — so the SAME artifact verifies from /path/to/speedwagon, a worktree, or a fresh
    clone alike (ancestry is evaluated against ``repo``'s own HEAD, so it is path-independent too).

    Accepted residual bound (honest): an ANCIENT commit that is still on this repo's mainline
    lineage passes both checks. That is a genuine part of the accepted history — a far weaker
    concern than a foreign or unrelated sha, and binding the artifact to its exact producing commit
    is not knowable from committed evidence alone.

    Strength preserved/raised: leg-1 is still the verbatim real ci.sh that PASSED, the fold is an
    honest GREEN/rc-0 with no self-check failure, and the zero-fork witness still holds."""
    assert os.path.isabs(g["repo_root"]), f"repo_root is not an absolute path: {g['repo_root']!r}"
    head = g["git_rev_parse_HEAD"]
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head), head
    resolved = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", f"{head}^{{commit}}"],
        capture_output=True, text=True)
    assert resolved.returncode == 0, (
        f"artifact HEAD {head} is not a commit in THIS repository — real-ci provenance "
        f"unverifiable (a fake-repo injection commits an unrelated sha)\n{resolved.stderr}")
    # todo-2-43j (D-331 (ancestry-of-HEAD provenance check)): existence alone accepts ANY commit in
    # the object DB, including a real but stale/unrelated one; require ancestry-of-HEAD too. A
    # genuine T2 artifact's generating HEAD is
    # always an ancestor of the evidence-carrying commit, so this holds for real evidence and
    # rejects a real-but-non-lineage sha. (`merge-base --is-ancestor` also treats HEAD==HEAD as an
    # ancestor, so an artifact recorded exactly at the current tip still verifies.)
    ancestry = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", head, "HEAD"],
        capture_output=True, text=True)
    assert ancestry.returncode == 0, (
        f"artifact HEAD {head} exists in this repo but is NOT an ancestor of the current tip — a "
        f"real T2 artifact's generating HEAD is always an ancestor of the evidence-carrying commit; "
        f"a non-lineage sha (stale branch / unrelated commit) is rejected\n{ancestry.stderr}")
    # leg-1 is the verbatim real ci.sh, and it PASSED -> GREEN fold, honest artifact.
    assert g["legs"][0]["name"] == "standing-ci"
    assert g["legs"][0]["command"] == "bash scripts/ci.sh"
    assert g["legs"][0]["status"] == "PASS", g["legs"][0]
    assert g["verdict"] == "GREEN" and g["overall_rc"] == 0
    assert g.get("self_check_failed") in (None, False)
    assert g["fork_dirty_count"] == 0, "zero-fork witness in the real T2 artifact"


def _committed_t2_artifact() -> dict:
    """The COMMITTED T2 acceptance artifact, read from the tree at HEAD (`git show`), not the
    working file (lesson-42): this test runs INSIDE ci.sh stage-6, before the current run's
    artifact is (re)written — so it must assert the last accepted, committed green evidence."""
    rel = "tests/evidence/todo-2-14a/final_gate_common.out.json"
    show = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                          capture_output=True, text=True)
    assert show.returncode == 0, f"committed T2 evidence artifact missing at HEAD: {rel}\n{show.stderr}"
    return json.loads(show.stdout)["gate"]


def test_compose_only_proof_is_real_ci_evidence():
    """THE compose-only PROOF (gap-fix-2 #2): asserts against the COMMITTED T2 acceptance
    artifact — a run that folded the REAL `bash scripts/ci.sh` green — NOT an injected fake.
    This is the honest positive: the driver reaches GREEN with the real standing suite. The
    reviewer re-produces it by running the T2 invocation at HEAD (test-plan §T2).

    Provenance is verified PATH-INDEPENDENTLY (todo-2-43d): the artifact's captured HEAD must be
    a commit in this repository, so the proof holds from /path/to/speedwagon, a git worktree, or a fresh
    clone alike — it no longer asserts ``repo_root`` equals one hard-coded checkout path."""
    _assert_real_ci_evidence(_committed_t2_artifact(), REPO)


def test_compose_proof_verification_is_path_independent():
    """todo-2-43d regression (path independence): the compose-only proof must verify the committed
    evidence WITHOUT coupling to the current checkout's absolute path — it previously asserted
    ``repo_root == /path/to/speedwagon`` and so RED-failed in every git worktree / alternate clone.

    POS: the SAME committed artifact, given a repo_root that DELIBERATELY differs from this
    checkout, still verifies — provenance rides the real captured HEAD (a commit in this repo),
    not a filesystem path. NEG-1: an artifact whose HEAD is NOT a commit here (exactly what a
    `make_fake_repo` injection records) is rejected. NEG-2 (todo-2-43j): a REAL but non-lineage
    commit — a resolvable object in THIS repo that is not an ancestor of HEAD, the realistic
    stale/unrelated-commit threat — is rejected by the D-331 (ancestry-of-HEAD provenance check),
    proving the path-independent provenance is bound to the artifact's actual lineage, not merely to
    object existence."""
    g = _committed_t2_artifact()

    # POS: a repo_root that is NOT this checkout must still verify (this is the coupling we removed).
    alt = dict(g)
    alt["repo_root"] = "/some/other/alternate/checkout/frankenfence"
    assert alt["repo_root"] != str(REPO)
    _assert_real_ci_evidence(alt, REPO)

    # NEG-1: a degenerate non-commit HEAD (fake-repo injection's throwaway sha) is not in the object
    # DB -> rejected by the existence check.
    fake = dict(g)
    fake["git_rev_parse_HEAD"] = "0" * 40
    with pytest.raises(AssertionError):
        _assert_real_ci_evidence(fake, REPO)

    # NEG-2 (todo-2-43j): a REAL commit object that is NOT on HEAD's lineage — the realistic
    # stale/unrelated-commit case the all-zeros NEG above does not exercise. Synthesized
    # deterministically with `git commit-tree` (HEAD's tree, no parent): it is a genuine, cat-file-
    # resolvable commit (so it PASSES the existence check) but is unreachable from HEAD, so it must
    # be rejected by the ancestry check (D-331 (ancestry-of-HEAD provenance check)). commit-tree
    # writes only an UNREFERENCED loose object — no ref, no branch — so `git status` stays clean.
    orphan = subprocess.run(
        ["git", "-C", str(REPO), "commit-tree", "HEAD^{tree}", "-m", "2-43j neg probe (unreferenced)"],
        capture_output=True, text=True)
    assert orphan.returncode == 0, orphan.stderr
    orphan_sha = orphan.stdout.strip()
    # Guard the NEG against vacuity: the probe MUST be a real object and MUST NOT be an ancestor.
    assert subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{orphan_sha}^{{commit}}"]
                          ).returncode == 0, "orphan probe is not a real object (NEG-2 would be vacuous)"
    assert subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", orphan_sha, "HEAD"]
                          ).returncode != 0, "orphan probe is unexpectedly an ancestor (NEG-2 vacuous)"
    stale = dict(g)
    stale["git_rev_parse_HEAD"] = orphan_sha
    with pytest.raises(AssertionError):
        _assert_real_ci_evidence(stale, REPO)


# --------------------------------------- fold/provenance MECHANICS (sanctioned fault-injection)
# These use the SANCTIONED TEST-ONLY hook (FF_FGC_TEST=1 + a fake ci.sh) to exercise the fold
# and provenance MECHANICS in isolation. They are NOT the compose-only proof (that is the real
# ci.sh artifact above); a fake-ci.sh run is deliberately faked evidence and the driver says so
# (WARNING asserted below). See gap-fix-2 / D-190 (honest threat model).
def test_faultinj_fold_and_provenance_mechanics(tmp_path):
    """FAULT-INJECTION: fake standing-ci(0) + two PASS legs -> the FOLD yields GREEN/exit 0 and
    the provenance block is emitted. Proves fold+provenance mechanics, NOT compose-only. Also
    asserts the driver loudly warns that this is NOT a compose-only proof."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "alpha|required|true",
                   "--leg", "beta|required|exit 0")
    assert r.returncode == 0, r.stdout + r.stderr
    # the test-only injection must announce itself as NOT a compose-only proof.
    assert "NOT a production/compose-only proof" in r.stderr, r.stderr
    g = load(out)
    # exactly one status record per declared leg, declaration order == result order.
    names = [l["name"] for l in g["legs"]]
    assert names == ["standing-ci", "alpha", "beta"]
    assert g["declared_legs"] == names
    assert all(l["status"] == "PASS" for l in g["legs"])
    assert g["verdict"] == "GREEN"
    assert g["overall_rc"] == 0
    # leg-1 is still recorded verbatim (mechanics), though this is a FAKE ci.sh under the hook.
    assert g["legs"][0]["name"] == "standing-ci"
    assert g["legs"][0]["command"] == "bash scripts/ci.sh"
    # self-authenticating provenance captured by the script (never pasted).
    assert "git_rev_parse_HEAD" in g and len(g["git_rev_parse_HEAD"]) >= 7
    assert "fork_dirty_count" in g and isinstance(g["fork_dirty_count"], int)
    assert isinstance(g["overall_rc"], int)
    assert all(isinstance(l["rc"], int) for l in g["legs"])
    assert "host" in g and "cpu" in g and "no_committed_file_over_10MB" in g
    # one printed status line per leg.
    for n in names:
        assert n in r.stdout


def test_faultinj_degrade_path(tmp_path):
    """FAULT-INJECTION (declared-drop mechanics): a degradable leg rc==20 -> DECLARED-NOT-RUN,
    verdict DEGRADED, exit 20."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--leg", "hw|degradable|exit 20")
    assert r.returncode == 20, (r.returncode, r.stdout + r.stderr)
    g = load(out)
    hw = [l for l in g["legs"] if l["name"] == "hw"][0]
    assert hw["status"].startswith("DECLARED-NOT-RUN")
    assert g["verdict"] == "DEGRADED"
    assert g["overall_rc"] == 20
    assert "DECLARED-NOT-RUN" in r.stdout


def test_faultinj_not_run_declaration(tmp_path):
    """FAULT-INJECTION (mechanics): an explicitly --not-run leg degrades the verdict, named,
    never silent-green."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--not-run", "the-reference-workstation|real-VRAM box absent")
    assert r.returncode == 20
    g = load(out)
    the-reference-workstation = [l for l in g["legs"] if l["name"] == "the-reference-workstation"][0]
    assert the-reference-workstation["status"] == "DECLARED-NOT-RUN real-VRAM box absent"
    assert g["verdict"] == "DEGRADED"


# --------------------------------------------------------------------------- T1 NEG (forced FAIL)
def test_neg_fail_fold(tmp_path):
    """NEG forces FAIL: a required leg rc==1 -> exit 1, that leg prints FAIL (rc=1)."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "good|required|true",
                   "--leg", "bad|required|exit 1")
    assert r.returncode == 1, (r.returncode, r.stdout + r.stderr)
    g = load(out)
    bad = [l for l in g["legs"] if l["name"] == "bad"][0]
    assert bad["status"] == "FAIL (rc=1)"
    assert g["verdict"] == "FAIL"
    assert g["overall_rc"] == 1


def test_neg_degradable_nonzero_not_20_is_fail(tmp_path):
    """NEG: a degradable leg with a NON-20 nonzero rc is a FAIL (only rc==20 degrades)."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--leg", "hw|degradable|exit 2")
    assert r.returncode == 1
    g = load(out)
    hw = [l for l in g["legs"] if l["name"] == "hw"][0]
    assert hw["status"] == "FAIL (rc=2)"


def test_neg_ci_absent_cannot_be_green(tmp_path):
    """NEG (fold mechanics, via the sanctioned test hook): with NO scripts/ci.sh, standing-ci
    FAILs and the gate is NON-GREEN even though every additive leg passes — the fold cannot
    reach green without a passing standing-ci leg."""
    root = make_fake_repo(tmp_path, ci_missing=True)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--leg", "alpha|required|true")
    assert r.returncode != 0, r.stdout + r.stderr
    g = load(out)
    ci = g["legs"][0]
    assert ci["name"] == "standing-ci"
    assert ci["status"].startswith("FAIL")
    assert g["verdict"] == "FAIL"


def test_neg_cannot_redeclare_standing_ci(tmp_path):
    """NEG (leg-spec parse): a normal invocation cannot supply/rename standing-ci via --leg —
    redeclaring it is a duplicate-id error, nonzero, names the offending id."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--leg", "standing-ci|required|true")
    assert r.returncode != 0
    assert "standing-ci" in (r.stdout + r.stderr)


# --- apparatus integrity, fail-closed (parameterized) ---
def test_neg_duplicate_leg_id(tmp_path):
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "dup|required|true",
                   "--leg", "dup|required|true")
    assert r.returncode != 0
    assert "dup" in (r.stdout + r.stderr)


def test_neg_empty_not_run_reason(tmp_path):
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--not-run", "lonely|")
    assert r.returncode != 0
    assert "lonely" in (r.stdout + r.stderr)


@pytest.mark.parametrize("corrupt,offender", [
    ("unknown-result", "ghost-leg"),
    ("drop-result", "tail"),
    ("dup-result", "alpha"),
    ("bad-ci-command", "standing-ci"),
    ("flip-verdict", "verdict"),
])
def test_neg_post_emit_integrity(tmp_path, corrupt, offender):
    """NEG (apparatus integrity, fail-closed): the post-emit self-validator catches an
    emitted out-file whose result set / ci command / fold is inconsistent with the
    declaration — exits nonzero and names the offending id/field."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "alpha|required|true",
                   "--leg", "tail|required|true",
                   corrupt=corrupt)
    assert r.returncode != 0, r.stdout + r.stderr
    assert offender in (r.stdout + r.stderr)


def test_selfcheck_is_load_bearing(tmp_path):
    """lesson-57 can-fail record: neutering the self-validator's set-equality (order) assert
    lets a reordered-result emit WRONGLY pass; the intact driver FAILs the same input. A
    reorder keeps the SET identical (so only the order-sensitive SELFCHECK-CORE assert can
    catch it) — proving that assert is load-bearing, not decorative."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    legs = ("--leg", "alpha|required|true", "--leg", "tail|required|true")
    # intact driver: reordered result -> caught -> nonzero.
    out1 = tmp_path / "g1.json"
    r_intact = run_driver(root, out1, *legs, corrupt="reorder-result")
    assert r_intact.returncode != 0

    # neutered copy: replace the SELFCHECK-CORE assertion line with a no-op.
    mutant = tmp_path / "mutant.sh"
    src = DRIVER.read_text()
    assert "# SELFCHECK-CORE" in src, "marker for the load-bearing assert is missing"
    lines = src.splitlines(keepends=True)
    def _neuter(ln: str) -> str:
        if "# SELFCHECK-CORE" not in ln:
            return ln
        indent = ln[:len(ln) - len(ln.lstrip())]  # preserve the assert's own indentation
        return f"{indent}pass  # SELFCHECK-CORE (neutered by test)\n"
    lines = [_neuter(ln) for ln in lines]
    mutant.write_text("".join(lines))
    out2 = tmp_path / "g2.json"
    r_mut = run_driver(root, out2, *legs, corrupt="reorder-result", override_driver=mutant)
    # With the order-sensitive check neutered, the reorder slips through to a wrong GREEN —
    # demonstrating the intact assert was doing the work.
    assert r_mut.returncode == 0, (r_mut.returncode, r_mut.stdout + r_mut.stderr)


# --------------------------------------------------------------------------- T4 malformed CLI
def test_cli_missing_out(tmp_path):
    root = make_fake_repo(tmp_path, ci_rc=0)
    r = subprocess.run(["bash", str(DRIVER), "--gate-id", "x"],
                       capture_output=True, text=True, env=injection_env(root))
    assert r.returncode != 0
    assert "out" in (r.stdout + r.stderr).lower()


def test_cli_missing_gate_id(tmp_path):
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = subprocess.run(["bash", str(DRIVER), "--out", str(out)],
                       capture_output=True, text=True, env=injection_env(root))
    assert r.returncode != 0
    assert "gate-id" in (r.stdout + r.stderr).lower()


# --- gap-fix-1 #2: duplicate single-value flags FAIL-CLOSED (no silent last-wins) ---
def test_neg_duplicate_gate_id(tmp_path):
    """NEG forces FAIL: repeating --gate-id is a fail-closed error (blocks ordering-based
    replacement), not a silent last-wins."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = subprocess.run(["bash", str(DRIVER), "--gate-id", "a", "--gate-id", "b",
                        "--out", str(out)], capture_output=True, text=True,
                       env=injection_env(root))
    assert r.returncode != 0
    assert "gate-id" in (r.stdout + r.stderr).lower()


def test_neg_duplicate_out(tmp_path):
    """NEG forces FAIL: repeating --out is a fail-closed error."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    o1 = tmp_path / "a.json"; o2 = tmp_path / "b.json"
    r = subprocess.run(["bash", str(DRIVER), "--gate-id", "x", "--out", str(o1),
                        "--out", str(o2)], capture_output=True, text=True,
                       env=injection_env(root))
    assert r.returncode != 0
    assert "out" in (r.stdout + r.stderr).lower()


# --- gap-fix-1 #1: compose-only is STRUCTURAL — no production repo-root lever ---
def test_no_production_repo_root_flag(tmp_path):
    """gap-fix-1 #1: --repo-root no longer exists as a production option. Attempting to point
    the gate at a fake repo via --repo-root is rejected as an unknown flag (fail-closed), so
    a caller cannot redirect standing-ci at a stub green ci.sh."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    # Note: NO injection env — this is the production contract. --repo-root must be rejected
    # BEFORE any ci.sh runs (die at arg-parse), so this never triggers the real ci.sh.
    r = subprocess.run(["bash", str(DRIVER), "--gate-id", "x", "--out", str(out),
                        "--repo-root", str(root)], capture_output=True, text=True)
    assert r.returncode != 0, r.stdout + r.stderr
    assert "repo-root" in (r.stdout + r.stderr) or "unknown" in (r.stdout + r.stderr).lower()
    assert not out.exists(), "no out-file should be written on a fail-closed arg error"


def test_injection_hook_is_fenced_behind_test_flag_in_source(tmp_path):
    """gap-fix-1 #1: the ONLY consumer of FF_FGC_TEST_REPO_ROOT is gated by an explicit
    FF_FGC_TEST=1 check — so the injection cannot be reached in production. Also: activating
    the hook with a nonexistent path fails closed (proves the flag path is live, not dead)."""
    src = DRIVER.read_text()
    assert "FF_FGC_TEST_REPO_ROOT" in src
    # the injected root is assigned to REPO_ROOT, and that assignment sits under an explicit
    # FF_FGC_TEST=1 guard in the same conditional.
    fenced = [ln for ln in src.splitlines() if 'REPO_ROOT="$FF_FGC_TEST_REPO_ROOT"' in ln]
    assert fenced, "no assignment from FF_FGC_TEST_REPO_ROOT found"
    assert any('"${FF_FGC_TEST:-}" = 1' in ln and "FF_FGC_TEST_REPO_ROOT" in ln
               for ln in src.splitlines()), \
        "the FF_FGC_TEST=1 fence guarding the injection is missing/not co-located"

    # functional: flag ON + nonexistent path -> fail-closed (the hook is live, not dead code).
    out = tmp_path / "g.json"
    env = os.environ.copy()
    env["FF_FGC_TEST"] = "1"
    env["FF_FGC_TEST_REPO_ROOT"] = str(tmp_path / "does-not-exist")
    r = subprocess.run(["bash", str(DRIVER), "--gate-id", "x", "--out", str(out)],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0
    assert "not a directory" in (r.stdout + r.stderr)


# --- gap-fix-1 #3: the self-check survives PYTHONOPTIMIZE=1 (asserts are stripped) ---
def test_selfcheck_survives_pythonoptimize(tmp_path):
    """gap-fix-1 #3: under PYTHONOPTIMIZE=1 (which strips `assert`), the post-emit integrity
    check must STILL catch a corruption and fail nonzero — proving it uses explicit conditional
    exits, not asserts."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "alpha|required|true",
                   "--leg", "tail|required|true",
                   corrupt="drop-result", pythonoptimize=True)
    assert r.returncode != 0, r.stdout + r.stderr
    assert "APPARATUS-INTEGRITY FAIL" in (r.stdout + r.stderr)


# --- gap-fix-1 #4: a failed self-check makes the OUT-FILE honest (no retained GREEN) ---
@pytest.mark.parametrize("corrupt", ["drop-result", "flip-verdict", "unknown-result"])
def test_outfile_verdict_matches_exit_on_corruption(tmp_path, corrupt):
    """gap-fix-1 #4: on a self-check failure the emitted artifact is rewritten to the honest
    FAIL verdict — the out-file can never retain GREEN while the process exit is nonzero."""
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out,
                   "--leg", "alpha|required|true",
                   "--leg", "tail|required|true",
                   corrupt=corrupt)
    assert r.returncode != 0
    g = load(out)
    assert g["verdict"] == "FAIL", g
    assert g["overall_rc"] == r.returncode, (g["overall_rc"], r.returncode)
    assert g.get("self_check_failed") is True


@pytest.mark.parametrize("legspec", [
    "nofields",              # no pipes
    "name|badpolicy|true",   # policy not in {required,degradable}
    "bad name|required|true",  # name violates identifier grammar (space)
    "|required|true",        # empty name
])
def test_cli_malformed_legspec(tmp_path, legspec):
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, "--leg", legspec)
    assert r.returncode != 0, (legspec, r.stdout + r.stderr)


def test_cli_unknown_flag(tmp_path):
    root = make_fake_repo(tmp_path, ci_rc=0)
    out = tmp_path / "g.json"
    r = run_driver(root, out, extra=("--bogus",))
    assert r.returncode != 0
