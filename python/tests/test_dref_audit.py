"""Decision cites are audited BY SUBJECT (lesson-6 x3; hld §9 rider).

This upgrades the old existence-only check into a three-rule subject audit over
the tracked sweep (scripts/*.sh, python/**/*.py, cpp/ff/**, PLUS .gitignore —
issue-1's in-surface widening):

  Rule 1 (existence, all cites): every cited D-NNN is a heading in
    _sahltt/IMPLEMENTATION_DECISIONS.md.
  Rule 2 (subject, title-bearing cites): for ``D-NNN (short title)``,
    tokens(parenthetical) ⊆ tokens(heading title) — a token-subset match. A
    failing title-bearing cite is fixed by correcting the CITE, never by
    loosening the rule.
  Rule 3 (no new bare cites): a bare ``D-NNN`` (no parenthetical) is allowed only
    if (relpath, id) is in the frozen ``dref_grandfather.yaml`` ledger.

The grandfather ledger freezes PRE-EXISTING non-conforming cites (bare, or
title-bearing-but-wrong-subject) so inherited debt does not block, while every
NEW cite must conform. It only ever shrinks (Rule-4 harvest test). Cites whose ID
does not resolve are never grandfathered — Rule 1 always flags them.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
HEADING_RE = re.compile(r"^## (D-\d{3}) — (.+)$", re.MULTILINE)
CITE_RE = re.compile(r"D-(\d{3})(?: \(([^)\n]{1,80})\))?")
GRANDFATHER = Path(__file__).resolve().parent / "dref_grandfather.yaml"


def _headings() -> dict:
    text = (REPO_ROOT / "_sahltt" / "IMPLEMENTATION_DECISIONS.md").read_text()
    return {m.group(1): m.group(2) for m in HEADING_RE.finditer(text)}


def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _swept_files():
    out = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files",
         "scripts/*.sh", "python/**/*.py", "cpp/ff/**", "cpp/fork-patches/**",
         ".gitignore"],
        capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def _cites():
    """Yield (relpath, id, parenthetical_or_None) for every decision cite."""
    for rel in _swept_files():
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(errors="ignore")   # skip binary/unreadable defensively
        except OSError:
            continue
        for m in CITE_RE.finditer(text):
            yield rel, "D-" + m.group(1), m.group(2)


def _grandfather() -> set:
    data = yaml.safe_load(GRANDFATHER.read_text()) or []
    return {(row["file"], row["id"]) for row in data}


def test_dref_citations_resolve():
    """Rule 1 (upgraded existing existence check; sweep now includes .gitignore)."""
    headings = _headings()
    assert headings, "no decision headings found — wrong repo root?"
    dangling = sorted({(rel, cid) for rel, cid, _ in _cites() if cid not in headings})
    assert not dangling, f"dangling decision-log citations (file, id): {dangling}"


def test_dref_title_bearing_cites_match_headings():
    """Rule 2 — token-subset subject match for title-bearing cites."""
    headings = _headings()
    grandfathered = _grandfather()
    violations = []
    for rel, cid, par in _cites():
        if par is None or cid not in headings:
            continue
        if _tokens(par) <= _tokens(headings[cid]):
            continue
        if (rel, cid) in grandfathered:
            continue
        violations.append((rel, f"{cid} ({par})", headings[cid]))
    assert not violations, (
        "title-bearing cites whose parenthetical is not a token-subset of the "
        f"heading (file, cite, heading): {violations}")


def test_dref_no_new_bare_cites():
    """Rule 3 — bare cites allowed only if grandfathered."""
    grandfathered = _grandfather()
    violations = []
    for rel, cid, par in _cites():
        if par is not None:
            continue
        if (rel, cid) in grandfathered:
            continue
        violations.append((rel, cid))
    assert not violations, (
        "new bare decision cites (use the title-bearing form 'D-0NN (short "
        f"title)'): {sorted(set(violations))}")


def test_dref_grandfather_list_matches_reality():
    """Rule-4 harvest: every grandfathered (file, id) still exists as a
    non-conforming cite (the ledger only ever shrinks; a stale row fails so
    corrected cites get harvested out)."""
    headings = _headings()
    # (file, id) -> does a non-conforming cite still exist there?
    nonconforming = set()
    for rel, cid, par in _cites():
        if cid not in headings:
            continue
        if par is None or not (_tokens(par) <= _tokens(headings[cid])):
            nonconforming.add((rel, cid))
    stale = sorted(_grandfather() - nonconforming)
    assert not stale, (
        f"grandfather rows no longer backed by a non-conforming cite — delete "
        f"them (the ledger only shrinks): {stale}")
