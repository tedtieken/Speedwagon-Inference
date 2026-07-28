"""todo-2-40 — Speedwagon v0.1 browser-surface honesty + robots-README rename regression.

Pure-filesystem / git-metadata checks only (no ``rich``, no ``ff`` import), so this module is
safe for the release test collection. Covers T1–T5 of the todo-2-40 test plan:

- T1 ``test_index_shows_v01_and_attribution``
- T2 ``test_version_matches_package``
- T3 ``test_no_llama_chat_remnants``
- T4 ``test_no_jargon_or_synthetic_speed``
- T5 ``test_robots_readme_renamed``

The old robots-README name is assembled from fragments (never spelled contiguously in this file)
so the module cannot self-fail the whole-tree zero-proof grep in T5 / test-plan S4.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "python" / "ff" / "webui" / "index.html"
PYPROJECT = ROOT / "python" / "pyproject.toml"
UVLOCK = ROOT / "python" / "uv.lock"
RUNNER = ROOT / "python" / "ff" / "runner.py"
CLI = ROOT / "python" / "ff" / "cli.py"

CANONICAL = "Speedwagon v0.1 powered by llama.cpp"

# Old robots-README filename, split so this source never contains it contiguously.
_OLD_ROBOTS_README = "README-" + "AGENTS.md"
_OLD_ROBOTS_STEM = "README-" + "AGENTS"
NEW_ROBOTS_README = "README-FOR-ROBOTS.md"

# The ONLY files permitted to quote the old robots-README name: the immutable todo-2-40
# planning/review/history record that legitimately documents the rename. Everything else in
# the tree — including any *new* file dropped into the todo-2-40 folder — must be old-name clean.
# Narrowed from a whole-directory exclusion (todo-2-40 review-1 MINOR) so a stray current-path
# citation inside this folder is no longer silently allowlisted.
#
# gap-fix-2 (review-2 MINOR-1): the two LIVING/append-only files (`handoff.md`, `lab-notes.md`)
# were removed from the allowlist — a stale current-path citation added to either later must red
# the sweep. Their pre-existing historical quotes of the old name were rewritten NON-contiguously
# (the fragment-`+`-fragment split this module uses on itself), so they need no allowlist entry.
# Only the frozen planning/review/spec files that legitimately record the rename remain.
_OLD_NAME_HISTORY_ALLOWLIST = (
    "_sahltt/todos/todo-2-40/open-questions.md",
    "_sahltt/todos/todo-2-40/plan-fable.md",
    "_sahltt/todos/todo-2-40/plan-gptsol.md",
    "_sahltt/todos/todo-2-40/plan-integrated.md",
    "_sahltt/todos/todo-2-40/review-1-gptsol.md",
    "_sahltt/todos/todo-2-40/review-1-opus.md",
    # Frozen pass-2 review-lane records; review-2-opus.md legitimately quotes the old name in its
    # mutation-audit findings (same class as the review-1 pair above), gap-fix-2.
    "_sahltt/todos/todo-2-40/review-2-gptsol.md",
    "_sahltt/todos/todo-2-40/review-2-opus.md",
    "_sahltt/todos/todo-2-40/spec-arch-hld.md",
    "_sahltt/todos/todo-2-40/test-plan.md",
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=check
    )


def _header_block(html: str) -> str:
    m = re.search(r"<header\b.*?</header>", html, re.DOTALL | re.IGNORECASE)
    assert m, "index.html has no <header> block"
    return m.group(0)


def _render_text(html_fragment: str) -> str:
    """Approximate rendered text: strip tags, collapse whitespace to single spaces.

    This is what a reader sees as one contiguous run, so a canonical string split across
    fragments in the correct order still reads contiguously, but a reordered or
    text-interrupted header does not.
    """
    stripped = re.sub(r"<[^>]+>", "", html_fragment)
    return re.sub(r"\s+", " ", stripped).strip()


def _css_rules(html: str):
    """Yield (selector, declaration-body) for every top-level rule in every <style> block."""
    for block in re.findall(r"<style\b[^>]*>(.*?)</style>", html, re.DOTALL | re.IGNORECASE):
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", block):
            yield selector.strip(), body


# Matches the bare `header` element selector (not `.header`, `#header`, or a hyphenated word).
_HEADER_ELEMENT = re.compile(r"(?<![.\w#-])header(?![\w-])")
# Ancestor element selectors: hiding an ancestor also hides the header nested inside it.
_ANCESTOR_ELEMENTS = re.compile(r"(?<![.\w#-])(?:html|body)(?![\w-])")
# Property/value declarations that hide or visually annihilate an element. Matched as an EXACT
# (property, value) pair — so a real value like `font-size:0.9rem` is never mistaken for a hide.
_HIDE_DECLS = frozenset({
    ("display", "none"),
    ("visibility", "hidden"),
    ("visibility", "collapse"),
    ("opacity", "0"),
    ("font-size", "0"),
})


def _selector_targets_header(selector: str) -> bool:
    """True if any comma-part of the selector can hide the header, its branding/attribution spans,
    or an ANCESTOR (`html`, `body`, `:root`, universal `*`) that contains the header. Ancestor and
    universal hides are covered because CSS applied to them cascades over the nested header
    (gap-fix-2: pass-1 T1 only checked the header element and the two spans)."""
    for part in selector.split(","):
        p = part.strip()
        if (
            _HEADER_ELEMENT.search(p)
            or _ANCESTOR_ELEMENTS.search(p)
            or ".brand" in p
            or ".powered" in p
            or ":root" in p
            or "*" in p
        ):
            return True
    return False


def _hiding_declarations(body: str):
    """Yield each (property, value) declaration in a rule body that hides/minimizes the element.

    Normalizes the body first: strips CSS comments, strips ALL whitespace (so `display:\\n none`
    and `display : none` both reduce to `display:none`), lowercases, and drops `!important`. The
    pass-1 check only stripped literal spaces, so a newline/tab inside the declaration slipped
    through (gap-fix-2)."""
    stripped = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    stripped = re.sub(r"\s+", "", stripped).lower()
    for decl in stripped.split(";"):
        if ":" not in decl:
            continue
        prop, _, val = decl.partition(":")
        val = val.replace("!important", "")
        if (prop, val) in _HIDE_DECLS:
            yield prop, val


def _open_tag_has_hidden_attr(html: str, tag: str) -> bool:
    """True if the first opening ``<tag ...>`` carries the boolean HTML ``hidden`` attribute.

    Catches `<header hidden>` and an ancestor `<html hidden>` / `<body hidden>` — a non-CSS way to
    hide the header the pass-1 T1 did not check (gap-fix-2). Matches ``hidden`` only as a standalone
    attribute token, not as a substring of some value/attribute name."""
    m = re.search(rf"<{tag}\b([^>]*)>", html, re.IGNORECASE)
    if not m:
        return False
    return re.search(r"(?:^|\s)hidden(?:\s|=|/|$)", m.group(1), re.IGNORECASE) is not None


def test_index_shows_v01_and_attribution():
    """T1: canonical identity appears CONTIGUOUSLY in the <title> and the rendered header,
    and no style block hides/minimizes the header or its branding spans."""
    html = _text(INDEX)

    title = re.search(r"<title>(.*?)</title>", html, re.DOTALL | re.IGNORECASE)
    assert title is not None, "index.html has no <title>"
    assert title.group(1).strip() == CANONICAL, f"<title> is {title.group(1)!r}, want {CANONICAL!r}"

    # The canonical identity+attribution must read as one contiguous run in the rendered
    # header — reordering or splicing text between the identity and the attribution reds this.
    header = _header_block(html)
    rendered = _render_text(header)
    assert CANONICAL in rendered, (
        f"canonical branding is not contiguous in the rendered header; rendered header text "
        f"is {rendered!r}, want a run containing {CANONICAL!r}"
    )

    # The attribution span must still be present in the header markup.
    assert 'class="powered"' in header, "the attribution span is missing from the header"

    # Effective visibility, part 1 — CSS: no rule targeting the header element, the branding/
    # attribution spans, or an ancestor (`html`/`body`/`:root`/universal `*`) may hide or minimize
    # them. Robust to whitespace/newlines inside declarations and to CSS comments (gap-fix-2). The
    # collapsible .thinking panel legitimately uses display:none, but it targets neither the header
    # nor an ancestor, so it is not flagged.
    for selector, body in _css_rules(html):
        if not _selector_targets_header(selector):
            continue
        hides = list(_hiding_declarations(body))
        assert not hides, (
            f"header/branding/ancestor selector {selector!r} hides the attribution via "
            + ", ".join(f"{prop}:{val}" for prop, val in hides)
        )

    # Effective visibility, part 2 — HTML: neither the <header> nor an ancestor (<html>/<body>) may
    # carry the boolean `hidden` attribute, which hides the element without any CSS (gap-fix-2).
    for tag in ("header", "html", "body"):
        assert not _open_tag_has_hidden_attr(html, tag), (
            f"<{tag}> carries the HTML `hidden` attribute, hiding the header/attribution"
        )


def test_version_matches_package():
    """T2: one version source — pyproject 0.1.0, uv.lock in lockstep, HTML literal bound to it."""
    meta = tomllib.loads(_text(PYPROJECT))
    version = meta["project"]["version"]
    assert version == "0.1.0", f"pyproject version is {version!r}, want '0.1.0'"

    major, minor = version.split(".")[:2]
    display = f"v{major}.{minor}"
    assert display == "v0.1", f"derived display {display!r} != 'v0.1'"

    html = _text(INDEX)
    assert f"Speedwagon {display} powered by llama.cpp" in html, \
        "HTML branding literal is not bound to the package major.minor version"

    # The editable frankenfence entry in uv.lock must match, else `uv run --frozen` self-reds.
    lock = _text(UVLOCK)
    m = re.search(r'name = "frankenfence"\nversion = "([^"]+)"', lock)
    assert m is not None, "uv.lock has no frankenfence editable entry"
    assert m.group(1) == "0.1.0", f"uv.lock frankenfence version is {m.group(1)!r}, want '0.1.0'"


def test_no_llama_chat_remnants():
    """T3: the vendored stock chat is gone from the tree, the page, and the CLI/runner."""
    assert not (ROOT / "python" / "ff" / "webui" / "llama-chat").exists(), \
        "python/ff/webui/llama-chat still exists on disk"
    assert "llama-chat" not in _text(INDEX), "index.html still references llama-chat"
    assert "llama-chat" not in _text(RUNNER), "runner.py still references llama-chat"
    assert "llama-chat" not in _text(CLI), "cli.py still references llama-chat"

    tracked = _git("ls-files", "python/ff/webui").stdout.split()
    assert tracked == ["python/ff/webui/index.html"], \
        f"tracked webui inventory must be exactly the one Speedwagon page; got {tracked}"


def test_no_jargon_or_synthetic_speed():
    """T4: no unsupported slogan copy and no synthetic speed/telemetry markup in the browser page."""
    html = _text(INDEX)
    for banned in ("mirror graph", "no substitutions", "seam &rarr;", "seam →",
                   "Order up a prompt", "tok/s", "<meter", "<progress"):
        assert banned not in html, f"forbidden browser copy/markup present: {banned!r}"

    # A bare 'speed' token (class/id/word) would signal synthetic speed markup; 'Speedwagon' is
    # exempt because \bspeed\b requires a trailing word boundary the compound name does not have.
    assert re.search(r"\bspeed\b", html, re.IGNORECASE) is None, \
        "a standalone 'speed' token is present — no synthetic speed markup is allowed"


def test_robots_readme_renamed():
    """T5: robots README renamed; zero old-name citations outside the allowlisted planning folder."""
    tracked = set(_git("ls-files").stdout.splitlines())
    assert NEW_ROBOTS_README in tracked, f"{NEW_ROBOTS_README} is not tracked"
    assert _OLD_ROBOTS_README not in tracked, f"{_OLD_ROBOTS_README} is still tracked"

    # Whole committed-tree sweep for the old stem, case-INsensitively (a lower- or mixed-case
    # spelling of the old name is just as stale as the canonical one), excluding ONLY the
    # specific immutable todo-2-40 history files that legitimately record the rename.
    excludes = [f":(exclude){path}" for path in _OLD_NAME_HISTORY_ALLOWLIST]
    r = _git("grep", "-rIin", _OLD_ROBOTS_STEM, "--", ".", *excludes, check=False)
    # git grep: rc 0 => matches found (failure here), rc 1 => none (pass).
    assert r.returncode == 1 and r.stdout.strip() == "", \
        f"old robots-README name still cited outside the allowlist:\n{r.stdout}"
