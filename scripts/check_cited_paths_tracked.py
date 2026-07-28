#!/usr/bin/env python3
# check_cited_paths_tracked.py — mechanical cited-path-is-tracked gate (lesson-42).
#
# ── WHY ─────────────────────────────────────────────────────────────────────────────────────
#   THREE times an evidence markdown cited an artifact path that was not git-tracked at HEAD
#   (T20-N4/C-5 → 2-21 B-1 → 2-6 F-C1), each time swallowed silently: a `.gitignore *.log`
#   rule, a file that only existed on another Box, a dangling/renamed path. A convention comment
#   did not stop the recurrence; only a mechanical tripwire does (lesson-42). This is that
#   tripwire: it extracts path citations from the committed evidence markdown and asserts each
#   resolves to a file git-tracked AT HEAD.
#
# ── COMMITTED-TREE DISCIPLINE (lesson-42, load-bearing) ─────────────────────────────────────
#   Resolution is against the COMMITTED tree — `git ls-tree -r --name-only HEAD` — NOT the
#   writer's filesystem. The whole failure mode is a file that exists on disk (or on another
#   Box) but was never committed / is cited by a broken path; reading the filesystem would green
#   exactly the defect we are catching. In the default mode the markdown SOURCE is also read from
#   the committed tree (`git show HEAD:<path>`). Explicit-file mode (FILE... args) reads the
#   markdown from disk — used ONLY by the self-test fixtures — but STILL resolves citations
#   against the committed HEAD tree.
#
# ── THE STRICT GRAMMAR (human-ruled 2026-07-14; see D-195, SPEC_ISSUE SI-021) ────────────────
#   A path token extracted from the markdown is an ENFORCED citation (MUST resolve to a tracked
#   HEAD blob) iff it is anchored to a repo-root prefix — one of:
#         tests/  python/  scripts/  cpp/  _sahltt/  docs/
#   AND carries a file extension, AND is not structurally excluded (below). Two forms:
#     1. BACKTICK-wrapped `` `tests/foo/bar.md` `` — any file extension counts (the backticks
#        already declare "this is a literal path").
#     2. BARE inline (prose) — the final component must carry a *code/doc* extension (CODE_DOC_EXT
#        below) so bare prose that merely contains a slash is not swept in.
#     3. GLOB / BRACE forms (`scripts/*.sh`, `_sahltt/todos/todo-2-14a/{a,b}.md`) must EXPAND to
#        >= 1 tracked match; a glob that matches nothing is a violation. A PER-MEMBER brace with the
#        extension INSIDE each member (`scripts/{a.sh,b.sh}`) is enforced member-by-member — each
#        expansion must resolve (F-brace, D-196 (cited-path gate — four precision fixes)).
#
#   PRECISION NORMALIZATION (D-196 (cited-path gate — four precision fixes)):
#     * `:line` / `:line:col` SOURCE LOCATOR (`foo.py:42`, `foo.py:42:5`) is STRIPPED before the
#       extension test — `:` rides in the token char class, so without this the extension anchor
#       fails and the citation is silently dropped (F1). `file:line` is the dominant precise form
#       (CLAUDE.md mandates it), so it MUST enforce. A trailing `#anchor` is likewise dropped (`#`
#       is simply outside the token char class).
#     * A repo-root prefix only STARTS a token at a real LEFT BOUNDARY (start-of-string or a
#       non-path char before it). A prefix EMBEDDED after a path char is an inner match of a LONGER
#       path (`/path/to/…/tests/x`, `../tests/x`, a URL with `/tests/`, `attest/tests/x`) and must NOT
#       start a token — else it dodges the absolute/`../`/URL exclusions below (F2).
#     * FENCED code blocks (``` / ~~~) are SKIPPED entirely — their paths are illustrative sample
#       text (examples, transcripts), not load-bearing citations, so enforcing them over-rejects (F3).
#
#   STRUCTURALLY EXCLUDED (reported informationally, NEVER a FAIL — positive & narrow so the
#   heterogeneous evidence corpus does not false-RED, decomposition-proposal §4):
#     * absolute paths (`/path/to/...`, `/home/user`, `~/...`) — external data/model/scratch.
#     * URLs / scheme forms (`http://`, `https://`, `tcp://`, `ipc://`, `file://`).
#     * `../`-relative and md-dir-relative paths (not repo-root anchored) — deliberately out of
#       the STRICT boundary (md-relative resolution is the false-RED surface the human excluded).
#     * `<placeholder>` templates (`byteident/<MODEL>/*.fnv`, `<dir>/<name>/tokens.txt`).
#     * directory-only refs (no file extension) and non-path prose.
#     * THE FORK PATH `cpp/ff_llama.cpp` and its subtree `cpp/ff_llama.cpp/...` — SPECIAL-CASED.
#       It is the pinned fork checkout (a SEPARATE git tree, never in OUR `git ls-tree HEAD`), and
#       evidence cites it constantly for zero-fork claims. NB it *looks* like a `.cpp` source file
#       to a naive path regex but is a DIRECTORY — so it must be neither flagged nor mistaken for a
#       tracked source file. (Our real tracked C++ lives under `cpp/ff/…`, which is unaffected.)
#
# ── USAGE ────────────────────────────────────────────────────────────────────────────────────
#   check_cited_paths_tracked.py                # scan the committed evidence md set (ci.sh stage)
#   check_cited_paths_tracked.py FILE [FILE...] # scan explicit files from disk (self-test only)
#
# Exit: 0 = every enforced citation resolves; 1 = at least one unresolved (file:line + path).
import fnmatch
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPO_ROOT_PREFIXES = ("tests/", "python/", "scripts/", "cpp/", "_sahltt/", "docs/")

# Bare (non-backtick) inline citations must carry one of these code/doc extensions to be enforced
# — a narrow whitelist so prose containing a slash is not swept in. Backtick spans accept any ext.
CODE_DOC_EXT = {
    "sh", "py", "cpp", "cc", "cxx", "c", "h", "hpp", "hh", "md", "txt", "rst",
    "yaml", "yml", "json", "jsonl", "toml", "cfg", "ini", "patch", "diff",
    "cmake", "mk", "make", "cu", "cuh",
}

# The pinned-fork checkout: a directory that masquerades as a .cpp file. Special-cased exclusion.
FORK_PATH = "cpp/ff_llama.cpp"

# A path-ish token: repo-root-anchored run over the path character class (incl. glob/brace/<>).
# We only ever START a token at a repo-root prefix, so bare prose slashes are never candidates.
PATH_CHARS = r"[A-Za-z0-9_./*?{},<>+=~@:-]"
_PREFIX_ALT = "|".join(re.escape(p) for p in REPO_ROOT_PREFIXES)
# LEFT-BOUNDARY ANCHORING (F2, D-196 (cited-path gate — four precision fixes)): a repo-root prefix
# only STARTS a token at a real left boundary — start-of-string, or a non-path char before it
# (whitespace / backtick / quote / paren / pipe). Preceded by a path char (`/`, alnum, `.`, `_`, `-`)
# the prefix is an INNER match inside a LONGER path (`/path/to/…/tests/x.py`, `../tests/x.py`, a URL with
# `/tests/`, `attest/tests/x.py`) and MUST NOT start a token — otherwise it tokenizes to a bare
# `tests/x.py` that dodges the absolute/`../`/URL exclusions (is_excluded never sees the prefix) and
# gets wrongly enforced. The negative lookbehind forbids exactly that path-char-before case; it also
# corrects the D-195 "word-boundary" overclaim (`attest/tests/…` was NOT bounded before).
TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_./-])(?:" + _PREFIX_ALT + r")" + PATH_CHARS + r"*")

# A trailing :line or :line:col SOURCE LOCATOR (foo.py:42, foo.py:42:5). `:` is in PATH_CHARS so it
# rides along in the token; we strip it BEFORE the extension test (F1, D-196) exactly as a trailing
# #anchor is naturally dropped (`#` is not a path char), so `foo.py:42` enforces `foo.py`.
LOCATOR_RE = re.compile(r":\d+(?::\d+)?$")

# Single-backtick code spans on a line (``…`` handled by the outer/greedy match is unnecessary here).
BACKTICK_RE = re.compile(r"`([^`]+)`")


def git_tracked_set():
    out = subprocess.run(
        ["git", "-C", REPO_ROOT, "ls-tree", "-r", "--name-only", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout
    return set(line for line in out.splitlines() if line)


def read_committed_md():
    """Yield (display_path, text) for every tracked tests/evidence/**/*.md at HEAD."""
    out = subprocess.run(
        ["git", "-C", REPO_ROOT, "ls-tree", "-r", "--name-only", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout
    for path in out.splitlines():
        if re.match(r"^tests/evidence/.*\.md$", path):
            blob = subprocess.run(
                ["git", "-C", REPO_ROOT, "show", "HEAD:" + path],
                check=True, capture_output=True, text=True,
            ).stdout
            yield path, blob


def read_disk_files(paths):
    for p in paths:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            # display path relative to repo root when possible
            ap = os.path.abspath(p)
            disp = os.path.relpath(ap, REPO_ROOT) if ap.startswith(REPO_ROOT + os.sep) else p
            yield disp, fh.read()


def strip_trailing_punct(tok):
    # Trailing markdown/prose punctuation that is not part of a path.
    return tok.rstrip(").,:;!?'\"`>*")


def normalize_token(tok):
    """Strip trailing prose punctuation, then a trailing :line[:col] source locator (F1, D-196):
    `foo.py:42` and `foo.py:42:5` normalize to `foo.py`, analogous to how a trailing #anchor is
    dropped by the token char class. Punctuation is stripped first so `foo.py:42).` -> `foo.py`."""
    return LOCATOR_RE.sub("", strip_trailing_punct(tok))


def is_excluded(tok):
    """Structural exclusion — returns a reason string if excluded, else None."""
    if tok.startswith("/") or tok.startswith("~"):
        return "absolute"
    if "://" in tok:
        return "url/scheme"
    if tok.startswith("../") or tok.startswith("./") or "/../" in tok:
        return "relative-escape"
    if "<" in tok or ">" in tok:
        return "placeholder"
    if tok == FORK_PATH or tok.startswith(FORK_PATH + "/"):
        return "fork-path"
    return None


def _component_ext(tok, code_doc_only):
    """True if the final path component of a brace-free token carries a (code/doc-restricted) ext."""
    last = tok.rsplit("/", 1)[-1]
    m = re.search(r"\.([A-Za-z0-9_]+)$", last)
    if not m:
        return False
    if code_doc_only:
        return m.group(1).lower() in CODE_DOC_EXT
    return True


def has_extension(tok, code_doc_only):
    """True if the token names a file with an extension. BRACE-AWARE (F-brace, D-196): the extension
    may sit OUTSIDE the group (`{a,b}.md`) OR INSIDE each member (`{a.sh,b.sh}`). We brace-expand and
    require EVERY expansion to carry a (code/doc-restricted if bare) extension — so a per-member brace
    is enforced member-by-member (each member then checked tracked by citation_resolves), not silently
    dropped because the token ends in `}`."""
    for cand in (brace_expand(tok) if "{" in tok else [tok]):
        if not _component_ext(cand, code_doc_only):
            return False
    return True


def is_glob(tok):
    return any(c in tok for c in "*?{}")


def brace_expand(tok):
    """Expand the first {a,b,c} group; recurse. No brace -> [tok]."""
    i = tok.find("{")
    if i == -1:
        return [tok]
    depth = 0
    j = i
    while j < len(tok):
        if tok[j] == "{":
            depth += 1
        elif tok[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    if j >= len(tok) or depth != 0:
        return [tok]  # unbalanced -> treat literally
    pre, body, post = tok[:i], tok[i + 1:j], tok[j + 1:]
    out = []
    for alt in split_top_commas(body):
        for tail in brace_expand(post):
            out.append(pre + alt + tail)
    return out


def split_top_commas(body):
    parts, depth, cur = [], 0, ""
    for ch in body:
        if ch == "{":
            depth += 1
            cur += ch
        elif ch == "}":
            depth -= 1
            cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def resolves(tok, tracked):
    """A concrete (post-brace) token resolves iff exact-tracked, or (glob) matches >=1 tracked."""
    if is_glob(tok):
        return any(fnmatch.fnmatch(t, tok) for t in tracked)
    return tok in tracked


def citation_resolves(tok, tracked):
    """Brace-expand then require every expansion to resolve (a brace form names >=1 file each)."""
    for expanded in brace_expand(tok):
        if not resolves(expanded, tracked):
            return False
    return True


def collapse_brace_ws(s):
    """Drop whitespace that sits INSIDE a {…} group so a spaced brace list (`{a.sh, b.sh}`) is a
    single path token. Whitespace outside braces (a real token boundary) is untouched."""
    out, depth = [], 0
    for ch in s:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            out.append(ch)
        elif ch.isspace() and depth > 0:
            continue
        else:
            out.append(ch)
    return "".join(out)


FENCE_RE = re.compile(r"^\s*(```|~~~)")


def logical_lines(text):
    """Yield (start_line_no, logical_text). Outside fenced code blocks, physical lines are joined
    while an inline-code span (odd count of single backticks) or a {…} brace group stays open, so a
    citation that soft-wraps across a newline is tokenized whole (the line number is where it began).
    FENCED (``` / ~~~) blocks are SKIPPED entirely (F3, D-196): their content is illustrative sample
    text (example paths, shell transcripts), not a load-bearing citation, so enforcing paths inside a
    code fence is an over-rejection vector. The fence markers and their content yield nothing."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    in_fence = False
    while i < n:
        if FENCE_RE.match(lines[i]):
            in_fence = not in_fence
            i += 1
            continue  # fence marker carries no citation
        if in_fence:
            i += 1
            continue  # fenced content is illustrative, not enforced
        start = i
        buf = lines[i]
        # join continuation lines while an inline-code span or a brace group is still open
        while ((buf.count("`") % 2 == 1) or (buf.count("{") > buf.count("}"))) and i + 1 < n \
                and not FENCE_RE.match(lines[i + 1]):
            i += 1
            buf += " " + lines[i]
        yield start + 1, buf
        i += 1


def extract_candidates(line):
    """Yield (tok, in_backtick) for every repo-root-anchored path token in a logical line."""
    line = collapse_brace_ws(line)
    spans = []
    for m in BACKTICK_RE.finditer(line):
        inner = m.group(1)
        for tm in TOKEN_RE.finditer(inner):
            yield normalize_token(tm.group(0)), True
        spans.append((m.start(), m.end()))

    def in_span(pos):
        return any(s <= pos < e for s, e in spans)

    for tm in TOKEN_RE.finditer(line):
        if in_span(tm.start()):
            continue
        yield normalize_token(tm.group(0)), False


def scan(sources, tracked):
    """sources: iterable of (display_path, text). Returns list of (file, line_no, tok)."""
    violations = []
    for disp, text in sources:
        for ln, line in logical_lines(text):
            for tok, in_backtick in extract_candidates(line):
                if not tok:
                    continue
                if is_excluded(tok):
                    continue
                if not has_extension(tok, code_doc_only=not in_backtick):
                    continue  # directory-only ref or bare non-code/doc ext -> not enforced
                if not citation_resolves(tok, tracked):
                    violations.append((disp, ln, tok))
    return violations


def main(argv):
    tracked = git_tracked_set()
    if len(argv) > 1:
        sources = list(read_disk_files(argv[1:]))
        mode = "explicit files"
    else:
        sources = list(read_committed_md())
        mode = "committed evidence md (git show HEAD:…)"
    violations = scan(sources, tracked)
    print("=== cited-path-is-tracked scan (%d source(s); %s; %d tracked HEAD blobs) ==="
          % (len(sources), mode, len(tracked)))
    if violations:
        for disp, ln, tok in violations:
            sys.stderr.write("UNRESOLVED  %s:%d  cites '%s' (not tracked at HEAD)\n" % (disp, ln, tok))
        sys.stderr.write("FAIL: %d unresolved citation(s). Fix the cited path to a git-tracked "
                         "path at HEAD, or (for a genuine non-repo path) use an absolute/`../` "
                         "form that is structurally excluded.\n" % len(violations))
        return 1
    print("PASS: every enforced citation resolves to a tracked HEAD blob.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
