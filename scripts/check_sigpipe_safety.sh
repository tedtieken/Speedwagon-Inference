#!/usr/bin/env bash
# check_sigpipe_safety.sh — mechanical SIGPIPE-safety scanner for the gate/harness shell
# scripts. Enforces the issue-5 / issue-6 ratified capture-then-herestring discipline so the
# `pipefail + short-circuit consumer` class cannot regress back into a gate. (todo-2-14b.)
#
# ── THE HAZARD (issue-5 / issue-6) ────────────────────────────────────────────────────────
#   Under `set -o pipefail`, a producer piped into a *short-circuiting* consumer
#   (`grep -q|-m|-l|-L`, `head`) can be SIGPIPE-killed when the consumer exits early; pipefail
#   then surfaces the producer's 128+13 = 141 as the WHOLE PIPELINE's exit status. Consumed as
#   a verdict this yields a false-RED (`producer | grep -q P || fail`) or — strictly worse — a
#   false-GREEN (`producer | grep -q P && fail`, where the 141 makes `&& fail` NOT fire and a
#   real failure is MASKED; issue-6 found exactly this hiding a live zmq_ leak in the
#   ZeroMQ-purity gate).
#
# ── THE FIX (ratified, issue-5) ───────────────────────────────────────────────────────────
#   Capture-then-herestring: `grep -q P <<<"$var"` (or `<<<"$(producer)"`). No producer runs
#   under a pipe, so nothing can be SIGPIPE'd and pipefail is moot for that assertion. This
#   scanner exists to keep new gate code from re-introducing the piped form.
#
# ── SUPPRESSION ───────────────────────────────────────────────────────────────────────────
#   An audited-safe site may carry `# sigpipe-safe: <reason>` EITHER on the risky line itself
#   OR on the physical line immediately above it. The <reason> is REQUIRED — a bare marker
#   does not suppress (fail-closed: an un-reasoned exemption is not an audit).
#
# ── DETECTION RULE (see D-193 (mechanical SIGPIPE-safety scanner) / D-194 (honest bound)) ───
#   In a script that enables `pipefail`, a physical line is RISKY when — after removing
#   $(...) / `...` command-substitution spans (captured output; the pipeline rc is DISCARDED
#   in the ordinary `x=$(...)` / interpolation case), quoted strings, and trailing comments —
#   it contains a single shell pipe `|` (NOT `||`) feeding a short-circuit consumer:
#     * grep carrying a silent/short-circuit flag — a short cluster containing q/m/l/L
#       (e.g. -q, -qv, -qE, -m1, -m 1, -l, -L), or the long forms --quiet/--silent/
#       --max-count/--files-with-matches/--files-without-match
#     * head
#   NOT risky: grep -c/-v/-o/-F/-E (they read to EOF, never SIGPIPE the producer), and a
#   grep/head INSIDE $(...) whose captured output is used only as a STRING (the pipeline rc is
#   discarded, so a 141 cannot become a verdict).
#
# ── HONEST BOUND: rc-CHECKED command-subs (do NOT read "$(...) is flatly safe") ─────────────
#   The "$(...) is safe" premise holds ONLY while the command-sub's exit status is not used as
#   a verdict. It is FALSE when the pipeline rc is CONSUMED — `x=$(producer | grep -q P) || fail`,
#   `if out=$(producer | head -1); then` — where pipefail surfaces the producer's 141 as the
#   assignment's rc (reproduced: `x=$(yes M | grep -q M)` → rc=141). This scanner DOES flag the
#   common assignment-verdict forms: a `VAR=$(… | short-circuit-consumer …)` command-sub whose
#   rc is checked as an `if`/`while`/`until`/`elif` condition, or short-circuited with `||`/`&&`
#   on the same line. STILL a documented detection bound (annotate an audited site if you write
#   one): an rc-checked command-sub reached by some OTHER path — a bare `set -e` plain assignment,
#   or a command-sub nested inside a `[ ]`/`[[ ]]`/`(( ))` test — plus early-exit `awk`/`sed q`
#   and grep long-flag spellings not listed above. The tool does NOT claim to catch every SIGPIPE
#   form (you cannot, in mawk); it states what it does not.
#
# ── SCOPE (justified) ─────────────────────────────────────────────────────────────────────
#   The bash gate/harness drivers only: scripts/*.sh, scripts/oracle*/*.sh (depth<=2), and
#   tests/integration/*.sh (depth 1). Python is excluded — the hazard is a bash-pipeline
#   phenomenon. tests/integration/fixtures/ (the scanner's OWN self-test fixtures, which PLANT
#   risky lines on purpose) is excluded by the non-recursive tests/integration glob. Only
#   pipefail-enabled files are FLAGGED (the hazard requires pipefail); a scanned file without
#   pipefail is reported as skipped, never silently dropped.
#
# ── USAGE ─────────────────────────────────────────────────────────────────────────────────
#   check_sigpipe_safety.sh            # scan the default in-scope set (the ci.sh stage)
#   check_sigpipe_safety.sh FILE...    # scan explicit files (used by the self-test fixtures)
#
# Exit: 0 = no un-annotated risky site; 1 = at least one (file:line + the construct printed).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [ "$#" -gt 0 ]; then
    FILES=("$@")
else
    mapfile -t FILES < <(
        {
            find scripts -maxdepth 2 -name '*.sh' -type f
            find tests/integration -maxdepth 1 -name '*.sh' -type f
        } | sort
    )
fi

# The per-file detector. Emits, on stdout:
#   HIT<TAB>file<TAB>line<TAB>consumer<TAB>trimmed-source   (an un-annotated risky site)
#   SUPP<TAB>file<TAB>line<TAB>consumer                      (a risky site suppressed by a marker)
# Exit status is ignored; the caller counts HIT lines.
AWK_DETECT='
function strip(c,   prev) {
    # remove $(...) command-substitution spans, innermost-out (captured output: rc discarded
    # in the ordinary case; the rc-CHECKED assignment-verdict form is caught separately by
    # cmdsub_verdict() below — see the HONEST BOUND note in the header)
    do { prev = c; gsub(/\$\([^()]*\)/, "", c) } while (c != prev)
    gsub(/`[^`]*`/, "", c)                 # backtick command substitution
    gsub(DQ, "", c)                        # double-quoted spans
    gsub(SQ, "", c)                        # single-quoted spans
    sub(/([ \t]|^)#.*$/, "", c)            # trailing / whole-line comment
    return c
}
function consumer(c,   n, seg, i, s) {
    gsub(/\|\|/, C1, c)                    # protect logical OR  ||
    gsub(/&&/,   C2, c)                    # protect logical AND &&
    gsub(/\|/,   C3, c)                    # remaining = real shell pipes
    n = split(c, seg, C3)
    for (i = 2; i <= n; i++) {             # seg[1] is the first producer; consumers follow
        s = seg[i]
        sub(/^[ \t]*&?[ \t]*/, "", s)      # drop leading ws and a |& ampersand
        if (s ~ /^grep([ \t]|$)/) {
            if (s ~ /(^|[ \t])-[A-Za-z0-9]*[qmlL][A-Za-z0-9]*([ \t]|$)/) return "grep -q/-m/-l/-L"
            if (s ~ /--(quiet|silent|max-count|files-with-matches|files-without-match)/) return "grep (long silent/max flag)"
        } else if (s ~ /^head([ \t]|$)/) {
            return "head"
        }
    }
    return ""
}
function cmdsub_verdict(raw,   line, c, prev, span, inner, found) {
    # HONEST-BOUND detector (see header): flag a command-substitution whose pipeline ends in a
    # short-circuit consumer WHEN its rc is consumed as a verdict — i.e. the whole RHS of an
    # assignment that is rc-checked (`VAR=$(…|grep -q) || fail` / `&& …`, or as an
    # if/while/until/elif condition). A plain `x=$(…|head)` (rc discarded) is NOT flagged.
    line = raw
    gsub(DQ, "", line); gsub(SQ, "", line)          # drop quoted spans (a piped | inside a quote is literal)
    sub(/([ \t]|^)#.*$/, "", line)                  # drop trailing/whole-line comment
    found = 0; c = line
    # innermost-out: replace each $(...) span with SENT (risky inner) or NOSENT (benign inner)
    do {
        prev = c
        while (match(c, /\$\([^()]*\)/)) {
            span = substr(c, RSTART, RLENGTH)
            inner = substr(span, 3, RLENGTH - 3)    # strip leading "$(" and trailing ")"
            if (consumer(inner) != "") { c = substr(c, 1, RSTART-1) SENT substr(c, RSTART+RLENGTH); found = 1 }
            else                       { c = substr(c, 1, RSTART-1) NOSENT substr(c, RSTART+RLENGTH) }
        }
    } while (c != prev)
    if (!found) return ""
    # rc-checked context: a risky command-sub assignment used as a verdict
    if (c ~ ("[A-Za-z_][A-Za-z0-9_]*=" SENT "[ \t]*(\\|\\||&&)")) return "rc-checked $(...) verdict"
    if (c ~ /^[ \t]*(if|elif|while|until)[ \t]/ && c ~ ("=" SENT)) return "rc-checked $(...) verdict"
    return ""
}
BEGIN {
    SQ = sprintf("%c[^%c]*%c", 39, 39, 39)          # regex: '\''...'\''  (single-quoted span)
    DQ = "\"[^\"]*\""                                # regex: "..."        (double-quoted span)
    C1 = sprintf("%c", 1); C2 = sprintf("%c", 2); C3 = sprintf("%c", 3)
    SENT = sprintf("%c", 5); NOSENT = sprintf("%c", 6)  # cmdsub-span placeholders (no parens/pipes)
    MARK = "#[ \t]*sigpipe-safe:[ \t]*[^ \t]"        # marker WITH a non-empty reason
}
{ raw[NR] = $0; cons = consumer(strip($0)); if (cons == "") cons = cmdsub_verdict($0); if (cons != "") rl[NR] = cons }
END {
    for (ln = 1; ln <= NR; ln++) {
        if (!(ln in rl)) continue
        supp = 0
        if (raw[ln] ~ MARK) supp = 1
        if (ln > 1 && raw[ln-1] ~ ("^[ \t]*" MARK)) supp = 1
        t = raw[ln]; sub(/^[ \t]+/, "", t)
        if (supp) { printf "SUPP\t%s\t%d\t%s\n", F, ln, rl[ln] }
        else      { printf "HIT\t%s\t%d\t%s\t%s\n", F, ln, rl[ln], t }
    }
}
'

echo "=== SIGPIPE-safety scan (${#FILES[@]} candidate files) ==="
scanned=0 skipped=0 hits=0 supp=0
for f in "${FILES[@]}"; do
    [ -f "$f" ] || continue
    # Only pipefail-enabled files carry the hazard (a bare `| grep -q` without pipefail just
    # yields grep's own rc). Report non-pipefail files as skipped rather than dropping them.
    if ! grep -Eq 'set[^#]*pipefail' "$f"; then
        skipped=$((skipped + 1))
        continue
    fi
    scanned=$((scanned + 1))
    out="$(awk -v F="$f" "${AWK_DETECT}" "$f")"
    [ -n "${out}" ] || continue
    while IFS=$'\t' read -r kind file line cons text; do
        case "${kind}" in
        HIT)
            hits=$((hits + 1))
            printf 'RISKY  %s:%s  [%s fed by a pipe under pipefail]\n         %s\n' \
                "${file}" "${line}" "${cons}" "${text}" >&2
            ;;
        SUPP) supp=$((supp + 1)) ;;
        esac
    done <<<"${out}"
done

echo "scanned ${scanned} pipefail script(s); ${skipped} non-pipefail skipped; ${supp} site(s) suppressed via '# sigpipe-safe:'; ${hits} un-annotated risky site(s)"
if [ "${hits}" -gt 0 ]; then
    echo "FAIL: ${hits} un-annotated SIGPIPE-hazard site(s). Fix each with the ratified herestring" >&2
    echo "      (grep -q PAT <<<\"\$var\"), or annotate an audited-safe site with '# sigpipe-safe: <reason>'." >&2
    exit 1
fi
echo "PASS: no un-annotated SIGPIPE-hazard pipe sites."
exit 0
