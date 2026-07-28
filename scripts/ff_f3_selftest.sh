#!/usr/bin/env bash
# scripts/ff_f3_selftest.sh — PN-6 selftest for the stage-5b F3 state machine (scripts/ff_f3_gate.sh).
# A gate whose OWN retry machinery is the subject of a flaking-row must prove its failure modes: this
# drives ff_f3_decide with a MOCK gen_f3 that replays a scripted (ON,OFF) sequence and asserts the
# verdict AND the number of attempts consumed for each case. Exits 0 iff every case behaves; nonzero +
# a NAMED line on the first failure. Run standalone or from the gate (todo-2-25 gap-fix-1 F1).
#
# THE regression (case 5): truncated -> full-length mismatch -> healthy. Pre-fix this PASSED as a
# "witnessed flake" after 3 attempts (a truncation bought the mismatch a second life). It must now FAIL
# after exactly 2 attempts — the healthy third capture is NEVER consumed (no third attempt, ever).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HERE}/ff_f3_gate.sh"

selftest_fail() { echo "ff_f3_selftest FAIL: $*" >&2; exit 1; }

# --- the mock gen_f3: pops "ON|OFF" pairs from FSEQ, counting attempts ------------------------------
F3_N=8
TOK8="tok001 tok002 tok003 tok004 tok005 tok006 tok007 tok008"    # full-length, canonical
TOK8B="tok001 tok002 tok003 tok004 tok005 tok006 tok007 tok009"   # full-length, DIFFERS (mismatch)
TOK3="tok001 tok002 tok003"                                       # short -> TRUNCATED-UNDER-LOAD

FSEQ=(); FIDX=0; ATTEMPTS=0
gen_f3() {
    ATTEMPTS=$((ATTEMPTS+1))
    local pair="${FSEQ[$FIDX]:-}"
    FIDX=$((FIDX+1))
    F3_ON="${pair%%|*}"; F3_OFF="${pair#*|}"
}
# quiet caller hooks; f3_fail RECORDS (must NOT exit — ff_f3_decide returns after it).
F3_FAILED=0; F3_FAIL_MSG=""
f3_witness() { :; }
f3_note() { :; }
f3_fail() { F3_FAILED=1; F3_FAIL_MSG="$*"; }

# run_case <name> <expect-verdict PASS|FAIL> <expect-attempts> <pair...>
run_case() {
    local name="$1" want="$2" want_att="$3"; shift 3
    FSEQ=("$@"); FIDX=0; ATTEMPTS=0; F3_FAILED=0; F3_FAIL_MSG=""; F3_ON_1=""; F3_OFF_1=""
    ff_f3_decide || true
    local got; [ "${F3_FAILED}" -eq 0 ] && got="PASS" || got="FAIL"
    [ "${got}" = "${want}" ] || selftest_fail "${name}: verdict ${got}, expected ${want} (fail-msg: ${F3_FAIL_MSG})"
    [ "${ATTEMPTS}" -eq "${want_att}" ] || selftest_fail "${name}: consumed ${ATTEMPTS} attempts, expected ${want_att} (verdict ${got})"
    # a passing case must never have left the third (or later) capture un-consumed AND still passed by luck:
    [ "${FIDX}" -eq "${ATTEMPTS}" ] || selftest_fail "${name}: FIDX/ATTEMPTS desync (${FIDX}/${ATTEMPTS})"
}

# 1. clean on the first try -> PASS, exactly 1 attempt (no retry spent).
run_case "clean-first-try" PASS 1 "${TOK8}|${TOK8}"

# 2. truncated -> healthy -> PASS (contention artifact), 2 attempts.
run_case "truncated-then-healthy" PASS 2 "${TOK3}|${TOK3}" "${TOK8}|${TOK8}"

# 3. mismatch -> heal -> PASS (single mismatch-then-heal is the SANCTIONED witnessed-flake), 2 attempts.
run_case "mismatch-then-heal" PASS 2 "${TOK8}|${TOK8B}" "${TOK8}|${TOK8}"

# 4. mismatch -> recur -> FAIL (hard-fail on recurrence), 2 attempts.
run_case "mismatch-then-recur" FAIL 2 "${TOK8}|${TOK8B}" "${TOK8}|${TOK8B}"

# 5. THE REGRESSION: truncated -> full-length mismatch -> healthy. MUST FAIL at exactly 2 attempts;
#    the healthy third capture is NEVER consumed. (Pre-fix: PASS after 3 attempts — the gate-weakening.)
run_case "truncated-then-mismatch-then-healthy(REGRESSION)" FAIL 2 \
    "${TOK3}|${TOK3}" "${TOK8}|${TOK8B}" "${TOK8}|${TOK8}"

# 6. truncated -> truncated -> FAIL (TRUNCATED-UNDER-LOAD on the deciding attempt), 2 attempts.
run_case "truncated-then-truncated" FAIL 2 "${TOK3}|${TOK3}" "${TOK3}|${TOK3}"

# 7. mismatch -> truncated deciding -> FAIL (the deciding capture is truncated, not a neutrality verdict).
run_case "mismatch-then-truncated" FAIL 2 "${TOK8}|${TOK8B}" "${TOK3}|${TOK3}"

echo "ff_f3_selftest OK — ONE shared retry budget: clean/truncated-heal/mismatch-heal PASS; recur/truncated-under-load/truncated-mismatch-healthy FAIL at exactly 2 attempts (no third attempt, ever)"
