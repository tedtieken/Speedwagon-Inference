#!/usr/bin/env bash
# scripts/ff_f3_gate.sh — the stage-5b F3 loader-neutrality decision state machine, FACTORED OUT of
# scripts/ci.sh so its ONE-shared-retry-budget property is UNIT-TESTABLE (scripts/ff_f3_selftest.sh)
# without running the whole gate. SOURCE this; it defines functions only, it runs nothing on its own.
#
# WHY (todo-2-25 gap-fix-1 F1). The pre-fix stage-5b had TWO INDEPENDENT retries — a truncation branch
# AND a mismatch branch, each granting its OWN unconditional re-run. So a truncated attempt-1 followed
# by a FULL-LENGTH mismatch on attempt-2 fell through the (now-satisfied) truncation branch INTO the
# mismatch branch, which granted a THIRD attempt; a real loader-neutrality divergence then healed
# through and reported a "witnessed flake". A truncation BOUGHT a mismatch a second life — a genuine
# gate-WEAKENING in the row whose whole job was to not weaken the gate (combiner-reproduced: 3 attempts,
# a divergence heals through). Fixed to exactly ONE re-run total.
#
# STATE MACHINE — exactly ONE shared retry budget:
#
#   attempt-1 = gen_f3
#   if attempt-1 is CLEAN (both legs emit F3_N tokens AND ON==OFF):        PASS — no retry
#   else attempt-1 is SUSPECT (truncated OR full-length mismatch):
#        classify attempt-1: TRUNCATED (a short capture — the ON/OFF compare is meaningless, so a
#          truncated attempt is NEVER called a mismatch) else MISMATCH (full-length, ON!=OFF)
#        DECIDING re-run = gen_f3            # the one and ONLY retry, ever — no third attempt
#        if deciding is TRUNCATED:                                         FAIL  (TRUNCATED-UNDER-LOAD)
#        if deciding is a FULL-LENGTH MISMATCH:                            FAIL  (recurrence / hard-fail)
#        else deciding is CLEAN:
#             attempt-1 was MISMATCH  -> single mismatch-then-heal:        PASS  (WITNESSED FLAKE — sanctioned)
#             attempt-1 was TRUNCATED -> truncated-then-healthy:          PASS  (contention artifact)
#
# INVARIANT: a truncation NEVER grants a mismatch an extra attempt. ANY full-length flag-on/flag-off
# mismatch surviving the single deciding retry is a HARD FAIL — the byte-identity canary is never
# loosened, and the "hard fail on recurrence" plan rule holds with a truncation in the sequence.
#
# CALLER CONTRACT — before calling ff_f3_decide, define:
#   gen_f3            -> a function that populates F3_ON and F3_OFF (one capture pair per call)
#   F3_N             -> the expected per-leg token count (a short capture is TRUNCATED-UNDER-LOAD)
#   f3_witness <lbl>  -> emit a witness for label <lbl> (ci.sh: rich, w/ loadavg + byte counts)
#   f3_note <msg>     -> a stderr progress line
#   f3_fail <msg>     -> the fatal handler (ci.sh: `fail`, which exits; the selftest: a recording stub
#                        that must NOT exit — ff_f3_decide `return 1`s after calling it either way)
# On a MISMATCH attempt-1 the first mismatch is preserved in F3_ON_1 / F3_OFF_1 for the witness.

# grep -oE has no short-circuit flag and feeds wc (reads to EOF): sigpipe-safe, herestring input.
f3_ntok() { grep -oE 'tok[0-9]{3}' <<<"${1:-}" | wc -l; }
f3_truncated() { [ "$(f3_ntok "${F3_ON}")" -ne "${F3_N}" ] || [ "$(f3_ntok "${F3_OFF}")" -ne "${F3_N}" ]; }
f3_mismatch()  { [ "${F3_ON}" != "${F3_OFF}" ]; }

ff_f3_decide() {
    gen_f3                                        # attempt-1
    if ! f3_truncated && ! f3_mismatch; then
        return 0                                  # clean on the first try -> PASS (no retry)
    fi
    # attempt-1 is SUSPECT -> spend the ONE (and only) deciding re-run.
    local a1
    if f3_truncated; then
        a1="TRUNCATED"; f3_witness "TRUNCATED-UNDER-LOAD attempt-1"
    else
        a1="MISMATCH";  f3_witness "MISMATCH attempt-1 (first mismatch kept as evidence)"
        F3_ON_1="${F3_ON}"; F3_OFF_1="${F3_OFF}"
    fi
    gen_f3                                         # THE deciding attempt — the one and only retry
    if f3_truncated; then                          # deciding truncated -> not a neutrality verdict
        f3_witness "TRUNCATED-UNDER-LOAD deciding attempt"
        f3_fail "stage-5b F3: the deciding (single) retry capture is TRUNCATED-UNDER-LOAD (attempt-1 ${a1}; witness above), NOT a loader-neutrality verdict"
        return 1
    fi
    if f3_mismatch; then                           # any full-length mismatch here HARD-FAILS (no third attempt)
        f3_witness "MISMATCH deciding attempt — HARD FAIL (recurrence / no-third-attempt rule)"
        f3_fail "stage-5b F3: full-length flag-on vs flag-off mismatch on the deciding attempt (attempt-1 ${a1}; loader-neutrality canary — a truncation NEVER buys a mismatch a second life;${F3_ON_1:+ first mismatch ON=${F3_ON_1} OFF=${F3_OFF_1};} deciding ON=${F3_ON} OFF=${F3_OFF})"
        return 1
    fi
    # deciding attempt is CLEAN (both legs F3_N tokens AND ON==OFF).
    if [ "${a1}" = "MISMATCH" ]; then
        f3_note "stage-5b F3: attempt-1 mismatch did NOT recur on the ONE deciding retry — WITNESSED FLAKE (first mismatch recorded above), not a break"
    else
        f3_note "stage-5b F3: attempt-1 TRUNCATED-UNDER-LOAD, deciding retry full-length AND byte-identical — contention artifact, not a break"
    fi
    return 0
}
