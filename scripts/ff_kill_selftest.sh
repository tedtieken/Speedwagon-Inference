#!/usr/bin/env bash
# scripts/ff_kill_selftest.sh — PN-6 selftest for scripts/ff_kill.sh: a guard with no proven
# failure mode is unproven. Proves BOTH directions of ff_safe_kill's self-match guard plus that a
# non-self kill actually fires, plus ff_ipc_dir. Exits 0 iff every case behaves; nonzero + a NAMED
# line on the first failure. Run standalone or from the gate (todo-2-25).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HERE}/ff_kill.sh"

fail() { echo "ff_kill_selftest FAIL: $*" >&2; exit 1; }

# 1. FORCED-FAIL NEGATIVE: a pattern that IS in this shell's own cmdline must be REFUSED (rc 2).
#    "ff_kill_selftest" is guaranteed present in /proc/$$/cmdline (this very script's path).
if ff_safe_kill "ff_kill_selftest" 2>/dev/null; then
    fail "self-match guard did NOT refuse a pattern present in this shell's cmdline (rc 0)"
fi
ff_safe_kill "ff_kill_selftest" 2>/dev/null; rc=$?
[ "${rc}" -eq 2 ] || fail "self-match refusal returned rc=${rc}, expected 2"

# 1b. METACHAR BYPASS (gap-fix-1 F3): a pattern with regex metacharacters that WOULD regex-match this
#     shell's cmdline must be REFUSED — the pre-fix literal-substring check ACCEPTED it (a self-SIGKILL
#     bypass, since pkill -f then regex-matches this very shell). "ff.kill.selftest" (dots) regex-matches
#     "ff_kill_selftest" in /proc/$$/cmdline but is NOT a literal substring of it.
ff_safe_kill "ff.kill.selftest" 2>/dev/null; rc=$?
[ "${rc}" -eq 2 ] || fail "metachar self-match NOT refused: 'ff.kill.selftest' regex-matches this shell yet rc=${rc} (expected 2) — pre-fix literal bypass"

# 1c. BRACKET FALSE-REFUSAL (gap-fix-1 F3): a bracket pattern whose ERE would NOT match must be
#     ACCEPTED — the pre-fix literal check REFUSED it because the token appears verbatim in cmdline. We
#     run the guard inside a subshell whose OWN cmdline literally contains "[q]uux" (in the -c script
#     text): the ERE "[q]uux" matches "quux" (absent), so the guard must ACCEPT (rc 0). pkill then
#     matches nothing.
bash -c 'source "$1"; ff_safe_kill "[q]uux"' _ "${HERE}/ff_kill.sh" 2>/dev/null; rc=$?
[ "${rc}" -eq 0 ] || fail "bracket pattern falsely refused: ERE '[q]uux' does not match self yet rc=${rc} (expected 0) — pre-fix literal false-refusal"

# 2. POSITIVE: a pattern NOT in this shell's cmdline is accepted (rc 0) and actually KILLS a match.
UNIQ="ff-kill-selftest-victim-$$-${RANDOM}"
setsid bash -c "exec -a '${UNIQ}' sleep 300" &
disown 2>/dev/null || true   # keep bash's job-control "Killed" notice out of the transcript
sleep 0.4
pgrep -f "${UNIQ}" >/dev/null || fail "could not spawn the victim process for the positive case"
ff_safe_kill "${UNIQ}"; rc=$?
[ "${rc}" -eq 0 ] || fail "non-self kill returned rc=${rc}, expected 0"
sleep 0.4
if pgrep -f "${UNIQ}" >/dev/null; then
    pkill -9 -f "${UNIQ}" 2>/dev/null || true
    fail "ff_safe_kill did NOT kill a legitimately-matching process"
fi

# 3. ff_ipc_dir creates a missing ipc parent dir.
TMPD="$(mktemp -d)"; trap 'rm -rf "${TMPD}"' EXIT
ff_ipc_dir "${TMPD}/ff/ns" || fail "ff_ipc_dir returned nonzero"
[ -d "${TMPD}/ff/ns" ] || fail "ff_ipc_dir did not create the parent dir"

echo "ff_kill_selftest OK — regex self-match refuses (rc2) + metachar-bypass refused + bracket-false-refusal accepted + accepts+kills non-self (rc0) + ff_ipc_dir mkdir"
