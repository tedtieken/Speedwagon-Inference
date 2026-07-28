#!/usr/bin/env bash
# ci.sh — Speedwagon v0 local CI (there is no CI service in this environment).
#
# Runs from the repo root, fail-fast, one PASS:/FAIL: line per stage, non-zero exit on
# any failure. Both flag states are built EVERY run, so test-plan §5.2.2 (toggling the
# flag doesn't break the build; the off build never links the FF messaging lib) is
# continuously enforced. See _sahltt/IMPLEMENTATION_DECISIONS.md D-007 (CI shape),
# D-008 (compiler-cache handling), D-046 (Ninja + widened sweeps + live-vs-mirror).
#
# Co-existence law: never touches /path/to/llama.cpp; CCACHE_DIR is forced to a repo-local,
# gitignored dir for THIS process tree only (the user-level cache is never shared).
#
# Knobs (for the failure-path spot check in the test plan):
#   FF_EXPECT_PIN=<sha>   override the expected pin to force the pin stage to fail.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

FORK_DIR="cpp/ff_llama.cpp"
PIN="${FF_EXPECT_PIN:-152d337fadb93c2a099653c4072d5512c92c5bfd}"
PATCH_MIRROR="cpp/fork-patches/ff-fork.patch"
HEAD_SHORT="$(git -C "${FORK_DIR}" rev-parse --short HEAD 2>/dev/null || echo UNKNOWN)"
BUILD_OFF="${FORK_DIR}/build-ff-off"
BUILD_ON="${FORK_DIR}/build-ff-on"
ART_DIR="${REPO_ROOT}/.ff42-artifacts"
PORTABLE_CACHE="${REPO_ROOT}/cmake/portable-x86-64-v2.cmake"
ISA_CHECK="${REPO_ROOT}/scripts/check_x86_64_v2.sh"
JOBS="${FF_JOBS:-$(nproc)}"

export CCACHE_DIR="${REPO_ROOT}/.ccache"
mkdir -p "${CCACHE_DIR}"

# todo-2-25 (lesson-5 noise): the harness presets VIRTUAL_ENV=/home/user/venv, which does not match
# the project's uv `.venv`; every `uv run` then prints a "does not match … will be ignored" warning
# that pollutes the whole stage-6 transcript (and any driver log) and can trip multiline greps.
# Unset it for THIS process tree only (process-local — the co-existence law is intact; uv resolves
# the project env identically without it, verified `env -u VIRTUAL_ENV`).
unset VIRTUAL_ENV

# openssl absent in-container; llama-cli builds with LLAMA_OPENSSL=OFF. Ninja +
# ccache launcher for fast incremental relinks (D-046 (Ninja generator)). The
# release-owned initial cache pins x86-64-v2 and disables every post-v2 ggml
# target flag; -march alone is insufficient because ggml adds target-local -m*.
[ -f "${PORTABLE_CACHE}" ] || { echo "FAIL: portable cache missing: ${PORTABLE_CACHE}" >&2; exit 1; }
[ -x "${ISA_CHECK}" ] || { echo "FAIL: ISA checker missing/not executable: ${ISA_CHECK}" >&2; exit 1; }
CMAKE_COMMON=(-G Ninja -C "${PORTABLE_CACHE}" -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
             -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache)

pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
SKIPS=0
skip() { echo "SKIP: $*"; SKIPS=$((SKIPS+1)); }   # visible + counted, NEVER a pass (lesson-26)

# gap-fix-1 F1: the stage-5b F3 loader-neutrality state machine lives in its own sourceable helper so
# its ONE-shared-retry-budget property is unit-testable (stage-1e / ff_f3_selftest.sh) without running
# the gate. Functions only; runs nothing at source time.
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/ff_f3_gate.sh"

# Sweep helper: fail if $2 (a grep -E pattern) appears in nm/nm -D over every
# bin/ binary, every .so, AND every static archive / CMake object under $1. $3 = human label.
#
# GPT M3 (rename-ff gap-fix): the bin/ + *.so passes only catch a marker symbol that reaches
# a LINKED executable/shared object. A flag-off configure that accidentally COMPILES an ff::
# object (or archives it into a lib*.a) but never links it into the two probed executables would
# false-green. The .o/.a pass below closes that gap — nm reads object files and archive members
# directly (an archive prints every member's symbols), the same archive-member scanning precedent
# the 2-43f-era check_x86_64_v2.sh established with `ar t`. An object-confined ff symbol now REDs.
sweep_absent() {
    local root="$1" pat="$2" label="$3" hits=0
    while IFS= read -r f; do
        # sigpipe-safe: herestring, no producer to SIGPIPE (issue-6). Capturing nm's
        # (large) output first means grep -q's early exit can't SIGPIPE nm and, under
        # pipefail, surface that 141 as `if`-false — which would MASK a real leaked sym.
        local nmout; nmout="$(nm "$f" 2>/dev/null)"
        if grep -qE "$pat" <<<"$nmout"; then echo "  $label sym in $f" >&2; hits=1; fi
    done < <(find "${root}/bin" -type f 2>/dev/null)
    while IFS= read -r f; do
        local nmout; nmout="$(nm -D "$f" 2>/dev/null)"   # sigpipe-safe: herestring (issue-6)
        if grep -qE "$pat" <<<"$nmout"; then echo "  $label sym in $f" >&2; hits=1; fi
    done < <(find "${root}" -name "*.so*" -type f 2>/dev/null)
    # Object files (incl. CMakeFiles/*.dir/*.o) + static archives: nm reads both; an archive
    # prints symbols per member, so an ff object confined to a lib*.a it never links out of is caught.
    while IFS= read -r f; do
        local nmout; nmout="$(nm "$f" 2>/dev/null)"   # sigpipe-safe: herestring (issue-6)
        if grep -qE "$pat" <<<"$nmout"; then echo "  $label sym in $f" >&2; hits=1; fi
    done < <(find "${root}" \( -name "*.o" -o -name "*.a" \) -type f 2>/dev/null)
    return $hits
}

# todo-2-43f gap-fix: scrub any cached tools/ui provisioning state from a REUSED build dir before
# configure. The llama-ui-assets target regenerates ui.cpp/ui.h every build, and the fork's
# ui-assets.cmake determinism guard — D-332 (todo-2-43f gap-fix flags-OFF empty table) — already
# ignores a stale/present dist with the UI flags
# OFF, but a reused build dir can still physically carry an extracted dist/, dist.tar.gz(.sha256), a
# .ui-stamp, and a 72-asset ui.h/ui.cpp from an earlier UI-ON build. Purge them here too so the
# maintained incremental release path can never resurrect an embedded-asset ui.h (belt-and-suspenders
# with the fork guard: neither the fork edit nor this scrub alone should be trusted to hold).
purge_ui_cache() {
    local ui="$1/tools/ui"
    [ -d "${ui}" ] || return 0
    rm -rf "${ui}/dist" "${ui}/dist.tar.gz" "${ui}/dist.tar.gz.sha256" "${ui}/.ui-stamp" "${ui}/ui.h" "${ui}/ui.cpp"
}

echo "=== Speedwagon CI (repo=${REPO_ROOT}, jobs=${JOBS}, ccache=${CCACHE_DIR}) ==="

# --- Stage 1: fork checkout + pin + mirror discipline (lesson-4) -------------
GOT="$(git -C "${FORK_DIR}" rev-parse b9867^{commit} 2>/dev/null || true)"
[ -n "${GOT}" ] || fail "stage-1 pin: fork not present / tag b9867 unknown (run scripts/checkout_fork.sh)"
[ "${GOT}" = "${PIN}" ] || fail "stage-1 pin: b9867 resolves to ${GOT}, expected ${PIN}"
MB="$(git -C "${FORK_DIR}" merge-base HEAD b9867 2>/dev/null || true)"
[ "${MB}" = "152d337fadb93c2a099653c4072d5512c92c5bfd" ] || fail "stage-1 pin: ff/v0 not rooted on the pin (merge-base=${MB})"
# fork worktree must be clean and the tracked mirror byte-equal to the live diff.
[ -z "$(git -C "${FORK_DIR}" status --porcelain)" ] || fail "stage-1 mirror: fork worktree is dirty (commit + export_fork_patch.sh)"
git -C "${FORK_DIR}" diff "${PIN}...HEAD" | diff - "${PATCH_MIRROR}" >/dev/null \
    || fail "stage-1 mirror: ${PATCH_MIRROR} is stale vs the live fork diff (run export_fork_patch.sh)"
pass "stage-1 pin+mirror — b9867=${PIN}, fork clean, mirror byte-equal to live (HEAD ${HEAD_SHORT})"

# --- Stage 1b: SIGPIPE-safety static scan — D-193 (mechanical SIGPIPE-safety scanner) ----
# (issue-5/6; todo-2-14b)
# Mechanical architectural-invariant gate: no gate/harness shell script may feed a producer
# into a short-circuit consumer (grep -q/-m/-l/-L, head) under pipefail without either the
# ratified capture-then-herestring fix or an audited `# sigpipe-safe: <reason>`. Keeps the
# issue-5 false-RED / issue-6 false-GREEN (a masked zmq_ leak) class from regressing into a gate.
# Compose-only (PN-8): additive static check, real exit ORed into the verdict; narrows nothing.
bash scripts/check_sigpipe_safety.sh \
    || fail "stage-1b sigpipe-safety: an un-annotated pipefail+short-circuit pipe was found (herestring it, or annotate '# sigpipe-safe: <reason>'; see above)"
# lesson-57 / PN-6: the scanner ships a positive + a forced-FAIL negative fixture, RUN here so
# the gate proves the check can fail (a check with no proven failure mode is unproven).
bash tests/integration/fixtures/sigpipe/run_scanner_selftest.sh >/dev/null \
    || fail "stage-1b sigpipe-safety: scanner self-test regressed (positive or forced-FAIL negative failed)"
pass "stage-1b sigpipe-safety — no un-annotated SIGPIPE-hazard sites; scanner self-test (positive + forced-FAIL negative) green"

# --- Stage 1c: cited-path-is-tracked static gate — D-195 (cited-path-is-tracked gate) ----
# (lesson-42; todo-2-14c)
# Mechanical evidence-integrity gate: every path CITATION in the committed evidence markdown
# (tests/evidence/**/*.md) must resolve to a git-tracked file AT HEAD. Enforces the human-ruled
# STRICT grammar (backtick literal + repo-root-prefix-anchored bare + glob/brace-expand; excludes
# absolute/URL/../-relative/<placeholder> forms AND the pinned-fork path cpp/ff_llama.cpp). Reads
# the COMMITTED tree (git show HEAD:… + git ls-tree HEAD), NOT the writer's filesystem — the whole
# lesson-42 failure mode is a file that exists on disk (or another Box) but was never committed /
# is cited by a broken path. Closes the THIRD cited-not-tracked occurrence (T20-N4 → 2-21 → 2-6).
# Compose-only (PN-8): additive static check, real exit ORed into the verdict; narrows nothing.
python3 scripts/check_cited_paths_tracked.py \
    || fail "stage-1c cited-path: an evidence md cites a path not tracked at HEAD (fix the cited path to a git-tracked path, or use an excluded absolute/../-relative form; see above)"
# lesson-57 / PN-6: the check ships a positive + a forced-FAIL negative fixture, RUN here so the gate
# proves the check can fail (a check with no proven failure mode is unproven) AND that the fork path
# cpp/ff_llama.cpp is never flagged.
bash tests/integration/fixtures/cited_paths/run_cited_paths_selftest.sh >/dev/null \
    || fail "stage-1c cited-path: check self-test regressed (positive, forced-FAIL negative, or fork-path-not-flagged failed)"
pass "stage-1c cited-path — every evidence-md citation resolves to a tracked HEAD blob; self-test (positive + forced-FAIL negative + fork-path-excluded) green"

# --- Stage 1d: ff_kill support-library guard self-test — todo-2-25 (PN-6) ----
# The shared self-match-proof kill helper (scripts/ff_kill.sh, adopted by the 2-20a/2-20b drivers)
# is a GUARD: it refuses a `pkill -f` pattern that also matches the invoking shell (the 2-20b run-3
# exit-144 footgun). PN-6 (lesson-57): a guard with no proven failure mode is unproven — so the
# gate RUNS its self-test, which exercises BOTH the forced-FAIL refusal (rc 2) and the positive
# accept-and-actually-kill path plus the ipc-dir helper. Compose-only: additive, real exit ORed in.
bash scripts/ff_kill_selftest.sh >/dev/null \
    || fail "stage-1d ff_kill: support-library self-test regressed (self-match guard refusal, non-self kill, or ff_ipc_dir failed — run: bash scripts/ff_kill_selftest.sh)"
pass "stage-1d ff_kill — self-match-proof kill guard self-test green (regex self-match refusal + metachar-bypass + bracket-false-refusal + positive kill + ipc-dir)"

# --- Stage 1e: F3 state-machine self-test — todo-2-25 gap-fix-1 F1 (PN-6) ----
# The stage-5b F3 loader-neutrality retry machinery (scripts/ff_f3_gate.sh) is now itself the SUBJECT
# of a flaking-row: it must have exactly ONE shared retry budget so a truncation can never buy a
# full-length mismatch a second life. PN-6 (lesson-57): the gate RUNS its self-test, whose forced-FAIL
# case is the combiner's repro — truncated -> mismatch -> healthy MUST FAIL at exactly 2 attempts (no
# third attempt, ever). Compose-only: additive, real exit ORed into the verdict.
bash scripts/ff_f3_selftest.sh >/dev/null \
    || fail "stage-1e F3-state-machine: self-test regressed (the ONE-shared-retry-budget property — run: bash scripts/ff_f3_selftest.sh)"
pass "stage-1e F3-state-machine — one-shared-retry-budget self-test green (truncated->mismatch->healthy FAILS at 2 attempts; no third attempt)"

# --- Stage 1f: portable x86-64-v2 ISA scanner self-test (SI-042 / PN-6) -----
# Prove the release ISA guard can distinguish baseline ELF/archive members from
# planted post-v2 instructions before trusting it on final binaries/libraries.
"${ISA_CHECK}" --self-test >/dev/null \
    || fail "stage-1f portable-ISA: scanner self-test regressed (baseline ELF/archive accept / planted BMI2 member reject)"
pass "stage-1f portable-ISA — scanner self-test green (baseline ELF + regular/thin archives accepted; planted BMI2 members rejected)"

# --- Stage 2: configure + build FLAG-OFF (llama-cli + llama-completion) ------
purge_ui_cache "${BUILD_OFF}"
cmake -S "${FORK_DIR}" -B "${BUILD_OFF}" "${CMAKE_COMMON[@]}" >/dev/null 2>&1 \
    || fail "stage-2 build-off: configure failed"
cmake --build "${BUILD_OFF}" --target llama-cli llama-completion -j"${JOBS}" >/dev/null 2>&1 \
    || fail "stage-2 build-off: build failed"
pass "stage-2 build-off — built llama-cli + llama-completion (F1)"

# --- Stage 3: flag-off byte-honesty + widened symbol sweeps -----------------
OFF_CLI="${BUILD_OFF}/bin/llama-cli"
[ -x "${OFF_CLI}" ] || fail "stage-3 purity: ${OFF_CLI} missing"
# capture-then-herestring (issue-5): no producer under a pipe, so grep -q's early exit can't
# SIGPIPE llama-cli and (under pipefail) surface 141 as this `|| fail` — a false-RED.
VER_OFF="$("${OFF_CLI}" --version 2>&1)"
grep -q "${HEAD_SHORT}" <<<"${VER_OFF}" || fail "stage-3 purity: --version does not report ff/v0 HEAD ${HEAD_SHORT}"
# Ignore CMakeCache '//' help-text comment lines (the LLAMA_SPEEDWAGON option
# description legitimately names ZeroMQ); only real cache ENTRIES matter.
# sigpipe-safe: bounded producer (a few CMakeCache zmq lines, <<64KB pipe buffer) so grep -qv can't SIGPIPE it and the `&& fail` verdict can't be masked — issue-6 named annotation candidate.
grep -iE "zmq|zeromq" "${BUILD_OFF}/CMakeCache.txt" 2>/dev/null | grep -qv "^//" \
    && fail "stage-3 purity: a real zmq/zeromq cache entry is present in the off build"
# E2: no zmq AND no FF (ff::-mangled _ZN2ff / speedwagon) symbols anywhere off.
# (SI-056: the brand-literal half of the marker tracked the rename frankenfence -> speedwagon;
# _ZN2ff is the ff:: namespace mangling and STAYS. Flag-off purity semantics unchanged.)
sweep_absent "${BUILD_OFF}" "zmq_" "zmq" || fail "stage-3 purity: ZeroMQ leaked into the flag-off build"
sweep_absent "${BUILD_OFF}" "_ZN2ff|speedwagon" "FF" || fail "stage-3 purity: FF symbols leaked into the flag-off build"
[ -z "$(find "${BUILD_OFF}" -name "*zmq*" 2>/dev/null)" ] || fail "stage-3 purity: zmq artifacts found in off tree"

# byte-honesty behaviour on FF files (4.2.8 family; E4/E5/E6). Artifacts first.
bash scripts/gen_ff42_artifacts.sh "${ART_DIR}" >/dev/null 2>&1 || fail "stage-3: artifact generation failed"
load_probe() { timeout 120 "${OFF_CLI}" -m "$1" -p "hi" -n 1 -st -t 2 --no-warmup --seed 1 </dev/null >/dev/null 2>&1; echo $?; }
E4=$(load_probe "${ART_DIR}/head_ghost.gguf_ff")
[ "${E4}" -ne 0 ] && [ "${E4}" -lt 128 ] || fail "stage-3 E4: flag-off head_ghost should fail cleanly (got exit ${E4})"
E5=$(load_probe "${ART_DIR}/stray_keys.gguf")
[ "${E5}" -eq 0 ] || fail "stage-3 E5: flag-off stray_keys.gguf should load (exit 0), got ${E5}"
E6=$(load_probe "${ART_DIR}/head_prefill_local.gguf_ff")
[ "${E6}" -eq 0 ] || fail "stage-3 E6: flag-off head_prefill_local should load (exit 0), got ${E6}"
pass "stage-3 purity — off build stock (HEAD ${HEAD_SHORT}), zmq+FF-free; head_ghost fails clean (exit ${E4}), prefill/stray load"
"${ISA_CHECK}" "${BUILD_OFF}" \
    || fail "stage-3 portable-ISA: flag-off build tree exceeds x86-64-v2"
pass "stage-3 portable-ISA — every flag-off ELF/object/archive member in the full build tree is x86-64-v2-safe"

# --- Stage 4: configure + build FLAG-ON -------------------------------------
purge_ui_cache "${BUILD_ON}"
cmake -S "${FORK_DIR}" -B "${BUILD_ON}" "${CMAKE_COMMON[@]}" -DLLAMA_SPEEDWAGON=ON \
    -DFF42_ARTIFACT_DIR="${ART_DIR}" >/dev/null 2>&1 \
    || fail "stage-4 build-on: configure failed (ZeroMQ FetchContent?)"
# issue-2 (durable): build the umbrella `ff-tests` target — it DEPENDS on every ff-labeled
# test executable + ff-head + worker facade. SI-042 also names the release-facing private
# CLIs explicitly: they are not ff-labeled tests and must not disappear from portable coverage.
# todo-2-43f: `_ff_llama-server` is now claimed here. The old UI-asset fresh-build dependency
# (TD-W2-3-a) is retired — the portable cache pins LLAMA_BUILD_UI=OFF / LLAMA_USE_PREBUILT_UI=OFF
# so llama-ui provisions offline (empty asset table) and the target builds with zero network.
cmake --build "${BUILD_ON}" -j"${JOBS}" --target ff-tests _ff_llama-cli _ff_llama-server >/dev/null 2>&1 \
    || fail "stage-4 build-on: ff-tests, _ff_llama-cli, or _ff_llama-server build failed"
[ -x "${BUILD_ON}/bin/_ff_llama-server" ] || fail "stage-4 build-on: _ff_llama-server binary not produced (offline UI build regressed?)"
pass "stage-4 build-on — built ff-tests umbrella + release-facing _ff_llama-cli + _ff_llama-server"
"${ISA_CHECK}" "${BUILD_ON}" \
    || fail "stage-4 portable-ISA: flag-on build tree exceeds x86-64-v2"
pass "stage-4 portable-ISA — every flag-on ELF/object/archive member in the full build tree is x86-64-v2-safe"

# --- Stage 5: flag-on sweeps + ctest ff (group 4.2) -------------------------
ON_CLI="${BUILD_ON}/bin/llama-cli"
"${ON_CLI}" --version >/dev/null 2>&1 || fail "stage-5: flag-on llama-cli --version exit non-zero"
# E3: zmq present in llama-cli, ABSENT from every .so; _ZN2ff PRESENT in libllama.so.
ZC="$(nm "${ON_CLI}" 2>/dev/null | grep -c -i "zmq_ctx" || true)"
[ "${ZC}" -ge 1 ] || fail "stage-5: expected zmq_ctx symbols in flag-on llama-cli, found ${ZC}"
while IFS= read -r so; do
    # sigpipe-safe: herestring, no producer to SIGPIPE (issue-6). With `nm -D | grep -qE
    # && fail`, a genuinely leaked zmq_ symbol makes grep match early -> nm SIGPIPEs (141)
    # -> under pipefail the pipeline is 141 -> `&& fail` does NOT fire -> a REAL zmq leak
    # is MASKED (false-GREEN). Capturing nm's output first makes pipefail moot.
    nmout="$(nm -D "$so" 2>/dev/null)"
    grep -qE "zmq_" <<<"${nmout}" && fail "stage-5: zmq leaked into $so (loader must be zmq-free)"
done < <(find "${BUILD_ON}" -name "*.so*" -type f 2>/dev/null)
FFC="$(nm -D "${BUILD_ON}/bin/libllama.so" 2>/dev/null | grep -c "_ZN2ff" || true)"
[ "${FFC}" -ge 1 ] || fail "stage-5: positive control failed — no _ZN2ff symbols in libllama.so (${FFC})"
# issue-13: capture ctest output (it was requested with --output-on-failure and then DISCARDED to
# /dev/null, so a failing ff test went UNNAMED in the transcript — forcing a manual re-run that
# twice no longer reproduced). Now: capture to a log; on failure print the FAILING TEST NAMES + a
# tail into the transcript, preserve the first-attempt LastTest.log as the witness, then ONE recorded
# retry (issue-12/13 contention-honest pattern). A failure that RECURS on the retry is a real FAILURE
# — the gate is never loosened; the retry only distinguishes a witnessed flake from a break.
CTLOG="${BUILD_ON}/ctest-ff.log"
run_ctest_ff() { ctest --test-dir "${BUILD_ON}" -L ff --output-on-failure >"${CTLOG}" 2>&1; }
# grep -E reads to EOF (no short-circuit flag) so it can never SIGPIPE ctest's captured log; the
# summary lines look like `\t 42 - test-ff-kcache-capi (Failed)`.
ctest_failed_names() { grep -E '^[[:space:]]+[0-9]+ - .*\((Failed|Timeout|Not Run|Subprocess aborted).*\)' "${CTLOG}" 2>/dev/null || true; }
if ! run_ctest_ff; then
    echo "  stage-5 ctest -L ff FAILED (attempt 1) — NAMED failing tests + tail (issue-13 witness):" >&2
    ctest_failed_names >&2
    tail -40 "${CTLOG}" >&2 || true
    # gap-fix-1 F4: preserve the first-attempt LastTest.log as the detailed witness, and VERIFY the
    # copy actually landed — no silent fail-open. If it is unavailable, SAY so in the transcript so the
    # "detailed first-attempt witness" is never silently missing.
    LASTLOG="${BUILD_ON}/Testing/Temporary/LastTest.log"
    ATTEMPT1_WITNESS="${BUILD_ON}/ctest-ff-attempt1-LastTest.log"
    if [ -f "${LASTLOG}" ] && cp -f "${LASTLOG}" "${ATTEMPT1_WITNESS}" 2>/dev/null && [ -f "${ATTEMPT1_WITNESS}" ]; then
        echo "  stage-5 ctest -L ff: first-attempt LastTest.log preserved -> ${ATTEMPT1_WITNESS}" >&2
    else
        echo "  stage-5 ctest -L ff: first-attempt LastTest.log unavailable (not copied) — named failures + tail above are the witness" >&2
    fi
    echo "  stage-5 ctest -L ff: ONE recorded retry (first-attempt names above are the flake witness) …" >&2
    if ! run_ctest_ff; then
        echo "  stage-5 ctest -L ff FAILED AGAIN on retry — the failure RECURS (real, not a flake):" >&2
        ctest_failed_names >&2
        tail -40 "${CTLOG}" >&2 || true
        fail "stage-5: ctest -L ff failed on two attempts (names + tail above; first-attempt witness ${BUILD_ON}/ctest-ff-attempt1-LastTest.log)"
    fi
    echo "  stage-5 ctest -L ff: retry GREEN — first-attempt failure recorded as a WITNESSED FLAKE (not a break)" >&2
fi
pass "stage-5 flag-on — zmq in cli x${ZC}, zmq-free .so, _ZN2ff x${FFC} in libllama (positive control), ctest -L ff green"

# --- Stage 5a: head_ghost fit-probe/generation pins.
# (1) Bug-1 regression (gap-fix-1): the flag-on head_ghost fit-probe must NOT abort in
#     the ctxs_bufs invariant — memory_breakdown's GGML_ASSERT(bufs.size() == 1) (the
#     ghost ctx used to be emplaced into pimpl->ctxs_bufs with zero buffers) must be
#     ABSENT. Graph-build/reserve plan allocation, never reading ghost data — reserve
#     COMPLETES (the ghost/planless MoE graph builds seam nodes on live descriptors).
# (2) todo-8 (T6): a REAL planless generation on a ghost head no longer silently reads
#     uninitialised ghost storage — the Seam eval hook aborts LOUDLY. The decode fails
#     (ret<0) with the greppable branch token ff: [seam_no_plan]. -n 4 forces
#     an actual generation decode past reserve. (llama-cli's outer exit code is
#     dominated by the toy vocab's chat-template quirk, so — as this stage has always
#     done — we assert on the log content, not the process exit code; todo-8 lab-note.)
B1LOG="$(timeout 120 "${ON_CLI}" -m "${ART_DIR}/head_ghost.gguf_ff" -p hi -n 4 -st -t 2 --no-warmup --seed 1 </dev/null 2>&1 || true)"
# Herestrings (not pipes): B1LOG is already captured, so feed grep via <<< — no
# producer-under-pipe means grep -q's early exit can't SIGPIPE an echo and, under
# `set -o pipefail`, surface that 141 as the assertion's status (issue-5: line 141
# intermittently false-RED'd, line 139's `&& fail` could false-GREEN-mask Bug-1).
# Canonical capture-then-test form; issue-6 sweeps the remaining sites.
grep -q "bufs.size() == 1" <<<"${B1LOG}" \
    && fail "stage-5a Bug-1: flag-on head_ghost fit-probe hit memory_breakdown GGML_ASSERT(bufs.size()==1) — ghost ctx leaked into ctxs_bufs"
grep -q "\[seam_no_plan\]" <<<"${B1LOG}" \
    || fail "stage-5a T6: planless flag-on head_ghost generation must abort loudly with ff: [seam_no_plan] (the silent uninitialised-read is now loud)"
grep -qi "failed to decode" <<<"${B1LOG}" \
    || fail "stage-5a T6: the [seam_no_plan] Seam abort must fail the decode (ret<0), not silently continue"
pass "stage-5a — head_ghost fit-probe clears ctxs_bufs invariant AND planless generation aborts loudly ([seam_no_plan], decode failed)"

# --- Stage 5b: F2/F3 generation canary (review-1; D-044 (loader-neutrality canary)) -
# F2: BOS-only greedy generation on the FULL-weights head works flag-on. F3: the
# toy SOURCE .gguf generates BYTE-IDENTICAL stdout flag-on vs flag-off (loader
# neutrality). NO prompt — the toy vocab aborts only on PROMPTED generation, so
# BOS-only is the invocation shape (lab-noted). Greedy (--temp 0) = deterministic.
ON_COMPL="${BUILD_ON}/bin/llama-completion"
OFF_COMPL="${BUILD_OFF}/bin/llama-completion"
[ -x "${ON_COMPL}" ] && [ -x "${OFF_COMPL}" ] || fail "stage-5b: llama-completion missing in a build"
gen() { timeout 120 "$1" -m "$2" -n "$3" -t 2 --no-warmup --temp 0 --seed 1 </dev/null 2>/dev/null; }
F2RC=0; gen "${ON_COMPL}" "${ART_DIR}/head_prefill_local.gguf_ff" 4 >/dev/null 2>&1 || F2RC=$?
[ "${F2RC}" -eq 0 ] || fail "stage-5b F2: flag-on BOS-only generation on head_prefill_local should exit 0 (got ${F2RC})"
# issue-12: F3 false-REDs under CONCURRENT BOX LOAD — a `timeout 120` leg can emit a TRUNCATED
# capture, so the two legs differ for a reason that is NOT a loader-neutrality violation. Contention-
# honest handling (the assertion is NEVER loosened): `-n 8` deterministically yields exactly 8
# `tokNNN` tokens per leg, so we ASSERT that per-leg token count BEFORE comparing (a short capture is
# named TRUNCATED-UNDER-LOAD, retried once, hard-fails only if it stays truncated); then the strict
# byte-identity compare — a genuine mismatch is witnessed (both legs + byte counts + loadavg), retried
# ONCE, and hard-FAILS if it recurs, with the FIRST mismatch kept as the evidence.
# gap-fix-1 F1: the decision is the ff_f3_gate.sh state machine — exactly ONE shared retry budget, so
# a truncation can NEVER buy a full-length mismatch a second life (the pre-fix two-independent-retry
# gate-weakening the combiner reproduced). Its property is proven by stage-1e's self-test. Here we bind
# the caller contract (gen_f3 / F3_N / f3_witness / f3_note / f3_fail) and run the decision.
F3_N=8
gen_f3() { F3_ON="$(gen "${ON_COMPL}" "${ART_DIR}/toy_source.gguf" "${F3_N}")"; F3_OFF="$(gen "${OFF_COMPL}" "${ART_DIR}/toy_source.gguf" "${F3_N}")"; }
f3_witness() {   # rich gate witness: both legs, byte + token counts, loadavg
    echo "  stage-5b F3 witness ($1): loadavg=$(cat /proc/loadavg 2>/dev/null || echo '?')" >&2
    echo "    ON  (${#F3_ON} bytes, $(f3_ntok "${F3_ON}") tok): ${F3_ON}" >&2
    echo "    OFF (${#F3_OFF} bytes, $(f3_ntok "${F3_OFF}") tok): ${F3_OFF}" >&2
}
f3_note() { echo "  $*" >&2; }
f3_fail() { fail "$@"; }
ff_f3_decide
[ -n "${F3_ON}" ] || fail "stage-5b F3: flag-on toy generation produced no stdout"
# ZD: the direct all-decline zero-drift E2E (test-plan §ZD, review-1 landed harness).
# An installed all-DECLINE plan with the FF hook LIVE must generate byte-identically
# (argmax tokens AND full-logits FNV, 8 greedy steps) to a stock load of the same head
# — the test-ff-seam-zd binary compares the two legs in-process and prints its verdict.
# Composed with F3 (flag-on-stock == flag-off-stock) this settles flag-on-all-decline
# == flag-off zero-drift affirmatively.
ZDBIN="${BUILD_ON}/bin/test-ff-seam-zd"
[ -x "${ZDBIN}" ] || fail "stage-5b ZD: test-ff-seam-zd missing"
ZDOUT="$(timeout 120 "${ZDBIN}" "${ART_DIR}" 2>&1 || true)"
# sigpipe-safe: herestring, no producer to SIGPIPE (issue-6). ZDOUT is already captured
# above, so feed grep via <<< — echo|grep-q under pipefail could false-RED on a real match.
grep -q "ZD-MATCH:" <<<"${ZDOUT}" \
    || fail "stage-5b ZD: all-decline+hook generation is NOT byte-identical to stock (seam_zd_all_decline_e2e)"
pass "stage-5b F2/F3/ZD — head_prefill_local BOS-gen exit 0; toy source byte-identical; all-decline==stock zero-drift"

# --- Stage 5c: repack-off byte-identical sentinel (todo-2-21 E-F human ruling) ----------
# Single-prompt regression guard, verbatim human mandate: ci.sh gains a "repack off byte
# identical" check with a known-to-flip prompt. p2-medium (diverges under repack-ON at the
# pos-25 near-tie; byte-exact under repack-OFF per todo-2-21 B2/B3 8/8) is run REAL-DISPATCH
# through the gate21-ggml split (layers 10+25 intercepted -> ggml_cpu ff-worker over REOP) at
# full repack-off parity, and `cmp`-compared engine==engine against the COMMITTED same-CPU
# stock R-off reference. Non-vacuous by prompt choice; the seam is the regression target so
# real dispatch (not decline-all) is used — it covers FFSW/REOP/worker/splice too.
# See D-156 (repack-off byte-identical CI sentinel).
# Compose-only (PN-8): additive, un-narrowable, real exit ORed into the verdict below.
# Artifact-gated: the 21 GB split lives outside the repo (hld D-H6) and is never in git, so on
# a clean checkout the wrapper returns 20 -> a VISIBLE, COUNTED SKIP (never a silent pass —
# lesson-26). rc 0 = byte-exact PASS; rc 1 = divergence (position printed) or harness failure.
SENTINEL_OUT="$(bash "${REPO_ROOT}/scripts/ci_repack_sentinel.sh" 2>&1)"; SRC=$?
echo "${SENTINEL_OUT}"
case "${SRC}" in
  0)  pass "stage-5c repack-off sentinel — p2-medium repack-off tokens byte-identical to committed R-off reference (real dispatch, layers 10+25)";;
  20) skip "stage-5c repack-off sentinel — DECLARED-SKIP (gate split/ff-head absent; 21 GB split is never in git)";;
  *)  fail "stage-5c repack-off sentinel — p2-medium diverged from the committed R-off reference (repack/seam regression) or harness failure";;
esac

# --- Stage 5d: co-residency no-regress sentinel (todo-2-11 B.3.2) ------------------------
# Runs the SHIPPED auto-policy through gate21: B0-naive (oversubscribe) vs B1-floor (disjoint
# tier-1 pin), 1 rep, and asserts the LOOSE no-regress band B1 <= 1.15*B0 (a 1-rep latency
# compare is noisy — the tight claim lives in tests/integration/coresidency_cell.sh, not CI).
# Compose-only (PN-8): additive, un-narrowable, real exit ORed into the verdict. Artifact-gated:
# the 21 GB gate21 split is never in git, so a clean checkout returns 20 -> VISIBLE COUNTED SKIP.
CORES_OUT="$(bash "${REPO_ROOT}/scripts/ci_coresidency_sentinel.sh" 2>&1)"; CRC=$?
echo "${CORES_OUT}"
case "${CRC}" in
  0)  pass "stage-5d co-residency sentinel — B1-floor within 1.15x of B0-naive (disjoint pin never regresses)";;
  20) skip "stage-5d co-residency sentinel — DECLARED-SKIP (gate21 split/ff-head absent; 21 GB split is never in git)";;
  *)  fail "stage-5d co-residency sentinel — B1-floor regressed past the loose band vs B0-naive (or harness failure)";;
esac

# --- Stage 6: Python test suite (uv-managed) --------------------------------
( cd "${REPO_ROOT}/python" && uv run --frozen pytest -q ) \
    || fail "stage-6 python: uv run --frozen pytest failed"
pass "stage-6 python — uv run --frozen pytest green"

echo "=== CI PASSED (declared-skips: ${SKIPS}) ==="
