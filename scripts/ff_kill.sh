#!/usr/bin/env bash
# scripts/ff_kill.sh — self-match-proof process cleanup + ipc socket-dir helpers for the
# Speedwagon integration/evidence drivers. SOURCE this ("source scripts/ff_kill.sh"); it defines
# functions, it does not run anything on its own.
#
# Two recurring driver footguns this closes (todo-2-25 flaking sweep; issues 12/13 family):
#
#   1. the `pkill -f <pat>` SELF-MATCH (todo-2-20b run-3, todo-2-11): a broad pattern such as
#      "ff-head" also matches the INVOKING shell's OWN command line (a driver launched as
#      `... ff run --ff-head <bin> ...`, or any compound cleanup line), so pkill signals the driver
#      itself — cleanup never runs and the shell dies with exit 144. `ff_safe_kill` REFUSES to run a
#      pattern that — AS THE SAME EXTENDED REGEX `pkill -f` will apply — matches this shell's own
#      /proc/$$/cmdline (the exact run-3 failure mode), and tells the caller to narrow it (include the
#      unique swarm/socket path). The guard MUST match the way pkill matches: a literal-substring check
#      lets a metachar pattern (ff.head, ffprobe.[0-9]+) slip past yet be regex-matched by pkill (a
#      self-SIGKILL bypass), and falsely refuses a bracket pattern ([q]uux) whose regex would not
#      match — so the check is `grep -E` (ERE), not a literal `case` glob (todo-2-25 gap-fix-1 F3).
#
#   2. the ipc:// bind RACE (todo-2-20b run-1): zmq's ipc bind needs the socket's PARENT directory to
#      already exist; a first bind before the dir is created fails and every leg comes up MISSING.
#      `ff_ipc_dir` mkdir -p's the parent(s) before the worker binds.
#
# Both are pure Bash, no external state; safe to source from any driver.

# ff_safe_kill <pkill-f-pattern> — SIGKILL every process whose full command line matches the
# pattern, but NEVER when the pattern (as the SAME ERE `pkill -f` applies) also matches THIS shell
# (self-match guard). Returns 0 after a (best-effort) kill, or 2 if it refused a self-matching pattern.
# `pkill` already skips its own pid; this guard covers the ancestor/invoking-shell case that pkill does
# not. The self-check uses `grep -E` — the same extended-regex semantics as pkill -f — so a metachar
# pattern that WOULD regex-match self is refused (not bypassed) and a bracket pattern whose regex would
# not match is NOT falsely refused (todo-2-25 gap-fix-1 F3).
ff_safe_kill() {
    local pat="${1:?ff_safe_kill: a pkill -f pattern is required}"
    local selfcmd
    selfcmd="$(tr '\0' ' ' < "/proc/$$/cmdline" 2>/dev/null)"
    # grep -Eq over a herestring (no producer pipe -> sigpipe-safe); ERE == pkill -f semantics.
    if grep -Eq -- "${pat}" <<<"${selfcmd}"; then
        echo "ff_safe_kill: REFUSING pattern '${pat}' — as an extended regex it also matches THIS" \
             "shell's own cmdline (${selfcmd}); narrow it (include the unique swarm/socket path) so" \
             "it cannot self-match — todo-2-20b run-3 exit-144 guard" >&2
        return 2
    fi
    pkill -9 -f -- "${pat}" 2>/dev/null || true
    return 0
}

# ff_ipc_dir <dir>... — ensure the parent directory(ies) of ipc:// socket endpoints exist before a
# bind (mkdir -p; idempotent). Returns nonzero if any mkdir fails.
ff_ipc_dir() {
    local d
    for d in "$@"; do mkdir -p "${d}" || return 1; done
    return 0
}
