#!/usr/bin/env bash
# apply_fork_patch.sh — the PUBLIC "fork as patch" reproducer.
#
# Proves the maintainable-patch stance is real: from a CLEAN upstream llama.cpp
# clone at the b9867 pin, apply cpp/fork-patches/ff-fork.patch and demonstrate the
# reconstructed source tree is BYTE-IDENTICAL to our tracked cpp/ff_llama.cpp, then
# (optionally) build the flag-on head + native kernel to prove it compiles.
#
# This NEVER writes cpp/ff_llama.cpp. It clones upstream into a scratch dir, applies
# the patch there, and compares. The ff seam C++ (ffseam-tracked cpp/ff/) is linked
# in as the sibling `../ff` the fork's CMake expects — exactly the real build layout.
#
# Usage:
#   scripts/apply_fork_patch.sh [WORKDIR]
# Env:
#   FF_APPLY_BUILD=0        skip the compile step (byte-match proof only; default 1)
#   FF_APPLY_KEEP=1         keep WORKDIR after success (default: remove scratch dir)
#   FF_APPLY_OFFLINE=1      build the flag-on tree (incl. _ff_llama-server) under a DEAD
#                           HTTP(S)/ALL proxy (127.0.0.1:9) so any UI network fetch would
#                           fail — proves the clean-clone _ff_llama-server provisions its UI
#                           OFFLINE (empty asset table). Requires pre-fetched ZeroMQ sources
#                           (the only other network-capable dependency) via the two vars below,
#                           since the initial git clone is the ONLY step allowed network.
#   FF_ZMQ_SRC=<dir>        pre-fetched libzmq source tree (FetchContent_SOURCE_DIR_LIBZMQ)
#   FF_CPPZMQ_SRC=<dir>     pre-fetched cppzmq source tree (FetchContent_SOURCE_DIR_CPPZMQ)
#   FF_APPLY_TRANSCRIPT=<f> tee the FULL clean-checkout sequence to <f> — clone, pin verify,
#                           patch apply, byte-match (BYTE-MATCH OK), configure, build — and append
#                           a rc/binary-sha/empty-table receipt (todo-2-43f gap-fix-2 transcript).
#
# Exit 0 = patch applied AND byte-match AND (build succeeded | build skipped).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORK_TREE="${REPO_ROOT}/cpp/ff_llama.cpp"
FF_SRC="${REPO_ROOT}/cpp/ff"
PATCH="${REPO_ROOT}/cpp/fork-patches/ff-fork.patch"
UPSTREAM="https://github.com/ggml-org/llama.cpp.git"
TAG="b9867"
PIN="152d337fadb93c2a099653c4072d5512c92c5bfd"
DO_BUILD="${FF_APPLY_BUILD:-1}"
OFFLINE="${FF_APPLY_OFFLINE:-0}"
TRANSCRIPT="${FF_APPLY_TRANSCRIPT:-}"

WORKDIR="${1:-}"
CLEANUP=0
if [ -z "${WORKDIR}" ]; then
    WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/ff-apply-verify.XXXXXX")"
    [ "${FF_APPLY_KEEP:-0}" = "1" ] || CLEANUP=1
fi
CLONE="${WORKDIR}/ff_llama.cpp"

cleanup() { [ "${CLEANUP}" = "1" ] && rm -rf "${WORKDIR}" || true; }
trap cleanup EXIT

# todo-2-43f gap-fix-2: say() also appends to the transcript (when one is requested), so the
# preamble narration — clone, pin verify, patch applied, BYTE-MATCH OK — lands in the SAME file
# as configure+build. Pass-1 started tee capture at CONFIGURE and omitted that preamble (GPT
# 2-43f pass-2 REJECT); the transcript must now record the FULL clean-checkout sequence.
say() {
    printf '\napply_fork_patch: %s\n' "$*"
    [ -n "${TRANSCRIPT}" ] && printf '\napply_fork_patch: %s\n' "$*" >> "${TRANSCRIPT}" || true
}
die() { printf '\napply_fork_patch: FATAL — %s\n' "$*" >&2; exit 1; }

# tee helper: mirror a step's stdout+stderr to the transcript (when requested), return its real rc.
# Defined up here (not mid-script) so the clone/patch/byte-match preamble can use it too.
tee_step() {
    if [ -n "${TRANSCRIPT}" ]; then
        "$@" 2>&1 | tee -a "${TRANSCRIPT}"; return "${PIPESTATUS[0]}"
    fi
    "$@"
}

[ -s "${PATCH}" ]   || die "patch missing/empty: ${PATCH}"
[ -d "${FORK_TREE}/.git" ] || die "reference fork not found: ${FORK_TREE} (run scripts/checkout_fork.sh)"
[ -d "${FF_SRC}" ]  || die "ff seam sources not found: ${FF_SRC}"

# ---------------------------------------------------------------------------
# 0. Transcript init (todo-2-43f gap-fix-2). Start capture HERE — before the clone — so ONE
#    file records the FULL sequence: clone, pin verify, patch apply, byte-match, configure,
#    build, empty-table receipt (the ledger's "fresh clean-checkout build transcript").
# ---------------------------------------------------------------------------
if [ -n "${TRANSCRIPT}" ]; then
    mkdir -p "$(dirname "${TRANSCRIPT}")"
    {
        echo "### todo-2-43f gap-fix-2 — clean-checkout OFFLINE _ff_llama-server FULL transcript"
        echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "upstream: ${UPSTREAM} @ ${TAG} (expected pin ${PIN})"
        echo "patch: cpp/fork-patches/ff-fork.patch (applied to the clean pin clone)"
        echo "reference fork tree (byte-match target): ${FORK_TREE}"
        echo "offline: FF_APPLY_OFFLINE=${OFFLINE} (=1 -> dead HTTP(S)/ALL proxy 127.0.0.1:9; ZeroMQ pre-seeded; UI network impossible)"
        echo "=== CLONE @ ${TAG} (expected pin ${PIN}) ==="
    } >> "${TRANSCRIPT}"
fi

# ---------------------------------------------------------------------------
# 1. Clean clone of upstream at the pin (shallow on the tag == exactly the pin).
# ---------------------------------------------------------------------------
say "cloning upstream ${UPSTREAM} @ ${TAG} into ${CLONE}"
tee_step git clone --depth 1 --branch "${TAG}" "${UPSTREAM}" "${CLONE}"
GOT="$(git -C "${CLONE}" rev-parse HEAD)"
[ "${GOT}" = "${PIN}" ] || die "clone HEAD ${GOT} != pin ${PIN}"
[ -n "${TRANSCRIPT}" ] && echo "clone HEAD (actual pin): ${GOT}  [expected ${PIN}] -> PIN OK" >> "${TRANSCRIPT}" || true
say "pin verified: HEAD = ${PIN}"

# ---------------------------------------------------------------------------
# 2. Apply the fork patch onto the clean pin (stages new + modified files).
# ---------------------------------------------------------------------------
[ -n "${TRANSCRIPT}" ] && echo "=== PATCH APPLY (git apply --index cpp/fork-patches/ff-fork.patch) ===" >> "${TRANSCRIPT}" || true
say "applying ${PATCH}"
tee_step git -C "${CLONE}" -c core.autocrlf=false apply --index --whitespace=nowarn --verbose "${PATCH}" \
    || die "git apply failed — the patch does not apply cleanly to the pin"
say "patch applied cleanly"

# ---------------------------------------------------------------------------
# 3. Byte-match proof: compare blob-sha manifests (git ls-files -s) of the
#    reconstructed clone vs the tracked reference fork. Empty diff == identical.
# ---------------------------------------------------------------------------
[ -n "${TRANSCRIPT}" ] && echo "=== BYTE-MATCH (git ls-files -s blob-sha manifests: clone vs reference fork) ===" >> "${TRANSCRIPT}" || true
say "verifying byte-match vs ${FORK_TREE}"
man_clone="${WORKDIR}/manifest.clone"
man_ref="${WORKDIR}/manifest.ref"
git -C "${CLONE}"     -c core.autocrlf=false ls-files -s | awk '{print $2, $4}' | sort > "${man_clone}"
git -C "${FORK_TREE}" -c core.autocrlf=false ls-files -s | awk '{print $2, $4}' | sort > "${man_ref}"

if diff -u "${man_ref}" "${man_clone}" > "${WORKDIR}/manifest.diff"; then
    N="$(wc -l < "${man_ref}")"
    say "BYTE-MATCH OK — ${N} tracked files, identical blob shas (clone == reference fork)"
else
    echo "----- manifest diff (reference < vs > reconstructed) -----" >&2
    cat "${WORKDIR}/manifest.diff" >&2
    die "BYTE-MATCH FAILED — reconstructed tree differs from cpp/ff_llama.cpp"
fi

# ---------------------------------------------------------------------------
# 4. (Optional) build the flag-on head + native kernel to prove it compiles.
#    The fork's CMake expects the ff seam sources as sibling ../ff; link ours in.
# ---------------------------------------------------------------------------
if [ "${DO_BUILD}" != "1" ]; then
    say "build skipped (FF_APPLY_BUILD=0) — byte-match proof complete"
    exit 0
fi

say "linking ff seam sources: ${WORKDIR}/ff -> ${FF_SRC}"
ln -sfn "${FF_SRC}" "${WORKDIR}/ff"

BUILD="${CLONE}/build-verify"
PORTABLE_CACHE="${REPO_ROOT}/cmake/portable-x86-64-v2.cmake"
ISA_CHECK="${REPO_ROOT}/scripts/check_x86_64_v2.sh"
[ -f "${PORTABLE_CACHE}" ] || die "portable release cache missing: ${PORTABLE_CACHE}"
[ -x "${ISA_CHECK}" ] || die "portable ISA checker missing/not executable: ${ISA_CHECK}"
CMAKE_ARGS=(-S "${CLONE}" -B "${BUILD}" -C "${PORTABLE_CACHE}"
            -DCMAKE_BUILD_TYPE=Release -DLLAMA_SPEEDWAGON=ON -DLLAMA_OPENSSL=OFF)
command -v ninja >/dev/null 2>&1 && CMAKE_ARGS+=(-G Ninja)
if command -v ccache >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

# todo-2-43f gap-fix: OFFLINE (dead-proxy) clean-checkout _ff_llama-server proof. The git clone
# above is the ONLY network step; from here any UI fetch must be impossible. Pin all proxies to a
# dead port and pre-seed the only other network-capable dependency (ZeroMQ FetchContent) from
# already-fetched sources, so a network attempt during the UI provisioning would hard-fail.
PROXY_ENV=()
if [ "${OFFLINE}" = "1" ]; then
    DEAD="http://127.0.0.1:9"
    PROXY_ENV=(env "http_proxy=${DEAD}" "https_proxy=${DEAD}" "all_proxy=${DEAD}"
               "HTTP_PROXY=${DEAD}" "HTTPS_PROXY=${DEAD}" "ALL_PROXY=${DEAD}")
    [ -n "${FF_ZMQ_SRC:-}" ]    && [ -d "${FF_ZMQ_SRC}" ]    || die "FF_APPLY_OFFLINE=1 needs FF_ZMQ_SRC=<pre-fetched libzmq dir>"
    [ -n "${FF_CPPZMQ_SRC:-}" ] && [ -d "${FF_CPPZMQ_SRC}" ] || die "FF_APPLY_OFFLINE=1 needs FF_CPPZMQ_SRC=<pre-fetched cppzmq dir>"
    CMAKE_ARGS+=(-DFETCHCONTENT_SOURCE_DIR_LIBZMQ="${FF_ZMQ_SRC}" -DFETCHCONTENT_SOURCE_DIR_CPPZMQ="${FF_CPPZMQ_SRC}")
    say "OFFLINE build: dead proxy ${DEAD}; ZeroMQ pre-seeded (libzmq=${FF_ZMQ_SRC}, cppzmq=${FF_CPPZMQ_SRC})"
fi

# tee_step is defined near the top (used by the clone/patch/byte-match preamble too).
if [ -n "${TRANSCRIPT}" ]; then
    {
        echo "cache: cmake/portable-x86-64-v2.cmake (LLAMA_BUILD_UI=OFF / LLAMA_USE_PREBUILT_UI=OFF)"
        [ "${OFFLINE}" = "1" ] && echo "offline proxy active: dead HTTP(S)/ALL 127.0.0.1:9; ZeroMQ pre-seeded (libzmq=${FF_ZMQ_SRC}, cppzmq=${FF_CPPZMQ_SRC})" || true
        echo "=== CONFIGURE (single pass) ==="
    } >> "${TRANSCRIPT}"
fi

say "configuring: cmake ${CMAKE_ARGS[*]}"
set +e
tee_step ${PROXY_ENV[@]+"${PROXY_ENV[@]}"} cmake "${CMAKE_ARGS[@]}"; CFG_RC=$?
set -e
[ -n "${TRANSCRIPT}" ] && echo "CONFIGURE_RC=${CFG_RC}" >> "${TRANSCRIPT}"
[ "${CFG_RC}" -eq 0 ] || die "configure failed (rc=${CFG_RC})"

say "building targets: ff-head ffkggml _ff_llama-cli _ff_llama-server"
# The portable cache pins LLAMA_BUILD_UI=OFF / LLAMA_USE_PREBUILT_UI=OFF (todo-2-43f), so
# _ff_llama-server builds offline from this clean clone (empty embedded-UI asset table).
[ -n "${TRANSCRIPT}" ] && echo "=== BUILD ===" >> "${TRANSCRIPT}"
set +e
tee_step ${PROXY_ENV[@]+"${PROXY_ENV[@]}"} cmake --build "${BUILD}" -j"$(nproc)" --target ff-head ffkggml _ff_llama-cli _ff_llama-server; BUILD_RC=$?
set -e
[ -n "${TRANSCRIPT}" ] && echo "BUILD_RC=${BUILD_RC}" >> "${TRANSCRIPT}"
[ "${BUILD_RC}" -eq 0 ] || die "build failed (rc=${BUILD_RC})"

HEAD_BIN="$(find "${BUILD}" -name ff-head -type f | head -1)"
KGGML_LIB="$(find "${BUILD}" -name 'libffkggml*' | head -1)"
CLI_BIN="$(find "${BUILD}" -name _ff_llama-cli -type f | head -1)"
SRV_BIN="$(find "${BUILD}" -name _ff_llama-server -type f | head -1)"
[ -x "${HEAD_BIN}" ] || die "ff-head binary not produced"
[ -n "${KGGML_LIB}" ] || die "libffkggml not produced"
[ -x "${CLI_BIN}" ] || die "_ff_llama-cli binary not produced"
[ -x "${SRV_BIN}" ] || die "_ff_llama-server binary not produced"
say "BUILD OK — ff-head: ${HEAD_BIN}"
say "BUILD OK — libffkggml: ${KGGML_LIB}"
say "BUILD OK — _ff_llama-cli: ${CLI_BIN}"
say "BUILD OK — _ff_llama-server: ${SRV_BIN}"

# todo-2-43f gap-fix: clean-checkout empty-table receipt (binary sha + no-embedded-UI proof).
UI_H="$(find "${BUILD}" -path '*tools/ui/ui.h' | head -1)"
SRV_SHA="$(sha256sum "${SRV_BIN}" | cut -d' ' -f1)"
say "_ff_llama-server sha256: ${SRV_SHA}"
if [ -n "${TRANSCRIPT}" ]; then
    {
        echo "=== CLEAN-CHECKOUT EMPTY-TABLE RECEIPT ==="
        echo "_ff_llama-server: ${SRV_BIN}"
        echo "_ff_llama-server sha256: ${SRV_SHA}"
        echo "generated ui.h: ${UI_H}"
        echo "LLAMA_UI_HAS_ASSETS define count (expect 0): $(grep -c LLAMA_UI_HAS_ASSETS "${UI_H}" 2>/dev/null || true)"
        echo "asset-array declaration (expect ,0): $(grep -h 'std::array<llama_ui_asset' "${UI_H}" 2>/dev/null | head -1)"
        echo "no dist.tar.gz/.ui-stamp under build tools/ui (expect empty):"
        find "${BUILD}" -path '*tools/ui/*' \( -name 'dist.tar.gz' -o -name '.ui-stamp' -o -name 'index.html' \) 2>/dev/null | sed 's/^/  FOUND: /' || true
        echo "upstream webui asset strings in binary (expect all 0):"
        for pat in 'loading.html' 'manifest.webmanifest' 'workbox' 'apple-splash'; do
            echo "  ${pat}: $(strings -a "${SRV_BIN}" | grep -cE "${pat}" || true)"
        done
    } >> "${TRANSCRIPT}"
    say "transcript written: ${TRANSCRIPT}"
fi

say "verifying x86-64-v2 ISA baseline across every ELF/object/archive member in ${BUILD}"
"${ISA_CHECK}" --self-test "${BUILD}" \
    || die "portable x86-64-v2 ISA verification failed"

say "ALL CHECKS PASSED — clean clone -> patch -> byte-match -> portable build -> ISA scan"
