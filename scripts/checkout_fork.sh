#!/usr/bin/env bash
# checkout_fork.sh — idempotently materialize the ff_llama.cpp fork at the b9867 pin.
#
# Safe to run whether the fork exists or not:
#   * absent  -> full clone, branch ff/v0 at the pin, replay cpp/fork-patches/ff-fork.patch
#   * present -> verify the pin is reachable and HEAD is on ff/v0; never re-clone, never
#                mutate a fork that already carries commits.
#
# Co-existence law: this script NEVER touches /path/to/llama.cpp. It clones a fresh, fully
# independent checkout under cpp/ff_llama.cpp with its own object store and build dirs.
# See _sahltt/IMPLEMENTATION_DECISIONS.md D-002/D-003.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORK_DIR="${REPO_ROOT}/cpp/ff_llama.cpp"
UPSTREAM="https://github.com/ggml-org/llama.cpp.git"
TAG="b9867"
PIN="152d337fadb93c2a099653c4072d5512c92c5bfd"
BRANCH="ff/v0"
PATCH="${REPO_ROOT}/cpp/fork-patches/ff-fork.patch"

verify_pin() {
    local got
    got="$(git -C "${FORK_DIR}" rev-parse "${TAG}^{commit}" 2>/dev/null || true)"
    if [ "${got}" != "${PIN}" ]; then
        echo "checkout_fork: FATAL — tag ${TAG} resolves to '${got}', expected '${PIN}'" >&2
        exit 1
    fi
}

if [ -d "${FORK_DIR}/.git" ]; then
    echo "checkout_fork: fork present at ${FORK_DIR} — verifying (no re-clone)"
    # Make sure the pinned tag is known locally; fetch it if a shallow/older clone lacks it.
    if ! git -C "${FORK_DIR}" rev-parse "${TAG}^{commit}" >/dev/null 2>&1; then
        git -C "${FORK_DIR}" fetch --tags "${UPSTREAM}" "${TAG}" >/dev/null 2>&1 || true
    fi
    verify_pin
    CUR_BRANCH="$(git -C "${FORK_DIR}" branch --show-current)"
    if [ "${CUR_BRANCH}" != "${BRANCH}" ]; then
        echo "checkout_fork: note — current branch is '${CUR_BRANCH}', expected '${BRANCH}'" >&2
    fi
    echo "checkout_fork: pin verified (${TAG} = ${PIN}); branch=${CUR_BRANCH}; HEAD=$(git -C "${FORK_DIR}" rev-parse --short HEAD)"
    exit 0
fi

echo "checkout_fork: fork absent — full clone of ${UPSTREAM}"
git clone "${UPSTREAM}" "${FORK_DIR}"
verify_pin
git -C "${FORK_DIR}" checkout -b "${BRANCH}" "${PIN}"

if [ "$(git -C "${FORK_DIR}" rev-parse HEAD)" != "${PIN}" ]; then
    echo "checkout_fork: FATAL — HEAD after branch is not the pin" >&2
    exit 1
fi

if [ -s "${PATCH}" ]; then
    echo "checkout_fork: replaying ${PATCH}"
    git -C "${FORK_DIR}" apply --index "${PATCH}"
    git -C "${FORK_DIR}" -c user.name="frankenfence" -c user.email="ff@localhost" \
        commit -m "ff/v0: replay cpp/fork-patches/ff-fork.patch (checkout_fork.sh)" >/dev/null
    echo "checkout_fork: patch replayed and committed"
else
    echo "checkout_fork: no patch to replay (${PATCH} absent/empty)"
fi

echo "checkout_fork: done — pin verified (${TAG} = ${PIN}); branch=${BRANCH}; HEAD=$(git -C "${FORK_DIR}" rev-parse --short HEAD)"
