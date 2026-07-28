#!/usr/bin/env bash
# quickstart.sh — one-command build bootstrap for the docs/quickstart.md path.
#
# Thin, fail-loud wrapper around the SAME proven steps docs/full-start.md §2 runs
# by hand: materialize the pinned fork, configure+build the release native targets
# with the portable x86-64-v2 cache, self-test the ISA, then sync the Python env.
# It adds no new build logic of its own — every step delegates to an existing,
# reviewed script or the documented cmake invocation.
#
# Run it from a fresh clone's repo root:
#   git clone https://github.com/tedtieken/frankenfence-seam.git && cd frankenfence-seam
#   git switch --track origin/sahltt-dev
#   bash scripts/quickstart.sh
#
# On success the release native targets are under
# cpp/ff_llama.cpp/build-ff-on/bin/ and `uv run --project python ff --help` works.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${REPO_ROOT}/cpp/ff_llama.cpp/build-ff-on"

say() { printf '\nquickstart.sh: %s\n' "$*"; }

say "1/4 materialize the pinned ff_llama.cpp fork (b9867)"
bash "${REPO_ROOT}/scripts/checkout_fork.sh"

say "2/4 configure + build the release native targets (portable x86-64-v2, offline UI)"
cmake -S "${REPO_ROOT}/cpp/ff_llama.cpp" -B "${BUILD}" \
  -C "${REPO_ROOT}/cmake/portable-x86-64-v2.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SPEEDWAGON=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_OPENSSL=OFF
cmake --build "${BUILD}" -j --target \
  ff-head ffkggml llama-tokenize _ff_llama-cli _ff_llama-server

say "3/4 verify the x86-64-v2 ISA baseline (release builds must pass)"
bash "${REPO_ROOT}/scripts/check_x86_64_v2.sh" --self-test "${BUILD}"

say "4/4 sync the Python environment (uv provisions Python 3.12 itself)"
uv sync --project "${REPO_ROOT}/python" --frozen
uv run --project "${REPO_ROOT}/python" ff --help >/dev/null

say "done — native targets under ${BUILD}/bin ; run: uv run --project python ff --help"
