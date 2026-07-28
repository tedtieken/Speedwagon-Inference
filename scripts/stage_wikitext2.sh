#!/usr/bin/env bash
# stage_wikitext2.sh — stage the wikitext-2-raw-v1 corpus for the PPL/KLD cells (todo-2-22 D-5).
#
# The community-standard perplexity corpus, cited in the upstream tool's own header
# (perplexity.cpp:449). Downloads the zip from the in-source URL, verifies PINNED sha256s
# (zip + wiki.test.raw — pinned below at first staging, 2026-07-13), unpacks to scratch, and
# is IDEMPOTENT (a good staging re-verifies and exits 0 with no re-download).
#
# LICENSING (E-3 posture, honored): wikitext-2 is CC BY-SA 3.0. This SCRIPT + the PINS are
# committed; the CORPUS TEXT is NOT committed to git and lives only under scratch. Unit-test
# fixtures are synthetic (no corpus in CI). Keep the license boundary clean.
#
# Usage: scripts/stage_wikitext2.sh [dest_dir]
#   dest_dir default: /path/to/scratch/corpora/wikitext-2-raw
# Emits PASS:/FAIL: lines; non-zero exit on any verification failure (fail-fast, D-10 posture).
set -uo pipefail

URL="https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
DEST="${1:-/path/to/scratch/corpora/wikitext-2-raw}"

# --- PINS (recorded at first staging 2026-07-13; verified reachable, zip content-length matches) ---
ZIP_SHA256="ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
ZIP_BYTES="4721645"
TEST_SHA256="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
TEST_BYTES="1290590"

fail() { echo "FAIL: $*" >&2; exit 1; }
say()  { echo "[stage-wikitext2] $*"; }

TEST_RAW="${DEST}/wiki.test.raw"

# --- idempotent fast path: staged + sha matches -> done, no re-download ---
if [ -f "${TEST_RAW}" ]; then
  got="$(sha256sum "${TEST_RAW}" | cut -d' ' -f1)"
  if [ "${got}" = "${TEST_SHA256}" ]; then
    say "already staged + sha-verified: ${TEST_RAW}"
    echo "PASS: stage_wikitext2 (verified existing; wiki.test.raw sha256=${got})"
    exit 0
  fi
  say "staged file present but sha mismatch (${got}) — re-staging"
fi

mkdir -p "${DEST}" || fail "cannot mkdir ${DEST}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/wt2.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
ZIP="${TMP}/wikitext-2-raw-v1.zip"

say "downloading ${URL}"
curl -sL -o "${ZIP}" "${URL}" || fail "download failed (network?)"
zbytes="$(wc -c < "${ZIP}" | tr -d ' ')"
[ "${zbytes}" = "${ZIP_BYTES}" ] || fail "zip byte-count ${zbytes} != pinned ${ZIP_BYTES}"
zsha="$(sha256sum "${ZIP}" | cut -d' ' -f1)"
[ "${zsha}" = "${ZIP_SHA256}" ] || fail "zip sha256 ${zsha} != pinned ${ZIP_SHA256}"
say "zip verified (sha256=${zsha}, ${zbytes} bytes)"

# unpack (unzip is absent in-container; python zipfile is hermetic).
python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "${ZIP}" "${TMP}/x" \
  || fail "unzip failed"
SRC="${TMP}/x/wikitext-2-raw"
[ -f "${SRC}/wiki.test.raw" ] || fail "wiki.test.raw missing from the archive"

tsha="$(sha256sum "${SRC}/wiki.test.raw" | cut -d' ' -f1)"
[ "${tsha}" = "${TEST_SHA256}" ] || fail "wiki.test.raw sha256 ${tsha} != pinned ${TEST_SHA256}"
tbytes="$(wc -c < "${SRC}/wiki.test.raw" | tr -d ' ')"
[ "${tbytes}" = "${TEST_BYTES}" ] || fail "wiki.test.raw byte-count ${tbytes} != pinned ${TEST_BYTES}"

# stage all three splits (test is the PPL/KLD corpus; train/valid kept for completeness).
cp -f "${SRC}"/wiki.test.raw "${SRC}"/wiki.valid.raw "${SRC}"/wiki.train.raw "${DEST}/" \
  || fail "copy to ${DEST} failed"

say "staged to ${DEST} (wiki.test.raw sha256=${tsha}, ${tbytes} bytes)"
echo "PASS: stage_wikitext2 (wiki.test.raw sha256=${tsha}; NOT committed — CC BY-SA, scratch only)"
