#!/usr/bin/env bash
# stage_shards.sh — todo-2-3b / plan §3a: stage a shard tree onto /path/to/scratch ext4 for the
# cold/warm A/B, with a MEASUREMENT PREFLIGHT that REJECTS any /models (9p) path.
#
# The deployed kggml worker freads its shards; the lever the harness measures is having
# that cold I/O land on /path/to/scratch ext4 (a real block device), NEVER on the 9p /models mount
# (msize=65536, trans=fd — a network-shaped filesystem whose latency would DOMINATE and
# confound the residency signal). This staging step is the honest stand-in for the
# production /models->/path/to/scratch move: it copies from an EXISTING /path/to/scratch source (we never read
# /models here, never download) to a fresh /path/to/scratch dest, and fails closed if EITHER endpoint
# is 9p or under /models.
#
#   stage_shards.sh <source-shard-tree> <dest-dir>
#
# Exit nonzero (fail-closed) on any preflight violation; on success prints a JSON manifest
# line (source, dest, fs types, file count, bytes) to stdout.
set -euo pipefail

die() { echo "stage_shards: $*" >&2; exit 1; }

[ $# -eq 2 ] || die "usage: stage_shards.sh <source-shard-tree> <dest-dir>"
SRC="$1"; DEST="$2"

[ -d "$SRC" ] || die "source '$SRC' is not a directory"

SRC_ABS="$(readlink -f "$SRC")"       || die "cannot resolve source"
DEST_ABS="$(readlink -f "$DEST" 2>/dev/null || echo "$DEST")"

# --- PREFLIGHT 1: neither endpoint may be under /models (the 9p read-only model mount). ---
case "$SRC_ABS/" in
  /models/*) die "PREFLIGHT REJECT: source '$SRC_ABS' is under /models (9p) — the timed window must never read 9p" ;;
esac
case "$DEST_ABS/" in
  /models/*) die "PREFLIGHT REJECT: dest '$DEST_ABS' is under /models (9p read-only)" ;;
esac

# --- PREFLIGHT 2: neither endpoint may live on a 9p filesystem. NOTE: `stat -f -c %T` reports the
#     9p /models mount as 'v9fs' on this kernel (NOT the literal '9p') — the old `!= "9p"` guard was
#     DEAD. Reject BOTH spellings (9p AND v9fs). ---
src_fs="$(stat -f -c %T "$SRC_ABS")" || die "cannot stat source fs"
case "$src_fs" in 9p|v9fs) die "PREFLIGHT REJECT: source fs is '$src_fs' (9p) — refusing to measure off a network filesystem" ;; esac

# dest may not exist yet: check its nearest existing parent's fs.
probe="$DEST_ABS"
while [ ! -e "$probe" ]; do probe="$(dirname "$probe")"; done
dest_fs="$(stat -f -c %T "$probe")" || die "cannot stat dest fs"
case "$dest_fs" in 9p|v9fs) die "PREFLIGHT REJECT: dest fs is '$dest_fs' (9p) — stage onto ext4 /path/to/scratch only" ;; esac

# --- PREFLIGHT 3: dest must be on /path/to/scratch (the ext4 measurement device by convention). ---
case "$DEST_ABS/" in
  /path/to/*) : ;;
  *) die "PREFLIGHT REJECT: dest '$DEST_ABS' is not under /path/to/scratch (the ext4 measurement device)" ;;
esac

# --- PREFLIGHT 4 (F4): the SOURCE must ALSO be under /path/to/scratch. This staging step is the honest
#     stand-in for the production /models->/path/to/scratch move: it copies an EXISTING /path/to/scratch tree to a fresh
#     /path/to/scratch dest (we never read /models here). A non-/path/to/scratch source (e.g. /tmp, an overlay path) is
#     REJECTED — its filesystem is unverified for the cold-I/O measurement and would let a network/
#     tmpfs-backed tree slip in behind a /path/to/scratch dest. ---
case "$SRC_ABS/" in
  /path/to/*) : ;;
  *) die "PREFLIGHT REJECT: source '$SRC_ABS' is not under /path/to/scratch — stage from an existing /path/to/scratch ext4 tree only (the /models->/path/to/scratch move stand-in never reads a foreign fs)" ;;
esac

echo "stage_shards: preflight OK (src fs=$src_fs, dest fs=$dest_fs) — staging $SRC_ABS -> $DEST_ABS" >&2

mkdir -p "$DEST_ABS"
# cp -a preserves the tree verbatim (the ff-split byte-verbatim contract is untouched).
cp -a "$SRC_ABS/." "$DEST_ABS/"

n_files="$(find "$DEST_ABS" -name '*.gguf_ff' | wc -l | tr -d ' ')"
bytes="$(du -sb "$DEST_ABS" | cut -f1)"
[ "$n_files" -gt 0 ] || die "no .gguf_ff shards landed in dest — staging produced an empty tree"

printf '{"op":"stage","source":"%s","dest":"%s","source_fs":"%s","dest_fs":"%s","n_shards":%s,"bytes":%s}\n' \
    "$SRC_ABS" "$DEST_ABS" "$src_fs" "$dest_fs" "$n_files" "$bytes"
