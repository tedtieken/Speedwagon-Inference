#!/usr/bin/env bash
# spillway_besteffort.sh — todo-2-8 gap-fix-1 re-measurement driver.
#
# Two fixes over the pass-1 spillway_cell.sh (kept committed for provenance):
#   1) -no-cnv on EVERY invocation. Pass-1 used llama-completion WITHOUT -no-cnv; a chat
#      template is present, so llama-completion entered CONVERSATION/interactive mode and
#      wrapped the raw prompt in chat-template tokens (witness: "enabling conversation mode",
#      "interactive mode on"). The FF leg runs RAW completion of the 17-tok prompt; -no-cnv
#      restores parity (steady-state decode ms/tok is ~prompt-length-invariant, but we remove
#      the confound rather than argue it away).
#   2) matched-shape BEST-EFFORT sweep. Pass-1's `matched` cell (-ngl 99 + -ot) bled device
#      placement across all 40 layers (KV follows layer device -> RPC; only blk.10/25 weights
#      remote). We give stock RPC its genuine best shot at the 2-of-40 shape via CFG:
#         base      : -ngl 99 -ot 'blk\.(10|25)\.=RPC0' -ot '.*=CPU'   (pass-1 repro)
#         nkvo      : base + -nkvo                        (keep KV cache on CPU)
#         noop      : base + --no-op-offload             (no host-op offload to device)
#         nkvo_noop : base + -nkvo --no-op-offload        (both mitigations)
#      -ngl cannot target non-contiguous blocks 10+25 (llama-model.cpp:1282 places the LAST N
#      layers), so a "small positive -ngl" cannot express the FF shape. Tail-shape cells (-ngl N
#      places the last N ENTRIES of the layer->device map; the output layer is entry n_layer_all,
#      llama-model.cpp:1307 — every RPC tail carries it):
#        ngl2 : -ngl 2 = blk.39 + output layer            (ONE repeating layer + output)
#        ngl3 : -ngl 3 = blk.38 + blk.39 + output layer   (TWO repeating layers + output — the
#               nearest expressible analogue, by repeating-layer count, to "2 layers remote")
#      Neither is the FF shape (wrong layers, whole layers, contiguous tail, output included).
#
# Loader: MLOCK=1 passes --mlock; MLOCK=0 passes NO mlock flag (the stock default is
# use_mlock=false — same as FF's transcript use_mlock=0; that default-default match IS the
# parity, no flag needed either side). n_predict=128 (127 timed decodes).
#
#   REPS=7 WARMUPS=1 MODES="local matched all40 ngl2" CFG=base MLOCK=0 bash spillway_besteffort.sh <out_dir>
set -uo pipefail

OUT="${1:?usage: spillway_besteffort.sh <out_dir>}"
mkdir -p "$OUT"
STOCK=/path/to/stock-b9867
BIN="$STOCK/build-rpc/bin"
MODEL="${MODEL:-/path/to/scratch/models/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf}"
PROMPT="${PROMPT:-/path/to/speedwagon/tests/reference/prompt-set/p4-longdecode.txt}"
REPS="${REPS:-7}"
WARMUPS="${WARMUPS:-1}"
MODES="${MODES:-local matched all40}"
CFG="${CFG:-base}"          # matched-shape config: base|nkvo|noop|nkvo_noop
N_PREDICT="${N_PREDICT:-128}"
CTX="${CTX:-4096}"
NBATCH="${NBATCH:-2048}"
NUBATCH="${NUBATCH:-512}"
THREADS="${THREADS:-16}"
PORT="${PORT:-50647}"
MLOCK="${MLOCK:-1}"         # 1=--mlock, 0=NO mlock flag (stock default use_mlock=false == FF's use_mlock=0)
if [ "$MLOCK" = 1 ]; then LOADER=( --mlock ); else LOADER=( ); fi
INTERCEPT_RE='blk\.(10|25)\.'

die(){ echo "[bestof] FATAL: $*" >&2; exit 1; }
note(){ echo "[bestof $(date +%H:%M:%S)] $*" >&2; }
[ -x "$BIN/llama-completion" ] || die "llama-completion not built"
[ -x "$BIN/ggml-rpc-server" ] || die "ggml-rpc-server not built"
[ -f "$MODEL" ] || die "model absent: $MODEL"
[ -f "$PROMPT" ] || die "prompt absent: $PROMPT"
case "$(readlink -f "$MODEL")" in /path/to/*) : ;; *) die "model not under /path/to/scratch";; esac

CLI_SHA="$(sha256sum "$BIN/llama-completion" | awk '{print $1}')"
SRV_SHA="$(sha256sum "$BIN/ggml-rpc-server" | awk '{print $1}')"
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
STOCK_COMMIT="$(git -C "$STOCK/llama.cpp" rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
PROMPT_TXT="$(tr '\n' ' ' < "$PROMPT")"
RAW="$OUT/raw.jsonl"; [ -f "$RAW" ] || : > "$RAW"

SRV_PAT="ggml-rpc-server -H 127.0.0.1 -p $PORT"
tcp_open(){ (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && { exec 3>&- 3<&-; return 0; }; return 1; }
srv_up(){
  pkill -9 -f "$SRV_PAT" 2>/dev/null || true; sleep 0.5
  setsid "$BIN/ggml-rpc-server" -H 127.0.0.1 -p "$PORT" > "$OUT/rpcsrv.log" 2>&1 &
  local i; for i in $(seq 1 80); do tcp_open && return 0; sleep 0.5; done
  die "rpc-server never accepted on :$PORT"
}
srv_down(){ pkill -9 -f "$SRV_PAT" 2>/dev/null || true; }
cleanup(){ srv_down; pkill -9 -f "llama-completion .*$PORT" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# extra matched-shape flags per CFG
matched_extra(){
  case "$CFG" in
    base)       echo "" ;;
    nkvo)       echo "-nkvo" ;;
    noop)       echo "--no-op-offload" ;;
    nkvo_noop)  echo "-nkvo --no-op-offload" ;;
    *) die "unknown CFG=$CFG" ;;
  esac
}

one_rep(){
  local mode="$1" tag="$2"
  local rdir="$OUT/$mode/$tag"; mkdir -p "$rdir"
  local log="$rdir/llama.log"
  local -a args=( -m "$MODEL" "${LOADER[@]}" -no-cnv
                  -p "$PROMPT_TXT" -n "$N_PREDICT" -c "$CTX" -b "$NBATCH" -ub "$NUBATCH"
                  --no-warmup --no-display-prompt -t "$THREADS" --seed 1 )
  local rpc="none" cfg_used="-"
  case "$mode" in
    local)   args+=( -ngl 0 ) ;;
    matched) srv_up; rpc="127.0.0.1:$PORT"; cfg_used="$CFG"
             args+=( --rpc "$rpc" -ngl 99 -ot "${INTERCEPT_RE}=RPC0[$rpc]" -ot '.*=CPU' )
             # shellcheck disable=SC2046
             args+=( $(matched_extra) ) ;;
    all40)   srv_up; rpc="127.0.0.1:$PORT"; args+=( --rpc "$rpc" -ngl 99 ) ;;
    ngl2)    srv_up; rpc="127.0.0.1:$PORT"; args+=( --rpc "$rpc" -ngl 2 ) ;;
    ngl3)    srv_up; rpc="127.0.0.1:$PORT"; args+=( --rpc "$rpc" -ngl 3 ) ;;
    *) die "unknown mode $mode" ;;
  esac
  { echo "=== spillway-besteffort witness ==="; echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=$mode tag=$tag cfg=$cfg_used";
    echo "stock_commit=$STOCK_COMMIT"; echo "llama_cli_sha256=$CLI_SHA"; echo "rpc_server_sha256=$SRV_SHA";
    echo "model_sha256=$MODEL_SHA"; echo "rpc=$rpc threads=$THREADS n_predict=$N_PREDICT ctx=$CTX mlock=$MLOCK loader=[${LOADER[*]}]";
    echo "argv: llama-completion ${args[*]}"; echo "=== output ==="; } > "$rdir/witness.txt"
  timeout 700 "$BIN/llama-completion" "${args[@]}" </dev/null 2>&1 \
    | stdbuf -oL tr '\r' '\n' \
    | grep --line-buffered -avE '^[[:space:]]*[|/\\.-]*[[:space:]]*$' > "$log"
  local rc=${PIPESTATUS[0]}
  srv_down
  grep -avE '^\s*$' "$log" | tail -90 >> "$rdir/witness.txt"
  local eval_line ptms toks ntok
  eval_line="$(grep -aE 'perf_print:[[:space:]]*eval time' "$log" | grep -av 'prompt eval' | tail -1)"
  ptms="$(echo "$eval_line" | grep -oE '[0-9.]+ ms per token' | grep -oE '[0-9.]+' | head -1)"
  toks="$(echo "$eval_line" | grep -oE '[0-9.]+ tokens per second' | grep -oE '[0-9.]+' | head -1)"
  ntok="$(echo "$eval_line" | grep -oE '/ +[0-9]+ runs' | grep -oE '[0-9]+' | head -1)"
  # cnv-guard: fail loud if conversation mode sneaks back in
  local cnvflag=0; grep -qa 'interactive mode on' "$log" && cnvflag=1
  # F3: rc (+parsed metric) land INLINE in the witness this time, not only in raw.jsonl.
  { echo "=== result ==="; echo "rc=$rc per_token_ms=${ptms:-NA} tok_per_s=${toks:-NA} eval_runs=${ntok:-NA} cnv=$cnvflag";
    echo "(authoritative record: $RAW)"; } >> "$rdir/witness.txt"
  printf '{"driver":"besteffort","mode":"%s","cfg":"%s","tag":"%s","rc":%d,"per_token_ms":%s,"tok_per_s":%s,"eval_runs":%s,"mlock":%s,"cnv":%d,"rpc":"%s"}\n' \
    "$mode" "$cfg_used" "$tag" "$rc" "${ptms:-null}" "${toks:-null}" "${ntok:-null}" "$MLOCK" "$cnvflag" "$rpc" >> "$RAW"
  note "  $mode/$tag cfg=$cfg_used rc=$rc ms/tok=${ptms:-NA} tok/s=${toks:-NA} runs=${ntok:-NA} cnv=$cnvflag"
}

# TAG_OFFSET lets a long cell (matched ~188s/rep) be chunked across several invocations
# (bash-tool 600s cap) while appending unique rep tags to ONE raw.jsonl. Warmup runs only
# when WARMUPS>0 (skip on continuation chunks).
TAG_OFFSET="${TAG_OFFSET:-0}"
note "REPS=$REPS WARMUPS=$WARMUPS MODES='$MODES' CFG=$CFG MLOCK=$MLOCK TAG_OFFSET=$TAG_OFFSET n_predict=$N_PREDICT threads=$THREADS"
for m in $MODES; do for w in $(seq 1 "$WARMUPS"); do one_rep "$m" "warmup$w"; done; done
for cyc in $(seq 1 "$REPS"); do for m in $MODES; do one_rep "$m" "rep$((cyc+TAG_OFFSET))"; done; done
note "done -> $RAW"
