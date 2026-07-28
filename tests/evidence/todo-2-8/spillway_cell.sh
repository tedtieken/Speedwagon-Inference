#!/usr/bin/env bash
# spillway_cell.sh — todo-2-8 SPILLWAY leg driver.
#
# SPILLWAY = stock llama.cpp's OWN built-in RPC backend (ggml-rpc-server + --rpc offload),
# pinned build /path/to/stock-b9867 @ 152d337f (b9867), GGML_RPC=ON, CPU backend, SAME BOX.
#
# Matched to the FF leg: SAME model (qwen35moe-35b-a3b Q4_K_M), SAME quant, SAME box, SAME
# prompt (p4-longdecode), SAME n_predict, SAME thread budget, SAME stationary config
# (--no-mmap + --mlock, process restart per rep, fresh rpc-server per rep).
#
# ASYMMETRY (documented, part of the finding): FF dispatches routed-expert FFN ONLY for the
# intercepted layers over REOP; stock RPC ships WHOLE LAYERS (attn+ffn+norms) to the remote
# backend. The `matched` mode offloads the SAME layer indices FF intercepts (10,25) so the
# work-shape is as close as RPC can express; `all40` is the natural whole-model spillway mode.
#
# MODES (env MODES, default all three):
#   matched : -ngl 99 + -ot forcing ONLY blk.10 & blk.25 onto RPC0, everything else CPU.
#   all40   : -ngl 99 (all 40 layers -> RPC0) — how spillway is actually used.
#   local   : -ngl 0, NO rpc — pure stock same-box CPU (the no-distribution anchor).
#
# Per-token DECODE latency = llama_perf_context_print "eval time ... ms per token".
# Emits raw.jsonl (one record/rep, argv+shas+rc inside) + summary.txt (mean +/- sd, n).
#
#   REPS=7 MODES="local matched all40" bash spillway_cell.sh <out_dir>
set -uo pipefail

OUT="${1:?usage: spillway_cell.sh <out_dir>}"
mkdir -p "$OUT"
STOCK=/path/to/stock-b9867
BIN="$STOCK/build-rpc/bin"
MODEL="${MODEL:-/path/to/scratch/models/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf}"
PROMPT="${PROMPT:-/path/to/speedwagon/tests/reference/prompt-set/p4-longdecode.txt}"
REPS="${REPS:-7}"
WARMUPS="${WARMUPS:-1}"
MODES="${MODES:-local matched all40}"
N_PREDICT="${N_PREDICT:-256}"
CTX="${CTX:-4096}"
NBATCH="${NBATCH:-2048}"
NUBATCH="${NUBATCH:-512}"
THREADS="${THREADS:-16}"
PORT="${PORT:-50611}"
# Loader config. DEFAULT = mmap (MATCHED to the FF leg: `ff run` loads ff-head with its
# default mmap loader — it does not forward --no-mmap, D-104). NOMMAP=1 runs the standing
# --no-mmap+mlock stationary config as a sensitivity leg (proves decode ms/tok invariance).
NOMMAP="${NOMMAP:-0}"
if [ "$NOMMAP" = 1 ]; then LOADER=( --no-mmap --mlock ); else LOADER=( --mlock ); fi
INTERCEPT_RE='blk\.(10|25)\.'

die(){ echo "[spillway] FATAL: $*" >&2; exit 1; }
note(){ echo "[spillway $(date +%H:%M:%S)] $*" >&2; }
[ -x "$BIN/llama-completion" ] || die "stock llama-cli not built ($BIN/llama-completion)"
[ -x "$BIN/ggml-rpc-server" ] || die "ggml-rpc-server not built"
[ -f "$MODEL" ] || die "model absent: $MODEL"
[ -f "$PROMPT" ] || die "prompt absent: $PROMPT"
case "$(readlink -f "$MODEL")" in /path/to/*) : ;; *) die "model not under /path/to/scratch (ext4)";; esac

CLI_SHA="$(sha256sum "$BIN/llama-completion" | awk '{print $1}')"
SRV_SHA="$(sha256sum "$BIN/ggml-rpc-server" | awk '{print $1}')"
MODEL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
STOCK_COMMIT="$(git -C "$STOCK/llama.cpp" rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
PROMPT_TXT="$(tr '\n' ' ' < "$PROMPT")"
RAW="$OUT/raw.jsonl"; : > "$RAW"
PROMPT_SPINNER='s/[|/\\-]//g'   # llama.cpp load spinner -> noise; strip for the kept transcript

SRV_PAT="ggml-rpc-server -H 127.0.0.1 -p $PORT"
tcp_open(){ (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && { exec 3>&- 3<&-; return 0; }; return 1; }
srv_up(){
  pkill -9 -f "$SRV_PAT" 2>/dev/null || true
  sleep 0.5
  # setsid detaches the server into its own session so the agent Bash-tool group-reaping
  # cannot SIGKILL it mid-rep. Readiness is probed with a bash /dev/tcp connect — `ss` has no
  # netlink permission in this sandbox and silently reports nothing (the false-negative that
  # made earlier runs trap-kill a healthy server). Teardown is by pkill on the exact argv.
  setsid "$BIN/ggml-rpc-server" -H 127.0.0.1 -p "$PORT" > "$OUT/rpcsrv.log" 2>&1 &
  local i; for i in $(seq 1 80); do
    tcp_open && return 0
    sleep 0.5
  done
  die "rpc-server never accepted a connection on :$PORT (see $OUT/rpcsrv.log)"
}
srv_down(){ pkill -9 -f "$SRV_PAT" 2>/dev/null || true; }
cleanup(){ srv_down; pkill -9 -f "llama-completion .*$PORT" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# one rep of one mode -> appends a raw.jsonl record, echoes ms/tok
one_rep(){
  local mode="$1" tag="$2"
  local rdir="$OUT/$mode/$tag"; mkdir -p "$rdir"
  local log="$rdir/llama.log"
  local -a args=( -m "$MODEL" "${LOADER[@]}"
                  -p "$PROMPT_TXT" -n "$N_PREDICT" -c "$CTX" -b "$NBATCH" -ub "$NUBATCH"
                  --no-warmup --no-display-prompt -t "$THREADS" --seed 1 )
  local rpc="none"
  case "$mode" in
    local)   args+=( -ngl 0 ) ;;
    matched) srv_up; rpc="127.0.0.1:$PORT"
             args+=( --rpc "$rpc" -ngl 99 -ot "${INTERCEPT_RE}=RPC0[$rpc]" -ot '.*=CPU' ) ;;
    all40)   srv_up; rpc="127.0.0.1:$PORT"
             args+=( --rpc "$rpc" -ngl 99 ) ;;
    *) die "unknown mode $mode" ;;
  esac
  # house-witness header (argv + shas + rc land INSIDE the kept transcript)
  { echo "=== spillway witness ==="; echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=$mode tag=$tag";
    echo "stock_commit=$STOCK_COMMIT"; echo "llama_cli_sha256=$CLI_SHA"; echo "rpc_server_sha256=$SRV_SHA";
    echo "model_sha256=$MODEL_SHA"; echo "rpc=$rpc threads=$THREADS n_predict=$N_PREDICT ctx=$CTX nommap=$NOMMAP loader=${LOADER[*]}";
    echo "argv: llama-completion ${args[*]}"; echo "=== output ==="; } > "$rdir/witness.txt"
  # inline filter: the --no-mmap load spinner writes \r-updates that balloon a raw log to
  # hundreds of MB. Convert \r->\n and drop spinner-only lines streaming, so the log stays small.
  # PIPESTATUS[0] keeps llama-cli's real rc (not grep's).
  timeout 700 "$BIN/llama-completion" "${args[@]}" </dev/null 2>&1 \
    | stdbuf -oL tr '\r' '\n' \
    | grep --line-buffered -avE '^[[:space:]]*[|/\\.-]*[[:space:]]*$' > "$log"
  local rc=${PIPESTATUS[0]}
  srv_down
  grep -avE '^\s*$' "$log" | tail -80 >> "$rdir/witness.txt"
  # parse decode per-token ms + tok/s from the perf "eval time" line (b9867 label =
  # common_perf_print). Exclude the "prompt eval time" (prefill) line.
  local eval_line ptms toks
  eval_line="$(grep -aE 'perf_print:[[:space:]]*eval time' "$log" | grep -av 'prompt eval' | tail -1)"
  ptms="$(echo "$eval_line" | grep -oE '[0-9.]+ ms per token' | grep -oE '[0-9.]+' | head -1)"
  toks="$(echo "$eval_line" | grep -oE '[0-9.]+ tokens per second' | grep -oE '[0-9.]+' | head -1)"
  local ntok; ntok="$(echo "$eval_line" | grep -oE '/ +[0-9]+ runs' | grep -oE '[0-9]+' | head -1)"
  printf '{"mode":"%s","tag":"%s","rc":%d,"per_token_ms":%s,"tok_per_s":%s,"eval_runs":%s,"rpc":"%s"}\n' \
    "$mode" "$tag" "$rc" "${ptms:-null}" "${toks:-null}" "${ntok:-null}" "$rpc" >> "$RAW"
  note "  $mode/$tag rc=$rc per_token_ms=${ptms:-NA} tok_per_s=${toks:-NA} runs=${ntok:-NA}"
}

note "REPS=$REPS WARMUPS=$WARMUPS MODES='$MODES' n_predict=$N_PREDICT threads=$THREADS"
note "model_sha=$MODEL_SHA stock=$STOCK_COMMIT"
# warmups (per mode), then interleaved cycles so every mode samples the same ambient drift
for m in $MODES; do
  for w in $(seq 1 "$WARMUPS"); do one_rep "$m" "warmup$w"; done
done
for cyc in $(seq 1 "$REPS"); do
  for m in $MODES; do one_rep "$m" "rep$cyc"; done
done

# ---- honest stats (mean +/- sample sd, drop warmups + failed reps) ----
python3 - "$RAW" "$OUT/summary.txt" <<'PY'
import json, sys, statistics as st
raw, out = sys.argv[1], sys.argv[2]
rows=[json.loads(l) for l in open(raw) if l.strip()]
modes=[]
for r in rows:
    if r["mode"] not in modes: modes.append(r["mode"])
L=["todo-2-8 SPILLWAY (stock llama.cpp built-in RPC) — decode ms/tok, honest numbers",
   "reps counted = non-warmup, rc==0, per_token_ms present\n"]
for m in modes:
    v=[r["per_token_ms"] for r in rows
       if r["mode"]==m and not r["tag"].startswith("warmup") and r["rc"]==0 and r["per_token_ms"] is not None]
    if not v:
        L.append(f"{m:9s} NO DATA"); continue
    mean=st.mean(v); sd=st.stdev(v) if len(v)>1 else 0.0
    toks=1000.0/mean if mean else 0
    L.append(f"{m:9s} n={len(v)} mean={mean:.2f} +/- {sd:.2f} ms/tok  ({toks:.2f} tok/s)  "
             f"range[{min(v):.2f},{max(v):.2f}]  reps={[round(x,2) for x in v]}")
open(out,"w").write("\n".join(L)+"\n")
print("\n".join(L))
PY
note "done -> $OUT/summary.txt"
