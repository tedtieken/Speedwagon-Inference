#!/usr/bin/env bash
# T2 OURS (matched): seam intercepts ALL 60 layers expert-FFN -> ggml_cpu FF-Q4-CPU lane
# (full-resident in system RAM, computed on CPU, worker sees NO GPU). Head dense/attn on
# GPU0. Matches stock ncmoe=60 (all experts on CPU). Delta vs stock = pure seam overhead.
set -uo pipefail
MODE="${1:-full}"          # smoke | full
RUN=/home/user/qwen397b-run
BIN=$RUN/repo/cpp/ff_llama.cpp/build-cuda/bin
VENV=$RUN/venv/bin
SWARM=/home/user/topo-campaign/T2/swarm-a-second-box-cpu.yaml
P=$RUN/prompts
EV=/home/user/topo-campaign/T2/ours
mkdir -p $EV /tmp/ffq

pkill -9 -f ff_worker_stats.py 2>/dev/null; pkill -9 -f "ff-worker" 2>/dev/null; pkill -9 -f ff-head 2>/dev/null
rm -f /tmp/ffq/m.sock /tmp/ffq/r.sock /tmp/ffq/p.sock 2>/dev/null
sleep 2

# --- worker: CPU lane, NO GPU, full-resident (no RAM_BUDGET), phase-trace on ---
export FF_KGGML_LIB=$BIN/libffkggml.so
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}
export FF_KCACHE_PHASE_TRACE=1
export FF_CO_RESIDENCY_POLICY=off   # worker keeps all 16 threads (GPU-head topology)
export STATS_OUT=$EV/ours.stats.json
export CUDA_VISIBLE_DEVICES=""      # worker: no GPU -> proves CPU compute
unset FF_KCACHE_LAYER_BYTES FF_KCACHE_RAM_BUDGET_BYTES
rm -f $STATS_OUT
echo "[ours] worker: ggml_cpu full-resident NO-GPU PHASE_TRACE=1"
nohup $VENV/python $RUN/ff_worker_stats.py $SWARM a-second-box-worker > $EV/worker.log 2>&1 &
WPID=$!
SERV=0
for i in $(seq 1 3600); do
  grep -qiE "serving Node" $EV/worker.log 2>/dev/null && { SERV=1; break; }
  grep -qiE "out of memory|CUDA error|bad_alloc|Traceback|BackendLoadError|Killed process" $EV/worker.log 2>/dev/null && { echo "[ours] WORKER_ERR"; tail -30 $EV/worker.log; kill -9 $WPID 2>/dev/null; exit 2; }
  kill -0 $WPID 2>/dev/null || { echo "[ours] WORKER_DIED"; tail -30 $EV/worker.log; exit 1; }
  sleep 2
done
[ "$SERV" = 1 ] || { echo "[ours] worker never served"; tail -30 $EV/worker.log; kill -9 $WPID 2>/dev/null; exit 1; }
echo "[ours] worker serving pid $WPID"; sleep 3

run_cell() {  # tag ptfile npred ubatch ctx
  local tag=$1 ptf=$2 npred=$3 ub=$4 ctx=$5
  local d=$EV/$tag; mkdir -p $d
  CUDA_VISIBLE_DEVICES=0 OMP_WAIT_POLICY=passive $VENV/ff run --config $SWARM --ff-head $BIN/ff-head \
     --prompt-tokens "$(cat $P/$ptf)" --n-predict $npred --n-ubatch $ub --ctx-size $ctx \
     --threads 4 --threads-batch 4 --co-residency-policy off --omp-wait-policy passive \
     --ack-timeout-ms 3600000 --ready-wait-ms 3600000 --intercept-timeout-ms 600000 \
     --n-gpu-layers 60 \
     --tokens-out $d/tokens.txt --events-out $d/events.jsonl > $d/run.out 2> $d/run.err
  local rc=$?
  local pm=$(grep -oE "PREFILL_MS +[0-9.]+ +prompt_tokens=[0-9]+|PREFILL_MS +[0-9.]+ +[0-9]+" $d/run.err | tail -1)
  local dm=$(grep -oE "DECODE_MS +[0-9.]+ n_predict=[0-9]+ per_token_ms=[0-9.]+" $d/run.err | tail -1)
  local toksha=$(sha256sum $d/tokens.txt 2>/dev/null | cut -d" " -f1)
  local nev=0; [ -f $d/events.jsonl ] && nev=$(wc -l < $d/events.jsonl)
  local sess=$(grep -oE "SESSION mode=[a-z]+ seq_published=[0-9]+ drops=[0-9]+" $d/run.err | tail -1)
  echo "[ours] $tag rc=$rc events=$nev | $pm | $dm | $sess | tok_sha=$toksha" | tee -a $EV/results.txt
}

if [ "$MODE" = "smoke" ]; then
  run_cell smoke pp1.txt 4 512 512
else
  run_cell smoke pp1.txt 4 512 512
  se=$(wc -l < $EV/smoke/events.jsonl 2>/dev/null || echo 0)
  if [ "${se:-0}" -lt 1 ]; then echo "[ours] SMOKE DISPATCH FAILED events=$se — ABORT before expensive cells"; kill -9 $WPID 2>/dev/null; exit 3; fi
  echo "[ours] SMOKE OK events=$se — proceeding"
  run_cell pp512  pp512.txt  1 512 640
  run_cell pp2048 pp2048.txt 1 512 2176
  run_cell dec.r1 pp1.txt 32 512 512
  run_cell dec.r2 pp1.txt 32 512 512
  run_cell dec.r3 pp1.txt 32 512 512
fi

kill -TERM $WPID 2>/dev/null
for i in $(seq 1 60); do [ -s $STATS_OUT ] && break; kill -0 $WPID 2>/dev/null || break; sleep 1; done
sleep 1; kill -9 $WPID 2>/dev/null
echo "[ours] DONE stats=$( [ -s $STATS_OUT ] && echo OK || echo MISSING )"
