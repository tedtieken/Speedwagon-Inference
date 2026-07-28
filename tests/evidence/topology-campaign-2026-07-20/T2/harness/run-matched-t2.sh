#!/usr/bin/env bash
# Durable T2 runner produced after the 2026-07-20 a-second-box campaign.
# Corrects the staged runner's ngl=60 mismatch, strict-gates every cell, and
# preserves one GPU trace plus raw stdout/stderr/tokens/events per repetition.
set -euo pipefail

RUN=/home/user/qwen397b-run
BIN=$RUN/repo/cpp/ff_llama.cpp/build-cuda/bin
VENV=$RUN/venv/bin
SWARM=/home/user/topo-campaign/T2/swarm-a-second-box-cpu.yaml
PROMPTS=$RUN/prompts
EV=${EV:-/home/user/topo-campaign/T2/matched-final}
mkdir -p "$EV" /tmp/ffq

worker_pid=""
monitor_pid=""
stop_all() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    if [[ -n "$worker_pid" ]]; then
        kill -TERM "$worker_pid" 2>/dev/null || true
        for _ in $(seq 1 120); do
            kill -0 "$worker_pid" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$worker_pid" 2>/dev/null || true
    fi
}
trap stop_all EXIT

rm -f /tmp/ffq/m.sock /tmp/ffq/r.sock /tmp/ffq/p.sock
rm -f "$EV/worker.log" "$EV/worker.pid" "$EV/ours.stats.json"
sha256sum "$BIN/ff-head" "$BIN/libffkggml.so" > "$EV/binary-sha256.txt"

env \
    FF_KGGML_LIB="$BIN/libffkggml.so" \
    LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" \
    FF_CO_RESIDENCY_POLICY=off \
    STATS_OUT="$EV/ours.stats.json" \
    CUDA_VISIBLE_DEVICES="" \
    "$VENV/python" "$RUN/ff_worker_stats.py" "$SWARM" a-second-box-worker \
    > "$EV/worker.log" 2>&1 </dev/null &
worker_pid=$!
printf '%s\n' "$worker_pid" > "$EV/worker.pid"

for _ in $(seq 1 3600); do
    grep -qi "serving Node" "$EV/worker.log" && break
    if grep -qiE "out of memory|CUDA error|bad_alloc|Traceback|BackendLoadError|Killed process" "$EV/worker.log"; then
        printf 'worker failed during load\n' >&2
        exit 2
    fi
    kill -0 "$worker_pid" 2>/dev/null || { printf 'worker died during load\n' >&2; exit 3; }
    sleep 1
done
grep -qi "serving Node" "$EV/worker.log" || { printf 'worker readiness timeout\n' >&2; exit 4; }
grep -q "ggml_cpu: load_cfg" "$EV/worker.log"
! grep -q "ggml_cuda: load_cfg" "$EV/worker.log"

run_cell() {
    local tag=$1 prompt_file=$2 n_predict=$3 ctx=$4 expected_events=$5 expected_tokens=$6
    local d="$EV/$tag"
    local prompt
    mkdir -p "$d"
    rm -f "$d"/*
    prompt="$(<"$PROMPTS/$prompt_file")"

    (
        while :; do
            printf '%s,' "$(date -Ins)"
            nvidia-smi --query-gpu=index,memory.used,utilization.gpu,utilization.memory \
                --format=csv,noheader,nounits | tr '\n' ';'
            printf '\n'
            sleep 1
        done
    ) > "$d/gpu.csv" 2>&1 &
    monitor_pid=$!

    set +e
    CUDA_VISIBLE_DEVICES=0 OMP_WAIT_POLICY=passive "$VENV/ff" run \
        --config "$SWARM" --ff-head "$BIN/ff-head" \
        --prompt-tokens "$prompt" --n-predict "$n_predict" \
        --n-ubatch 512 --ctx-size "$ctx" \
        --threads 16 --threads-batch 16 \
        --co-residency-policy off --omp-wait-policy passive \
        --ack-timeout-ms 3600000 --ready-wait-ms 3600000 \
        --intercept-timeout-ms 600000 --n-gpu-layers 99 \
        --tokens-out "$d/tokens.txt" --events-out "$d/events.jsonl" \
        > "$d/run.out" 2> "$d/run.err"
    local rc=$?
    set -e

    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    monitor_pid=""
    printf '%s\n' "$rc" > "$d/rc.txt"

    python3 - "$d" "$expected_events" "$expected_tokens" <<'PY'
from pathlib import Path
import sys

d = Path(sys.argv[1])
expected_events = int(sys.argv[2])
expected_tokens = int(sys.argv[3])
rc = int((d / "rc.txt").read_text())
tokens = (d / "tokens.txt").read_text().splitlines()
events = (d / "events.jsonl").read_text().splitlines()
err = (d / "run.err").read_text(errors="replace")
out = (d / "run.out").read_text(errors="replace")
assert rc == 0
assert len(tokens) == expected_tokens
assert len(events) == expected_events
assert f"SESSION mode=wire seq_published={expected_events} drops=0" in err
assert "session complete" in out
PY
}

run_cell smoke pp1.txt 4 512 240 4
for rep in 1 2 3; do run_cell "pp512-r$rep" pp512.txt 1 640 60 1; done
for rep in 1 2 3; do run_cell "tg32-r$rep" pp1.txt 32 512 1920 32; done

# Trigger the EXIT trap now so shutdown witnesses are flushed before success.
stop_all
worker_pid=""
trap - EXIT
grep -q 'dispatch_witness=' "$EV/worker.log"
printf 'T2_RUN_COMPLETE\n'
