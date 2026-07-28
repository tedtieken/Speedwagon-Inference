#!/usr/bin/env bash
# Durable a-second-box 397B T3 runner. Assumes swarm-a-second-box-t3.yaml and its restamped
# /mnt/storage/head-t3.gguf_ff are already staged.
set -euo pipefail

RUN=/home/user/qwen397b-run
BIN=$RUN/repo/cpp/ff_llama.cpp/build-cuda/bin
VENV=$RUN/venv/bin
SWARM=/home/user/topo-campaign/T3/swarm-a-second-box-t3.yaml
PROMPTS=$RUN/prompts
EV=${EV:-/home/user/topo-campaign/T3/final}
mkdir -p "$EV" /tmp/ffq

cpu_pid=""
gpu_pid=""
monitor_pid=""
stop_all() {
    [[ -z "$monitor_pid" ]] || { kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; }
    [[ -z "$gpu_pid" ]] || kill -TERM "$gpu_pid" 2>/dev/null || true
    [[ -z "$cpu_pid" ]] || kill -TERM "$cpu_pid" 2>/dev/null || true
    for _ in $(seq 1 120); do
        local alive=0
        [[ -z "$gpu_pid" ]] || { kill -0 "$gpu_pid" 2>/dev/null && alive=1 || true; }
        [[ -z "$cpu_pid" ]] || { kill -0 "$cpu_pid" 2>/dev/null && alive=1 || true; }
        [[ "$alive" -eq 0 ]] && break
        sleep 1
    done
    [[ -z "$gpu_pid" ]] || kill -9 "$gpu_pid" 2>/dev/null || true
    [[ -z "$cpu_pid" ]] || kill -9 "$cpu_pid" 2>/dev/null || true
}
trap stop_all EXIT

if env | grep -q '^FF_KCACHE'; then
    printf 'Refusing inherited FF_KCACHE environment; T3 requires whole-set static residency.\n' >&2
    exit 2
fi
rm -f /tmp/ffq/t3-*.sock
sha256sum "$SWARM" "$BIN/ff-head" "$BIN/libffkggml.so" > "$EV/provenance-sha256.txt"

# Load and prefault the complete CPU complement first.
env \
    FF_KGGML_LIB="$BIN/libffkggml.so" \
    LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" \
    FF_KGGML_RESIDENCY=prefault \
    FF_CO_RESIDENCY_POLICY=off \
    STATS_OUT="$EV/cpu.stats.json" \
    CUDA_VISIBLE_DEVICES="" \
    "$VENV/python" "$RUN/ff_worker_stats.py" "$SWARM" a-second-box-cpu \
    > "$EV/cpu.log" 2>&1 </dev/null &
cpu_pid=$!

for _ in $(seq 1 3600); do
    grep -qi 'serving Node' "$EV/cpu.log" && break
    grep -qiE 'out of memory|CUDA error|bad_alloc|Traceback|BackendLoadError|Killed process' "$EV/cpu.log" && exit 3
    kill -0 "$cpu_pid" 2>/dev/null || exit 4
    sleep 1
done
grep -q 'effective":"prefault"' "$EV/cpu.log"
grep -q 'prefaulted_bytes":221242982400' "$EV/cpu.log"

# Whole-set-or-fail CUDA path: deliberately no FF_KCACHE variables or flags.
env \
    FF_KGGML_LIB="$BIN/libffkggml.so" \
    LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" \
    FF_CO_RESIDENCY_POLICY=off \
    STATS_OUT="$EV/gpu.stats.json" \
    CUDA_VISIBLE_DEVICES=0,1 \
    "$VENV/python" "$RUN/ff_worker_stats.py" "$SWARM" a-second-box-gpu \
    > "$EV/gpu.log" 2>&1 </dev/null &
gpu_pid=$!

for _ in $(seq 1 600); do
    grep -qi 'serving Node' "$EV/gpu.log" && break
    grep -qiE 'out of memory|CUDA error|bad_alloc|Traceback|BackendLoadError|Killed process|whole-set-or-fail' "$EV/gpu.log" && exit 5
    kill -0 "$gpu_pid" 2>/dev/null || exit 6
    sleep 1
done
grep -q 'weights resident on device=CUDA1 nbytes_resident=12799180800' "$EV/gpu.log"
! grep -q 'cache ON' "$EV/gpu.log"

run_cell() {
    local tag=$1 prompt_file=$2 n_predict=$3 ubatch=$4 ctx=$5 expected_events=$6 expected_tokens=$7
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
        --n-ubatch "$ubatch" --ctx-size "$ctx" \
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

run_cell smoke pp1.txt 4 512 512 240 4
# SI-048 workaround: expert-level fanout currently requires one token per request.
for rep in 1 2 3; do run_cell "pp512-ub1-r$rep" pp512.txt 1 1 640 30720 1; done
# Preserve three initial and three post-warm decode repetitions.
for rep in 1 2 3 4 5 6; do run_cell "tg32-r$rep" pp1.txt 32 512 512 1920 32; done

stop_all
gpu_pid=""
cpu_pid=""
trap - EXIT
grep -q 'dispatch_witness=' "$EV/gpu.log"
grep -q 'dispatch_witness=' "$EV/cpu.log"
printf 'T3_RUN_COMPLETE\n'
