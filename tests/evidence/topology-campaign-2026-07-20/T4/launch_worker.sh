#!/usr/bin/env bash
set -euo pipefail

T4=/home/user/topo-campaign/T4
BIN=$T4/build/bin
VENV=/home/user/overnight-campaign/venv/bin
RUN=$T4/run
mkdir -p "$RUN"
ulimit -n 65536

if env | grep -q '^FF_KCACHE'; then
    printf 'refusing inherited FF_KCACHE environment\n' >&2
    exit 2
fi

exec env \
    PYTHONPATH="$T4/source/python" \
    FF_KGGML_LIB="$BIN/libffkggml.so" \
    LD_LIBRARY_PATH="$BIN" \
    FF_KGGML_RESIDENCY=prefault \
    FF_CO_RESIDENCY_POLICY=off \
    FF_WITNESS_DETAIL=1 \
    CUDA_VISIBLE_DEVICES='' \
    STATS_OUT="$RUN/worker.stats.json" \
    "$VENV/python" "$T4/ff_worker_witness.py" "$T4/swarm.yaml" worker-box-worker
