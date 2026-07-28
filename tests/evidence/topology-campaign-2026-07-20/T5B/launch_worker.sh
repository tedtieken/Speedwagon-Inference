#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
    printf 'usage: %s NODE\n' "$0" >&2
    exit 2
fi

NODE=$1
T5=/home/user/topo-campaign/T5B
BIN=$T5/build/bin
SWARM=$T5/swarm.yaml
RUN=$T5/run
mkdir -p "$RUN"
ulimit -n 65536

if env | grep -q '^FF_KCACHE'; then
    printf 'refusing inherited FF_KCACHE environment\n' >&2
    exit 2
fi

case "$NODE" in
    a-second-box-gpu1-hottest|a-second-box-gpu2-next)
        VENV=/home/user/qwen397b-run/venv/bin
        CUDA_DEVICES=0,1
        RESIDENCY=
        ;;
    a-second-box-cpu-warm)
        VENV=/home/user/qwen397b-run/venv/bin
        CUDA_DEVICES=
        RESIDENCY=prefault
        ;;
    worker-box-cpu-cold)
        VENV=/home/user/overnight-campaign/venv/bin
        CUDA_DEVICES=
        RESIDENCY=prefault
        ;;
    *)
        printf 'unknown T5 node: %s\n' "$NODE" >&2
        exit 2
        ;;
esac

ENV_ARGS=(
    "PYTHONPATH=$T5/source/python"
    "FF_KGGML_LIB=$BIN/libffkggml.so"
    "LD_LIBRARY_PATH=$BIN"
    "FF_CO_RESIDENCY_POLICY=off"
    "FF_WITNESS_DETAIL=1"
    "CUDA_VISIBLE_DEVICES=$CUDA_DEVICES"
    "STATS_OUT=$RUN/$NODE.stats.json"
)
if [[ -n "$RESIDENCY" ]]; then
    ENV_ARGS+=("FF_KGGML_RESIDENCY=$RESIDENCY")
fi

exec env "${ENV_ARGS[@]}" \
    "$VENV/python" "$T5/ff_worker_witness.py" "$SWARM" "$NODE"
