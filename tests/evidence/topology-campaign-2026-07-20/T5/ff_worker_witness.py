#!/usr/bin/env python3
"""Evidence-only production Receiver wrapper for the T5 topology campaign."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from collections import Counter, defaultdict


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: ff_worker_witness.py <swarm.yaml> <node-name>", file=sys.stderr)
        return 2
    swarm, node = sys.argv[1], sys.argv[2]
    stats_out = os.environ["STATS_OUT"]

    from ff_worker.receiver import Receiver
    from ff_worker.startup import worker_config_from_swarm

    cfg = worker_config_from_swarm(swarm, node)
    receiver = Receiver(cfg)
    receiver.load()

    witnesses: dict[str, dict] = {}
    detail_enabled = os.environ.get("FF_WITNESS_DETAIL", "1") != "0"
    for lane in receiver.cfg.lanes:
        backend = lane.backend
        original = backend.compute
        state = {
            "requests": 0,
            "assignments": 0,
            "failures": 0,
            "by_layer": defaultdict(
                lambda: {"requests": 0, "assignments": 0, "k_histogram": Counter()}
            ),
            "compute_ns": [],
            "tuple_sha256": hashlib.sha256(),
        }

        def wrapped(
            activation,
            token_idx,
            expert_indices,
            expert_weights,
            layer_idx,
            out,
            *,
            _original=original,
            _state=state,
        ):
            started = time.perf_counter_ns()
            try:
                _original(
                    activation,
                    token_idx,
                    expert_indices,
                    expert_weights,
                    layer_idx,
                    out,
                )
            except Exception:
                _state["failures"] += 1
                raise
            finally:
                _state["compute_ns"].append(time.perf_counter_ns() - started)
            n_assign = int(token_idx.numel())
            n_tokens = int(activation.shape[0])
            _state["requests"] += 1
            _state["assignments"] += n_assign
            layer = _state["by_layer"][int(layer_idx)]
            layer["requests"] += 1
            layer["assignments"] += n_assign
            if n_tokens == 1:
                layer["k_histogram"][n_assign] += 1
            else:
                counts = Counter(int(x) for x in token_idx.tolist())
                for token in range(n_tokens):
                    layer["k_histogram"][counts.get(token, 0)] += 1
            for tensor in (token_idx, expert_indices, expert_weights):
                _state["tuple_sha256"].update(
                    tensor.contiguous().view(__import__("torch").uint8).numpy()
                )

        if detail_enabled:
            backend.compute = wrapped
        witnesses[lane.name] = {
            "backend": backend,
            "state": state,
            "detail_enabled": detail_enabled,
        }

    def dump_snapshot() -> None:
        blob = {}
        for lane_name, item in witnesses.items():
            backend, state = item["backend"], item["state"]
            description = backend.describe()
            times = sorted(state["compute_ns"])
            by_layer = {
                str(layer): {
                    "requests": values["requests"],
                    "assignments": values["assignments"],
                    "k_histogram": {
                        str(k): n for k, n in sorted(values["k_histogram"].items())
                    },
                }
                for layer, values in sorted(state["by_layer"].items())
            }
            blob[lane_name] = {
                "backend_kind": description.backend_kind,
                "detail_enabled": item["detail_enabled"],
                "requests": state["requests"],
                "assignments": state["assignments"],
                "failures": state["failures"],
                "tuple_sha256": state["tuple_sha256"].hexdigest(),
                "compute_ns": times,
                "by_layer": by_layer,
                "memory_footprint_bytes": description.memory_footprint_bytes,
                "residency": description.residency,
                "dispatch_witness": description.dispatch_witness,
                "cache_stats": backend.cache_stats_json(),
            }
        tmp = stats_out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(blob, fh, indent=2, sort_keys=True)
        os.replace(tmp, stats_out)
        print(f"ff-worker-witness: wrote {stats_out}", file=sys.stderr, flush=True)

    receiver.bind()

    def stop(_signum, _frame):
        receiver.request_stop()

    def snapshot(_signum, _frame):
        dump_snapshot()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGUSR1, snapshot)
    print(
        f"ff-worker-witness: serving Node {node!r} (box {cfg.worker_box_name!r})",
        file=sys.stderr,
        flush=True,
    )
    try:
        receiver.serve_forever()
    finally:
        dump_snapshot()
        receiver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
