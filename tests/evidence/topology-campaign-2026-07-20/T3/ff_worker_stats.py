#!/usr/bin/env python3
"""si041-witness worker launcher — a HARNESS wrapper (NOT a repo edit) that runs the
real seam Receiver exactly like ff-worker's --from-swarm path, then on shutdown dumps
each lane's cache_stats_json() (the todo-2-31 W1 phase_trace) to STATS_OUT.

Zero fork edits, zero repo edits: this file lives under ~/si041-witness/ and imports the
UNMODIFIED ff_worker package from the frozen-tip repo on PYTHONPATH. The FF_KCACHE_* env
knobs (LAYER_BYTES / RAM_BUDGET_BYTES / PHASE_TRACE) are exported by the shell before launch;
the backend resolves them itself (the same path --kcache-* CLI flags feed).

argv: <swarm.yaml> <node-name>
env : STATS_OUT (required) — where to write the per-lane stats JSON on shutdown.
"""
from __future__ import annotations

import json
import os
import signal
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: ff_worker_stats.py <swarm.yaml> <node-name>", file=sys.stderr)
        return 2
    swarm, node = sys.argv[1], sys.argv[2]
    stats_out = os.environ["STATS_OUT"]

    import zmq  # noqa: F401  (imported for the same deferred-cost reason as cli._run_from_swarm)
    from ff_worker.receiver import Receiver
    from ff_worker.startup import worker_config_from_swarm

    cfg = worker_config_from_swarm(swarm, node)
    receiver = Receiver(cfg)
    receiver.load()
    receiver.bind()

    def _stop(_signum, _frame):
        receiver.request_stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"ff-worker-stats: serving Node {node!r} (box {cfg.worker_box_name!r})",
          file=sys.stderr, flush=True)
    try:
        receiver.serve_forever()
    finally:
        # Dump stats BEFORE close() — close() shuts the lanes down and frees the cache.
        blob = {}
        for lane in receiver.cfg.lanes:
            try:
                blob[lane.name] = lane.backend.cache_stats_json()
            except Exception as e:  # noqa: BLE001 - evidence path, never mask
                blob[lane.name] = f"ERR:{e!r}"
        try:
            with open(stats_out, "w") as fh:
                json.dump(blob, fh, indent=2)
            print(f"ff-worker-stats: wrote {stats_out}", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ff-worker-stats: FAILED to write {stats_out}: {e!r}", file=sys.stderr, flush=True)
        receiver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
