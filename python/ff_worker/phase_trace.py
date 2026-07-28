"""Bounded, opt-in worker phase tracing for todo-2-38.

Tracing is entirely inert unless ``FF_PHASE_TRACE_WORKER_PATH`` is set.  Selected
records remain in memory and are written after the selected request range, so
file I/O is outside the measured critical path.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


class WorkerPhaseTrace:
    def __init__(self) -> None:
        self.path = os.environ.get("FF_PHASE_TRACE_WORKER_PATH", "")
        self.run_id = os.environ.get("FF_PHASE_TRACE_RUN_ID", "")
        self.first = int(os.environ.get("FF_PHASE_TRACE_REQUEST_FIRST", "0"))
        self.last = int(os.environ.get("FF_PHASE_TRACE_REQUEST_LAST", "0"))
        self.token_idx = int(os.environ.get("FF_PHASE_TRACE_TOKEN_IDX", "-1"))
        self.decode_eval_idx = int(os.environ.get("FF_PHASE_TRACE_DECODE_EVAL_IDX", "-1"))
        self.clock_domain = os.environ.get("FF_PHASE_TRACE_CLOCK_DOMAIN", "monotonic_raw")
        self._records: list[dict] = []
        self._lock = threading.Lock()
        self._flushed = False

    @property
    def active(self) -> bool:
        return bool(self.path and self.run_id and self.first > 0 and self.last >= self.first)

    def enabled(self, request_id: int) -> bool:
        return self.active and self.first <= request_id <= self.last

    @staticmethod
    def now_ns() -> int:
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)

    def emit(self, phase: str, start_ns: int, end_ns: int, *, request_id: int,
             layer_idx: int, span_suffix: str, parent_span_id: str | None = None,
             backend: str | None = None, n_tokens: int | None = None,
             n_assignments: int | None = None, bytes_: int | None = None,
             direction: str | None = None, src_backend: str | None = None,
             dst_backend: str | None = None, graph_reuse: bool | None = None,
             allocator_reuse: bool | None = None, success: bool = True,
             detail: str | None = None) -> None:
        if not self.enabled(request_id):
            return
        tid = threading.get_native_id()
        rec = {
            "schema_version": 1,
            "run_id": self.run_id,
            "path": "seam",
            "phase": phase,
            "span_id": f"worker-{request_id}-{span_suffix}",
            "parent_span_id": parent_span_id,
            "request_id": request_id,
            "layer_idx": layer_idx,
            "token_idx": self.token_idx,
            "decode_eval_idx": self.decode_eval_idx,
            "clock_domain": self.clock_domain,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": end_ns - start_ns,
            "pid": os.getpid(),
            "tid": tid,
            "cpu_core": None,
            "backend": backend,
            "n_tokens": n_tokens,
            "n_assignments": n_assignments,
            "bytes": bytes_,
            "direction": direction,
            "src_backend": src_backend,
            "dst_backend": dst_backend,
            "device": None,
            "stream": None,
            "api": None,
            "graph_reuse": graph_reuse,
            "allocator_reuse": allocator_reuse,
            "success": success,
            "rc": 0 if success else 1,
            "retry_count": 0,
            "detail": detail,
        }
        with self._lock:
            self._records.append(rec)

    def flush(self) -> None:
        if not self.active:
            return
        with self._lock:
            if self._flushed:
                return
            records = list(self._records)
            self._flushed = True
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")


TRACE = WorkerPhaseTrace()
