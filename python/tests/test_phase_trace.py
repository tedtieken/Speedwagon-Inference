import json

from ff_worker.phase_trace import WorkerPhaseTrace


def _clear(monkeypatch):
    for name in (
        "FF_PHASE_TRACE_WORKER_PATH", "FF_PHASE_TRACE_RUN_ID",
        "FF_PHASE_TRACE_REQUEST_FIRST", "FF_PHASE_TRACE_REQUEST_LAST",
        "FF_PHASE_TRACE_TOKEN_IDX", "FF_PHASE_TRACE_DECODE_EVAL_IDX",
        "FF_PHASE_TRACE_CLOCK_DOMAIN",
    ):
        monkeypatch.delenv(name, raising=False)


def test_worker_phase_trace_off_is_file_inert(monkeypatch, tmp_path):
    _clear(monkeypatch)
    path = tmp_path / "must-not-exist.jsonl"
    trace = WorkerPhaseTrace()
    assert not trace.active
    trace.emit("worker_ffn", 10, 20, request_id=1, layer_idx=0,
               span_suffix="off")
    trace.flush()
    assert not path.exists()


def test_worker_phase_trace_selected_record(monkeypatch, tmp_path):
    _clear(monkeypatch)
    path = tmp_path / "worker.jsonl"
    monkeypatch.setenv("FF_PHASE_TRACE_WORKER_PATH", str(path))
    monkeypatch.setenv("FF_PHASE_TRACE_RUN_ID", "unit")
    monkeypatch.setenv("FF_PHASE_TRACE_REQUEST_FIRST", "81")
    monkeypatch.setenv("FF_PHASE_TRACE_REQUEST_LAST", "120")
    monkeypatch.setenv("FF_PHASE_TRACE_TOKEN_IDX", "2")
    monkeypatch.setenv("FF_PHASE_TRACE_DECODE_EVAL_IDX", "1")
    monkeypatch.setenv("FF_PHASE_TRACE_CLOCK_DOMAIN", "monotonic_raw:test")
    trace = WorkerPhaseTrace()
    assert trace.active and trace.enabled(81) and not trace.enabled(80)
    trace.emit("worker_ffn", 100, 125, request_id=81, layer_idx=0,
               span_suffix="ffn", backend="ggml_cpu", n_tokens=1,
               n_assignments=8, graph_reuse=False, allocator_reuse=True)
    trace.emit("worker_ffn", 200, 250, request_id=121, layer_idx=0,
               span_suffix="excluded")
    trace.flush()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["duration_ns"] == 25
    assert row["request_id"] == 81 and row["layer_idx"] == 0
    assert row["graph_reuse"] is False and row["allocator_reuse"] is True
    assert row["clock_domain"] == "monotonic_raw:test"
