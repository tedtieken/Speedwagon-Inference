"""todo-2-23 hit-rate simulation tier assertions (test-plan §2, T-SIM-1/T-SIM-2).

Runs the per-layer LRU replay (tests/integration/t223_hitrate_sim.py) on a SMALL committed
slice of the real ktwind trace (fixtures/ktwind_slice.ndjson) — CI-resident, no GPU, no /path/to/scratch,
no shards. Asserts the eviction premise the ktwind Gini split predicts:
  T-SIM-1  per-layer steady-state hit-rate >> the random baseline (capacity/n_experts).
  T-SIM-2  the per-layer product differs from a deliberately-wrong equal-total global-LRU
           control (proving per-layer, not global, semantics).
The full-trace sweep + evidence is produced by the same module against the real 39,936-record
trace (see tests/evidence/todo-2-23/hitrate-sim/); this is the committed sentinel of the core.
"""
import importlib.util
import pathlib

_REPO = pathlib.Path(__file__).resolve().parents[2]
_SIM = _REPO / "tests" / "integration" / "t223_hitrate_sim.py"
_SLICE = _REPO / "tests" / "integration" / "fixtures" / "ktwind_slice.ndjson"


def _load_sim():
    spec = importlib.util.spec_from_file_location("t223_hitrate_sim", _SIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trace_slice_schema():
    sim = _load_sim()
    records, meta = sim.load_trace(str(_SLICE), 256)
    assert meta["n_records"] == 1500
    assert meta["n_layers"] >= 1
    assert meta["n_routing_decisions"] > 0
    for _layer, flat in records:
        assert all(0 <= e < 256 for e in flat)


def test_tsim1_per_layer_beats_random():
    sim = _load_sim()
    records, _ = sim.load_trace(str(_SLICE), 256)
    for cap in (32, 64):
        stats = sim.per_layer_lru(records, cap, 256)
        random = cap / 256
        # global weighted hit-rate must clear the random baseline by a wide margin.
        tot_h = sum(h for h, _l in stats.values())
        tot_l = sum(l for _h, l in stats.values())
        hit_rate = tot_h / tot_l
        assert hit_rate > 2.0 * random, f"cap={cap}: hit_rate {hit_rate:.3f} !>> random {random:.3f}"
        # every layer with enough traffic must also beat random (per-layer skew, not a global artefact).
        for layer, (h, l) in stats.items():
            if l >= 50:
                assert h / l >= random, f"layer {layer} cap={cap}: {h/l:.3f} < random {random:.3f}"


def test_tsim2_per_layer_differs_from_global_control():
    sim = _load_sim()
    records, meta = sim.load_trace(str(_SLICE), 256)
    cap = 32
    pl = sim.per_layer_lru(records, cap, 256)
    ph = sum(h for h, _l in pl.values())
    plk = sum(l for _h, l in pl.values())
    per_layer_rate = ph / plk
    total_cap = cap * meta["n_layers"]
    gh, gl = sim.global_lru(records, total_cap)
    global_rate = gh / gl
    # The per-layer product must NOT be identical to the equal-total global control (proves the
    # product implements per-layer budgets, not one global pool) and, per the Gini split, should
    # be >= it.
    assert per_layer_rate != global_rate
    assert per_layer_rate >= global_rate - 1e-9
