# SPDX-License-Identifier: MIT
# V-6.1 — gen_evidence_packet.py golden test (todo-2-22).
#
# Asserts the four-part evidence packet generator reproduces the committed golden byte-for-byte
# from committed fixture inputs (toy cell.json + toy kld-stats.json). Hermetic — stdlib only,
# no model/corpus. Picked up by ci.sh stage-6 (uv run pytest). Also exercises the JSON stats
# path and the DECLARED-DEFERRED parts-1/2 rendering.
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
GEN = REPO / "scripts" / "report" / "gen_evidence_packet.py"
FIX = REPO / "scripts" / "report" / "tests" / "fixtures"


def _load_gen():
    spec = importlib.util.spec_from_file_location("gen_evidence_packet", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generator_matches_golden(tmp_path):
    gen = _load_gen()
    out = tmp_path / "packet.md"
    rc = gen.main(["--cell", str(FIX / "toy-cell.json"), "--out", str(out)])
    assert rc == 0
    produced = out.read_text()
    golden = (FIX / "golden-packet.md").read_text()
    assert produced == golden, "generator output drifted from the committed golden packet.md"


def test_below_floor_suppresses_stats(tmp_path):
    gen = _load_gen()
    cell = FIX / "toy-cell.json"
    import json
    c = json.loads(cell.read_text())
    stats = {"schema": "ff-kld-stats/v1", "n": 40, "below_floor": True, "n_chunk": 1, "scored_per_chunk": 255}
    text = gen.build_packet(c, stats)
    assert "statistics suppressed" in text
    # posture + config identity sections still render even below the floor.
    assert "§0 Configuration identity" in text and "§5 Posture" in text
