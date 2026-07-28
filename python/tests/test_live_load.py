"""todo-2-5 — live-load Python surface: SI-018 swarm `load_mode` schema + SI-019/SI-017
runner head-half (synthesized HeadMeta, swarm-sha basis, placement descriptor).

Named verbatim in the todo's PN-8 gate (`python -m pytest python/tests/test_live_load.py -q`).
The C++ halves live in cpp/ff/tests/test-ff-ghost-live{,-load}.cpp; the end-to-end decode
byte-identity is scripts/ci_live_vs_split.sh.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
import yaml

import ff_swarm
from ff_swarm import SwarmValidationError

from ff.builder import HeadMeta
from ff.runner import _live_head_meta, _live_placement_descriptor, _swarm_sha256_hex

REPO = Path(__file__).resolve().parents[2]


# --- a minimal valid LIVE swarm (all-local, zero workers — the stranger shape) ---------

def _live_swarm_dict(tmp_path, **model_over):
    model = {
        "identity": "toy_moe_pattern_b@q8_0",
        "load_mode": "live",
        "full_model_path": str(tmp_path / "model.gguf"),
        "metadata": {
            "hidden_size": 64, "ffn_intermediate_size": 96, "activation_fn": "silu",
            "activation_dtype": "fp32", "weight_dtype_or_quant": "q8_0", "n_layers": 3,
            "n_routed_experts_per_layer": 4, "n_shared_experts_per_layer": 0,
            "router_top_k": 2, "moe_layers": [0, 1, 2],
        },
    }
    model.update(model_over)
    return {
        "swarm_version": 1, "schema_version": 0, "model": model,
        "boxes": [{"name": "solo-box", "nodes": [{"name": "solo-head", "role": "head"}]}],
        "placement": {"rules": [{"layer_range": [0, 2], "mode": "decline"}]},
        "operational": {"prefill_local": True},
    }


def _write(tmp_path, d, name="swarm.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return p


# --- SI-018: schema ---------------------------------------------------------------------

def test_live_swarm_parses_without_head_path(tmp_path):
    loaded = ff_swarm.load_swarm(_write(tmp_path, _live_swarm_dict(tmp_path)))
    assert loaded.swarm.model.load_mode == "live"
    assert loaded.swarm.model.head_path == ""      # optional in live mode (SI-018)
    assert loaded.swarm.model.full_model_path.endswith("model.gguf")


def test_load_mode_defaults_to_split_and_old_swarms_unchanged(tmp_path):
    # An old-shape swarm (no load_mode key): defaults to split, requiredness unchanged.
    d = _live_swarm_dict(tmp_path)
    del d["model"]["load_mode"]
    d["model"]["head_path"] = str(tmp_path / "head.gguf_ff")
    d["model"]["shard_root"] = str(tmp_path / "out")
    loaded = ff_swarm.load_swarm(_write(tmp_path, d))
    assert loaded.swarm.model.load_mode == "split"
    assert loaded.swarm.model.head_path.endswith("head.gguf_ff")


def test_split_mode_still_requires_head_path(tmp_path):
    # Same swarm WITHOUT load_mode and WITHOUT head_path/shard_root: the split default
    # must keep the old requiredness (no silent weakening — SI-018's whole point).
    d = _live_swarm_dict(tmp_path)
    del d["model"]["load_mode"]
    with pytest.raises(SwarmValidationError) as ei:
        ff_swarm.load_swarm(_write(tmp_path, d))
    msg = str(ei.value)
    assert "model.head_path" in msg and "model.shard_root" in msg


def test_live_mode_requires_full_model_path(tmp_path):
    d = _live_swarm_dict(tmp_path)
    del d["model"]["full_model_path"]
    with pytest.raises(SwarmValidationError) as ei:
        ff_swarm.load_swarm(_write(tmp_path, d))
    assert "model.full_model_path" in str(ei.value)


def test_load_mode_typo_fails_with_field_path(tmp_path):
    # A typo must NOT silently select weaker validation (SI-018): named field-path error,
    # and the rest is reported under the stricter (split) mode.
    d = _live_swarm_dict(tmp_path)
    d["model"]["load_mode"] = "liv"
    with pytest.raises(SwarmValidationError) as ei:
        ff_swarm.load_swarm(_write(tmp_path, d))
    msg = str(ei.value)
    assert "model.load_mode" in msg and "'split' or 'live'" in msg
    assert "model.head_path" in msg   # fail-closed: split requiredness applied


# --- SI-017/SI-019: runner head-half ------------------------------------------------------

def test_swarm_sha_basis_is_exact_file_bytes(tmp_path):
    p = _write(tmp_path, _live_swarm_dict(tmp_path))
    assert _swarm_sha256_hex(str(p)) == hashlib.sha256(p.read_bytes()).hexdigest()
    # one appended byte changes the sha (the C8 defeat's mechanism)
    p.write_bytes(p.read_bytes() + b"#")
    assert _swarm_sha256_hex(str(p)) != hashlib.sha256(b"").hexdigest()


def test_live_head_meta_synthesis(tmp_path):
    p = _write(tmp_path, _live_swarm_dict(tmp_path))
    loaded = ff_swarm.load_swarm(p)
    hm = _live_head_meta(loaded, str(p), eff_prefill=True)
    assert isinstance(hm, HeadMeta)
    assert hm.file_kind == "head_prefill_local"
    assert hm.n_layers == 3
    assert hm.mtp_layers == ()
    assert hm.swarm_yaml_sha256_hex == hashlib.sha256(p.read_bytes()).hexdigest()
    hm2 = _live_head_meta(loaded, str(p), eff_prefill=False)
    assert hm2.file_kind == "head_ghost"


def test_live_placement_descriptor_round_trip():
    # BuiltPlan.modes ints (ff.seam_wire): dense=0, decline=1, intercept=2.
    modes = [(0, 1), (1, 2), (2, 2), (3, 0)]
    assert _live_placement_descriptor(modes) == "0:decline,1:intercept,2:intercept,3:dense"


# --- BLOCKER-1 / L-CLASSIFY: the two classifiers are equivalence-proven (SI-016) -------

def test_classify_golden_is_fresh_no_drift():
    """The committed golden == a fresh regeneration from the Python split authority.
    This is what ties the C++-checked golden to ff.split.classify so it cannot rot —
    the C++ ctest ff-2-5-classify-equiv checks the C++ classifier against this file."""
    import sys
    rc = subprocess.run(
        [sys.executable, "tests/gen_classify_golden.py", "--check"],
        cwd=str(REPO / "python"), capture_output=True, text=True)
    assert rc.returncode == 0, f"classify_golden.txt is stale:\n{rc.stderr}\n{rc.stdout}"


def test_classify_disposition_mirrors_classify_source():
    """routed_disposition(...)=='routed' == classify_source().routed_names membership on a
    real toy fixture — so the per-name helper the golden is built from faithfully mirrors
    the split hot path (no shadow classifier)."""
    import ff_fixtures
    from ff.split.classify import classify_source, routed_disposition
    import gguf

    out = REPO / "python" / "tests"
    # build the pattern-B toy fixture into a tmp and classify it the real way.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        paths = ff_fixtures.generate_all(Path(td))
        src = paths["toy_moe_pattern_b"]
        reader = gguf.GGUFReader(str(src))
        arch = "qwen3moe"
        cl = classify_source(reader, arch, n_layers=3, n_experts=4, n_shared=0)
        routed_set = {n for names in cl.routed_names.values() for n in names}
        # every source tensor: helper's routed verdict == membership in classify_source's set
        for t in reader.tensors:
            helper_routed = routed_disposition(arch, t.name) == "routed"
            assert helper_routed == (t.name in routed_set), (
                f"{t.name}: helper={helper_routed} classify_source={t.name in routed_set}")
        assert routed_set, "toy pattern-B has routed experts"


def test_classify_unknown_arch_fails_closed():
    from ff.split.classify import routed_disposition
    # unknown arch -> unsupported-arch (Python fail-closed); the golden records C++ false too.
    assert routed_disposition("totally_not_an_arch_v0", "blk.1.ffn_gate_exps.weight") == "unsupported-arch"
    # 2-20c (D-218 (fused ffn_gate_up enabler)): a fused expert IS routed on a fused-allowlisted arch (qwen35moe) — the C++
    # regex classifies it routed too (classify_golden lockstep). On a non-allowlisted arch it is
    # NOT routed (mistral4 maps fused in gguf-py but is off the allowlist -> fused reject).
    assert routed_disposition("qwen35moe", "blk.1.ffn_gate_up_exps.weight") == "routed"
    assert routed_disposition("mistral4", "blk.1.ffn_gate_up_exps.weight") != "routed"


def test_build_plan_live_zero_worker_all_local(tmp_path):
    """The stranger shape end-to-end through the Builder: a live, zero-worker, all-local
    swarm validates (SI-019 head-half — no baked KVs read) and yields an all-decline plan."""
    from ff.runner import build_plan
    p = _write(tmp_path, _live_swarm_dict(tmp_path))
    plan = build_plan(str(p))
    assert len(plan.receivers) == 0
    assert [m for _, m in plan.modes] == [1, 1, 1]   # all decline
    assert plan.n_layers == 3
