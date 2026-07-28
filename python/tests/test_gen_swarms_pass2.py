"""gen_swarms.py pass-2 emission (T13): the head_ghost trio carries
operational.prefill_local=false and the t13 scratch/the-reference-workstation paths, and is otherwise
byte-for-byte the pass-1 topology (same ports, endpoints, placement, experts).
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gen_swarms", REPO_ROOT / "tests" / "integration" / "gen_swarms.py")
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

# A minimal kvs standing in for the real Qwen3.5-MoE header (the fields _metadata reads).
KVS = {
    "general.architecture": "qwen3moe",
    "general.file_type": 15,          # Q4_K_M-ish; _file_type_tag tolerates unknowns
    "qwen3moe.block_count": 40,
    "qwen3moe.embedding_length": 2048,
    "qwen3moe.expert_feed_forward_length": 768,
    "qwen3moe.expert_count": 256,
    "qwen3moe.expert_used_count": 8,
    "__source_path__": "/path/to/scratch/models/src.gguf",
}


def _gate(gate, prefill_local, split_root, strix_root):
    return gs.build_gate(gate, copy.deepcopy(KVS), split_root, strix_root,
                         "expert-box.example", [10, 25], 1, prefill_local=prefill_local)


def test_pass2_sets_prefill_local_false_and_t13_paths():
    for gate in ("21", "22", "23"):
        sw = _gate(gate, False, "/path/to/scratch/splits-t13", "/mnt/storage/ffseam-t12")
        assert sw["operational"]["prefill_local"] is False
        assert f"splits-t13/gate{gate}" in sw["model"]["head_path"]
        assert f"splits-t13/gate{gate}/shards" in sw["model"]["shard_root"]


def test_pass2_topology_identical_to_pass1_except_prefill_flag():
    """Same ports, endpoints, placement rules and expert blocks as pass 1 — only
    operational.prefill_local flips."""
    for gate in ("21", "22", "23"):
        p1 = _gate(gate, True, "/root1", "/strix1")
        p2 = _gate(gate, False, "/root1", "/strix1")
        assert p1["operational"] == {"prefill_local": True}
        assert p2["operational"] == {"prefill_local": False}
        # everything else identical (placement, boxes/transport/ports, metadata, model paths)
        for k in ("placement", "boxes", "swarm_version", "schema_version"):
            assert p1[k] == p2[k], f"gate{gate} {k} differs between passes"
        assert p1["model"] == p2["model"]
    # spot-check the ports are the canonical trio
    sw22 = _gate("22", False, "/r", "/s")
    the-reference-workstation = [n for b in sw22["boxes"] for n in b["nodes"] if n.get("role") == "worker"][0]
    assert the-reference-workstation["transport"]["reop"]["connect"] == "tcp://expert-box.example:5756"


def test_pass2_gate23_5050_split_preserved():
    sw = _gate("23", False, "/r", "/s")
    workers = [n for b in sw["boxes"] for n in b["nodes"] if n.get("role") == "worker"]
    assert len(workers) == 2
    rules = sw["placement"]["rules"]
    intercepts = [r for r in rules if r.get("mode") == "intercept"]
    assert len(intercepts) == 2
    blocks = intercepts[0]["experts"]
    assert blocks[0]["expert_range"] == [0, 127] and blocks[0]["lane"] == "lane-dev"
    assert blocks[1]["expert_range"] == [128, 255] and blocks[1]["lane"] == "lane-the-reference-workstation"
