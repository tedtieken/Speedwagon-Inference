"""todo-2-35 — `ff swarm generate` scaffold (reuses inspect facts + negotiate_draft_swarm)."""

from __future__ import annotations

import pytest

from ff.swarmgen import SwarmGenError, _parse_worker, generate_swarm

# realistic toy MoE facts (the shape ff.inspect.inspect_source(...).metadata returns)
_FACTS = {
    "hidden_size": 64, "ffn_intermediate_size": 128, "activation_fn": "silu",
    "activation_dtype": "bf16", "weight_dtype_or_quant": "Q4_K", "n_layers": 4,
    "n_routed_experts_per_layer": 8, "n_shared_experts_per_layer": 0, "router_top_k": 2,
    "moe_layers": [1, 2, 3],
}


class _Inspect:
    metadata = _FACTS


# ── endpoint parsing ────────────────────────────────────────────────────────────────────────
def test_parse_worker_mgmt_only_derives_ports():
    cand = _parse_worker("10.0.0.5:9000")
    a = cand.advert
    assert a.management_port == 9000 and a.reop_port == 9001 and a.preload_port == 9002
    assert a.management_endpoint == "tcp://10.0.0.5:9000"


def test_parse_worker_all_ports():
    a = _parse_worker("host:1:2:3").advert
    assert (a.management_port, a.reop_port, a.preload_port) == (1, 2, 3)


def test_parse_worker_bad_spec():
    with pytest.raises(SwarmGenError):
        _parse_worker("no-ports")


# ── generation (inspect mocked; negotiate + real ff_swarm validator run for real) ───────────
def test_generate_writes_valid_swarm(tmp_path, monkeypatch):
    import ff.swarmgen as sg
    monkeypatch.setattr("ff.inspect.inspect_source", lambda src: _Inspect())
    out = tmp_path / "gen.yaml"
    draft = generate_swarm(source="/x/model.gguf",
                           workers=["10.0.0.5:9000", "10.0.0.6:9000"],
                           out=str(out), head_path="/x/head.gguf_ff",
                           shard_root="/x/shards")
    assert out.exists()
    # the real validator accepted it (generate_swarm calls validate_draft internally)
    assert draft["model"]["metadata"]["n_layers"] == 4
    # reload the written file through the real validator to be sure it round-trips
    import ff_swarm
    ff_swarm.load_swarm(str(out))


def test_generate_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("ff.inspect.inspect_source", lambda src: _Inspect())
    out = tmp_path / "gen.yaml"
    generate_swarm(source="/x/model.gguf", workers=["10.0.0.5:9000"], out=str(out),
                   head_path="/x/head.gguf_ff", shard_root="/x/shards", dry_run=True)
    assert not out.exists()


def test_generate_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr("ff.inspect.inspect_source", lambda src: _Inspect())
    out = tmp_path / "gen.yaml"
    out.write_text("existing", encoding="utf-8")
    with pytest.raises(SwarmGenError) as e:
        generate_swarm(source="/x/model.gguf", workers=["10.0.0.5:9000"], out=str(out),
                       head_path="/x/head.gguf_ff", shard_root="/x/shards")
    assert e.value.exit_code == 6


def test_generate_no_workers(tmp_path, monkeypatch):
    monkeypatch.setattr("ff.inspect.inspect_source", lambda src: _Inspect())
    with pytest.raises(SwarmGenError):
        generate_swarm(source="/x/model.gguf", workers=[], out=str(tmp_path / "g.yaml"),
                       head_path="/x/head.gguf_ff", shard_root="/x/shards")
