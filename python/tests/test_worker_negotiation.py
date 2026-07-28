"""todo-2-33 — unintegrated candidate-to-draft helper tests.

These helpers serve the explicit-endpoint `ff swarm generate` path; the LAN discovery lister has no
production path into them. They prove source-derived endpoint objects and real-validator acceptance,
not Phase-B wizard auto-fill or Phase-C role negotiation. Canonical describe plus Builder remain the
admission gate.
"""

from __future__ import annotations

import time

import pytest

from ff_worker.discovery import decode_advert, encode_advert
from ff.discover import (
    CandidateRoster,
    NegotiationError,
    negotiate_draft_swarm,
    validate_draft,
)

MODEL_FACTS = {
    "hidden_size": 64,
    "ffn_intermediate_size": 96,
    "activation_fn": "silu",
    "activation_dtype": "fp16",
    "weight_dtype_or_quant": "f16",
    "n_layers": 4,
    "n_routed_experts_per_layer": 8,
    "n_shared_experts_per_layer": 0,
    "router_top_k": 2,
    "moe_layers": [1, 2, 3],
}


def _candidate(roster, source_ip, iid, reop=5556):
    data = encode_advert(namespace="default", worker_instance_id=iid, boot_id="b", seq=0,
                         state="ready", management_port=5555, reop_port=reop, preload_port=5557)
    return roster.ingest_datagram(data, source_ip, now=time.monotonic())


def test_two_candidates_produce_a_valid_draft_with_exact_coverage():
    r = CandidateRoster(on_link_networks=("expert-box.example/24",))
    _candidate(r, "expert-box.example", "wi-a")
    _candidate(r, "expert-box.example", "wi-b")
    cands = r.candidates()
    draft = negotiate_draft_swarm(
        cands, model_facts=MODEL_FACTS, identity="Toy@f16",
        head_path="/models/head.gguf_ff", shard_root="/models/shards/",
    )
    # the REAL swarm validator must accept it — discovery never bypasses validation
    result = validate_draft(draft)
    assert result is not None

    # exact, contiguous, gapless expert coverage across the two lanes
    rule = [ru for ru in draft["placement"]["rules"] if ru.get("mode") == "intercept"][0]
    covered = []
    for e in rule["experts"]:
        lo, hi = e["expert_range"]
        covered.extend(range(lo, hi + 1))
    assert sorted(covered) == list(range(8))


def test_endpoints_are_source_derived_not_packet_claimed():
    # A hostile packet cannot redirect the head: endpoints come from the datagram source IP.
    r = CandidateRoster(on_link_networks=("expert-box.example/24",))
    _candidate(r, "expert-box.example", "wi-x")
    draft = negotiate_draft_swarm(
        r.candidates(), model_facts=MODEL_FACTS, identity="Toy@f16",
        head_path="/h.gguf_ff", shard_root="/s/",
    )
    worker_box = [b for b in draft["boxes"] if b["name"].startswith("disc-")][0]
    connect = worker_box["nodes"][0]["transport"]["reop"]["connect"]
    assert connect == "tcp://expert-box.example:5556"


def test_draft_carries_a_visible_insecure_provenance_note():
    r = CandidateRoster(on_link_networks=("expert-box.example/24",))
    _candidate(r, "expert-box.example", "wi-a")
    draft = negotiate_draft_swarm(
        r.candidates(), model_facts=MODEL_FACTS, identity="Toy@f16",
        head_path="/h.gguf_ff", shard_root="/s/",
    )
    assert "UNAUTHENTICATED" in draft["_generated_by"]
    # the cosmetic annotation is stripped before the validator sees it
    validate_draft(draft)


def test_more_workers_than_experts_fails_loud():
    r = CandidateRoster(on_link_networks=("expert-box.example/24",))
    facts = dict(MODEL_FACTS, n_routed_experts_per_layer=1)
    _candidate(r, "expert-box.example", "wi-a")
    _candidate(r, "expert-box.example", "wi-b")
    with pytest.raises(NegotiationError):
        negotiate_draft_swarm(r.candidates(), model_facts=facts, identity="X",
                              head_path="/h", shard_root="/s/")


def test_no_candidates_fails_loud():
    with pytest.raises(NegotiationError):
        negotiate_draft_swarm([], model_facts=MODEL_FACTS, identity="X",
                              head_path="/h", shard_root="/s/")
