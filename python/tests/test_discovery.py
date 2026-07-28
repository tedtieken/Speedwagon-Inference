"""todo-2-33 Phase B — discovery WIRE + candidate roster (spec-v1 §4, §6, AC-10/AC-11).

Deterministic: fake clocks + hand-built datagrams, no real multicast.
"""

from __future__ import annotations

import json
import socket

import pytest

from ff_worker.discovery import (
    CANDIDATE_EXPIRY_S,
    DEFAULT_GROUP,
    DEFAULT_PORT,
    DEFAULT_TTL,
    DiscoveryReject,
    MAX_DATAGRAM,
    MAX_SEQ,
    MAX_VERSION_LIST_ITEMS,
    WorkerAdvertiser,
    decode_advert,
    encode_advert,
    is_on_link,
)
from ff.discover import CandidateRoster, negotiate_draft_swarm


def _pkt(**over):
    base = dict(
        namespace="default", worker_instance_id="wi-1", boot_id="b-1", seq=0, state="ready",
        management_port=5555, reop_port=5556, preload_port=5557,
    )
    base.update(over)
    return encode_advert(**base)


def _roster(**kwargs):
    return CandidateRoster(on_link_networks=("198.51.100.0/24",), **kwargs)


def test_ratified_multicast_constants_are_pinned():
    assert (DEFAULT_GROUP, DEFAULT_PORT, DEFAULT_TTL) == ("239.255.70.70", 8916, 1)


# ── packet round-trip + bounds ──────────────────────────────────────────────────────────────
def test_round_trip_source_derived_endpoints():
    data = _pkt()
    a = decode_advert(data, source_ip="198.51.100.42", now=100.0)
    assert a.worker_instance_id == "wi-1"
    # endpoints are derived from the SOURCE ip + advertised ports — NOT from any packet hostname
    assert a.reop_endpoint == "tcp://198.51.100.42:5556"
    assert a.management_endpoint == "tcp://198.51.100.42:5555"
    assert a.preload_endpoint == "tcp://198.51.100.42:5557"


def test_packet_is_bounded_and_carries_no_hostnames_or_paths():
    data = _pkt()
    assert len(data) <= MAX_DATAGRAM
    obj = json.loads(data.decode())
    # packet-field redirect defense / no-info-leak: ports only, never a host/path/model/shard field
    assert "reop_endpoint" not in obj and "hostname" not in obj
    assert not any(isinstance(v, str) and ("/" in v or "tcp://" in v) for v in obj.values())
    assert set(["management_port", "reop_port", "preload_port"]).issubset(obj)


def test_encode_rejects_oversize(monkeypatch):
    with pytest.raises(ValueError):
        encode_advert(namespace="x" * 5000, worker_instance_id="a", boot_id="b", seq=0,
                      state="ready", management_port=1, reop_port=2, preload_port=3)


@pytest.mark.parametrize("bad_seq", [True, -1, MAX_SEQ + 1])
def test_encode_rejects_non_u64_sequence(bad_seq):
    with pytest.raises(ValueError, match="seq must be a u64"):
        _pkt(seq=bad_seq)


def test_sequence_u64_max_round_trips():
    assert decode_advert(_pkt(seq=MAX_SEQ), "198.51.100.2").seq == MAX_SEQ


# ── rejection matrix (drop-and-count, stable codes) ─────────────────────────────────────────
@pytest.mark.parametrize("mut,code", [
    ({"magic": "NOPE"}, "bad_magic"),
    ({"version": 2}, "bad_version"),
    ({"kind": "head_advert"}, "bad_kind"),
    ({"state": "banana"}, "bad_state"),
    ({"seq": -1}, "bad_range"),
    ({"reop_port": 0}, "bad_range"),
    ({"reop_port": 70000}, "bad_range"),
    ({"expires_ms": 0}, "bad_range"),
    ({"expires_ms": 10 ** 9}, "bad_range"),
])
def test_decode_rejects(mut, code):
    obj = json.loads(_pkt().decode())
    obj.update(mut)
    data = json.dumps(obj).encode()
    with pytest.raises(DiscoveryReject) as e:
        decode_advert(data, source_ip="10.0.0.5", now=1.0)
    assert e.value.code == code


def test_decode_rejects_oversize_and_bad_json():
    with pytest.raises(DiscoveryReject) as e1:
        decode_advert(b"x" * (MAX_DATAGRAM + 1), source_ip="10.0.0.1")
    assert e1.value.code == "oversize"
    with pytest.raises(DiscoveryReject) as e2:
        decode_advert(b"not json", source_ip="10.0.0.1")
    assert e2.value.code == "bad_json"


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("version", True, "bad_version"),
        ("seq", True, "bad_type"),
        ("seq", MAX_SEQ + 1, "bad_range"),
        ("supported_reop_versions", [1] * (MAX_VERSION_LIST_ITEMS + 1), "bad_range"),
        ("supported_reop_versions", [0x1_0000_0000], "bad_range"),
        ("supported_describe_versions", [True], "bad_type"),
        ("capability_digest", 7, "bad_type"),
    ],
)
def test_decode_rejects_bool_version_unbounded_u32_lists_and_bad_digest(field, value, code):
    obj = json.loads(_pkt().decode())
    obj[field] = value
    with pytest.raises(DiscoveryReject) as exc:
        decode_advert(json.dumps(obj).encode(), source_ip="198.51.100.2")
    assert exc.value.code == code


def test_decode_rejects_missing_digest_instead_of_defaulting():
    obj = json.loads(_pkt().decode())
    del obj["capability_digest"]
    with pytest.raises(DiscoveryReject) as exc:
        decode_advert(json.dumps(obj).encode(), source_ip="198.51.100.2")
    assert exc.value.code == "missing_field"


def test_is_on_link_requires_selected_subnet_not_merely_private():
    selected = ("198.51.100.0/24",)
    assert is_on_link("198.51.100.10", selected)
    assert not is_on_link("203.0.113.10", selected)
    assert not is_on_link("10.1.2.3", selected)
    assert not is_on_link("8.8.8.8", selected)
    assert not is_on_link("garbage", selected)


# ── candidate roster: dedupe / replay / restart / expiry / cap ──────────────────────────────
def test_roster_dedupe_and_advance_seq():
    r = _roster()
    assert r.ingest_datagram(_pkt(seq=0), "198.51.100.7", now=1.0) is not None
    assert r.ingest_datagram(_pkt(seq=1), "198.51.100.7", now=1.1) is not None
    assert len(r.candidates(1.2)) == 1  # same identity → one candidate


def test_roster_rejects_replay_within_boot():
    r = _roster()
    r.ingest_datagram(_pkt(seq=5), "198.51.100.7", now=1.0)
    assert r.ingest_datagram(_pkt(seq=5), "198.51.100.7", now=1.1) is None  # <= stored seq
    assert r.ingest_datagram(_pkt(seq=3), "198.51.100.7", now=1.2) is None
    assert r.rejects["replay"] == 2


def test_roster_accepts_restart_new_boot_resets_seq():
    r = _roster()
    r.ingest_datagram(_pkt(seq=9, boot_id="b-1"), "198.51.100.7", now=1.0)
    # a fresh boot_id with seq 0 is a legitimate restart, not a replay
    assert r.ingest_datagram(_pkt(seq=0, boot_id="b-2"), "198.51.100.7", now=1.1) is not None


def test_roster_rejects_replay_of_retired_boot_id():
    r = _roster()
    assert r.ingest_datagram(_pkt(seq=9, boot_id="b-1"), "198.51.100.7", now=1.0)
    assert r.ingest_datagram(_pkt(seq=0, boot_id="b-2"), "198.51.100.7", now=1.1)
    assert r.ingest_datagram(_pkt(seq=10, boot_id="b-1"), "198.51.100.7", now=1.2) is None
    assert r.rejects["retired_boot_replay"] == 1


def test_roster_boot_history_is_bounded_without_early_tombstone_eviction():
    r = _roster(retired_boot_cap=2)
    assert r.ingest_datagram(_pkt(boot_id="a"), "198.51.100.7", now=1.0)
    assert r.ingest_datagram(_pkt(boot_id="b"), "198.51.100.7", now=1.1)
    assert r.ingest_datagram(_pkt(boot_id="c"), "198.51.100.7", now=1.2)
    assert r.ingest_datagram(_pkt(boot_id="d"), "198.51.100.7", now=1.3) is None
    assert r.ingest_datagram(_pkt(boot_id="a"), "198.51.100.7", now=1.4) is None
    assert r.rejects["boot_history_full"] == 1
    assert r.rejects["retired_boot_replay"] == 1


def test_roster_expiry():
    r = _roster(expiry_s=CANDIDATE_EXPIRY_S)
    r.ingest_datagram(_pkt(seq=0), "198.51.100.7", now=100.0)
    assert len(r.candidates(100.0)) == 1
    assert len(r.candidates(100.0 + CANDIDATE_EXPIRY_S + 0.1)) == 0


def test_roster_expires_before_capacity_admission():
    r = _roster(cap=1)
    assert r.ingest_datagram(_pkt(worker_instance_id="old", expires_ms=100),
                             "198.51.100.7", now=1.0)
    assert r.ingest_datagram(_pkt(worker_instance_id="new"),
                             "198.51.100.8", now=1.11)
    assert [candidate.instance_id for candidate in r.candidates(1.11)] == ["new"]
    assert r.rejects["overflow"] == 0


def test_roster_filters_namespace_before_capacity_admission():
    r = _roster(namespace="wanted", cap=1)
    for i in range(20):
        assert r.ingest_datagram(
            _pkt(namespace="other", worker_instance_id=f"noise-{i}"),
            f"198.51.100.{i + 1}",
            now=1.0,
        ) is None
    assert r.ingest_datagram(
        _pkt(namespace="wanted", worker_instance_id="legit"), "198.51.100.42", now=1.0
    )
    assert len(r.candidates(1.0)) == 1
    assert r.rejects["namespace"] == 20
    assert r.rejects["overflow"] == 0


def test_off_namespace_packet_is_rejected_before_expiry_scan(monkeypatch):
    r = _roster(namespace="wanted")
    monkeypatch.setattr(r, "expire", lambda _now=None: pytest.fail("expiry scan must not run"))
    assert r.ingest_datagram(
        _pkt(namespace="other"), "198.51.100.42", now=1.0
    ) is None
    assert r.rejects["namespace"] == 1


def test_roster_rejects_source_outside_selected_interface_subnet():
    r = _roster()
    assert r.ingest_datagram(_pkt(seq=0), "203.0.113.8", now=1.0) is None
    assert r.rejects["not_on_link"] == 1


def test_roster_caps_table_under_flood():
    r = _roster(cap=4)
    for i in range(50):
        r.ingest_datagram(_pkt(worker_instance_id=f"wi-{i}"), f"198.51.100.{i + 1}", now=1.0)
    assert len(r.candidates(1.0)) == 4
    assert r.rejects["overflow"] == 46


# ── advertiser ──────────────────────────────────────────────────────────────────────────────
def test_advertiser_monotonic_seq():
    adv = WorkerAdvertiser(namespace="default", management_port=1, reop_port=2, preload_port=3)
    seqs = [json.loads(adv.next_packet().decode())["seq"] for _ in range(3)]
    assert seqs == [0, 1, 2]


def test_advertiser_binds_and_sends_on_selected_interface(monkeypatch):
    import ff_worker.discovery as discovery

    class _Socket:
        def __init__(self):
            self.options = []
            self.bound = None

        def setsockopt(self, level, option, value):
            self.options.append((level, option, value))

        def bind(self, address):
            self.bound = address

        def close(self):
            pass

    fake = _Socket()
    monkeypatch.setattr(discovery.socket, "socket", lambda *args: fake)
    adv = WorkerAdvertiser(
        namespace="default",
        management_port=1,
        reop_port=2,
        preload_port=3,
        interface_ip="198.51.100.2",
    )
    assert adv.make_socket() is fake
    packed = socket.inet_aton("198.51.100.2")
    assert (socket.IPPROTO_IP, socket.IP_MULTICAST_IF, packed) in fake.options
    assert fake.bound == ("198.51.100.2", 0)
