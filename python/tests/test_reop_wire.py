"""Group 4.4.1 — REOP header codec (test-plan §3.1)."""

from __future__ import annotations

import random

import pytest

from ff_worker.wire import (
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    HEADER_SIZE,
    MAGIC,
    REOP_VERSION,
    VERB_DESCRIBE,
    VERB_EXPERT_COMPUTE,
    VERB_PRELOAD,
    Header,
    pack_header,
    unpack_header,
)
from ff_worker.validation import ReopReject

U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF


def test_header_golden_bytes():
    """Pin the little-endian packed layout against a hand-computed 40-byte hex
    literal. Any format change (field order/width/endianness) fails loudly."""
    h = Header(magic=MAGIC, reop_version=1, header_size=40, verb=2, flags=0,
               wire_quant_scheme=0, activation_dtype=1, request_id=12345,
               layer_idx=3, n_tokens=8, hidden_dim=64, n_assignments=16)
    expected = (
        "52454f50"  # "REOP"
        "0100"      # reop_version = 1
        "2800"      # header_size = 40
        "0200"      # verb = 2
        "0000"      # flags = 0
        "0000"      # wire_quant_scheme = 0
        "0100"      # activation_dtype = 1
        "3930000000000000"  # request_id = 12345
        "03000000"  # layer_idx = 3
        "08000000"  # n_tokens = 8
        "40000000"  # hidden_dim = 64
        "10000000"  # n_assignments = 16
    )
    assert pack_header(h).hex() == expected
    assert unpack_header(bytes.fromhex(expected)) == h


def test_header_roundtrip_boundaries():
    """4.4.1: each verb × each activation_dtype × boundary field values."""
    u32_vals = [0, 1, 8, 512, 8192, U32_MAX - 1, U32_MAX]
    rid_vals = [0, 1, U64_MAX - 1, U64_MAX]
    for verb in (VERB_DESCRIBE, VERB_EXPERT_COMPUTE, VERB_PRELOAD):
        for adt in (DTYPE_BF16, DTYPE_FP16, DTYPE_FP32):
            for u in u32_vals:
                for rid in rid_vals:
                    h = Header(magic=MAGIC, reop_version=REOP_VERSION, header_size=40,
                               verb=verb, flags=0, wire_quant_scheme=0,
                               activation_dtype=adt, request_id=rid, layer_idx=u,
                               n_tokens=u, hidden_dim=u, n_assignments=u)
                    b = pack_header(h)
                    assert len(b) == HEADER_SIZE
                    assert unpack_header(b) == h


def test_header_roundtrip_property():
    """Property leg of 4.4.1: pack→unpack→pack byte-identical over random headers
    (NOT the Cartesian product — test plan §4.4.1 waives it)."""
    rng = random.Random(20260704)
    for _ in range(500):
        h = Header(magic=MAGIC, reop_version=REOP_VERSION, header_size=40,
                   verb=rng.choice((1, 2, 3)), flags=0, wire_quant_scheme=0,
                   activation_dtype=rng.choice((0, 1, 2)),
                   request_id=rng.randint(0, U64_MAX),
                   layer_idx=rng.randint(0, U32_MAX), n_tokens=rng.randint(0, U32_MAX),
                   hidden_dim=rng.randint(0, U32_MAX),
                   n_assignments=rng.randint(0, U32_MAX))
        b1 = pack_header(h)
        b2 = pack_header(unpack_header(b1))
        assert b1 == b2


def test_unpack_rejects_wrong_length():
    """39/41 bytes → bad-header-size (H2 codec leg)."""
    good = pack_header(Header(MAGIC, 1, 40, 2, 0, 0, 1, 0, 0, 1, 64, 1))
    for bad in (good[:39], good + b"\x00"):
        with pytest.raises(ReopReject) as ei:
            unpack_header(bad)
        assert ei.value.reason == "bad-header-size"
