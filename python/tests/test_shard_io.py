"""Group 4.4 shard I/O + backend load (test-plan §3.8 tests 53-59).

Inputs from the synthetic writer — D-024 (synthetic shard writer); geometry from ff_fixtures specs so
swarm cross-checks hold. Shard-metadata assertions read the GGUF header via
gguf-py DIRECTLY (primary source, lesson-10), never via our loader's echo.
Every hard-compat negative names its offending key + shard (lesson-13).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import gguf
from gguf.quants import dequantize

from ff_backends import (
    BackendConfig,
    BackendLoadError,
    ModelMetadata,
    PytorchCpuBackend,
    read_shard,
    read_shard_metadata,
    validate_cross_shard,
    validate_shard_against_model,
)
from synthetic_shards import write_expert_shard

HIDDEN, INTER = 64, 96
IDENTITY = "toy@f16"


def _meta(hidden=HIDDEN, inter=INTER, quant="f16"):
    return ModelMetadata(hidden_size=hidden, ffn_intermediate_size=inter,
                         activation_fn="silu", activation_dtype=torch.float16,
                         quant_scheme=quant, n_experts_per_layer=4)


def _backend(shard_dir, pairs, meta, identity=IDENTITY):
    return PytorchCpuBackend(BackendConfig(
        expert_shard_root=str(shard_dir), expert_assignment=pairs, model_metadata=meta,
        resource_hints={"num_threads": 2}, expected_identity=identity))


def test_read_shard_f16_shapes_and_values(tmp_path):
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, seed=5)
    t = read_shard(sa.path)
    assert set(t) == {"ffn_gate", "ffn_up", "ffn_down"}
    assert tuple(t["ffn_gate"].shape) == (HIDDEN, INTER)
    assert tuple(t["ffn_up"].shape) == (HIDDEN, INTER)
    assert tuple(t["ffn_down"].shape) == (INTER, HIDDEN)
    assert np.array_equal(t["ffn_gate"].numpy(), sa.gate)
    assert np.array_equal(t["ffn_down"].numpy(), sa.down)


def test_read_shard_dequantizes_q8_0(tmp_path):
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="q8_0", identity=IDENTITY, seed=6)
    got = read_shard(sa.path)
    # Primary-source reference: dequantize the raw GGUF tensor ourselves.
    reader = gguf.GGUFReader(sa.path)
    raw = {t.name: t for t in reader.tensors}["ffn_gate"]
    assert raw.tensor_type == gguf.GGMLQuantizationType.Q8_0
    ref = dequantize(raw.data, raw.tensor_type).astype(np.float32)
    assert np.array_equal(got["ffn_gate"].numpy(), ref)
    # And it matches the stored dequantized reference from the writer.
    assert np.array_equal(got["ffn_gate"].numpy(), sa.gate)


def test_shard_alignment_readable(tmp_path):
    # Non-round tensor sizes still read correctly (gguf-py handles §3.2.1 padding).
    sa = write_expert_shard(tmp_path, layer=2, expert=1, hidden=48, inter=96,
                            quant="f16", identity=IDENTITY, seed=7)
    t = read_shard(sa.path)
    assert np.array_equal(t["ffn_gate"].numpy(), sa.gate)


def test_orientation_transposed_dims_handled(tmp_path):
    d_in = tmp_path / "in"
    d_tr = tmp_path / "tr"
    write_expert_shard(d_in, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                       quant="f16", identity=IDENTITY, seed=8, orientation="in_out")
    write_expert_shard(d_tr, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                       quant="f16", identity=IDENTITY, seed=8, orientation="transposed")
    be_in = _backend(d_in, [(1, 0)], _meta()); be_in.load()
    be_tr = _backend(d_tr, [(1, 0)], _meta()); be_tr.load()
    act = torch.randn(2, HIDDEN, dtype=torch.float16)
    ti = torch.tensor([0, 1], dtype=torch.int32)
    ei = torch.tensor([0, 0], dtype=torch.int32)
    w = torch.tensor([1.0, 1.0], dtype=torch.float32)
    out_in = torch.zeros(2, HIDDEN, dtype=torch.float16)
    out_tr = torch.zeros(2, HIDDEN, dtype=torch.float16)
    be_in.compute(act, ti, ei, w, 1, out_in)
    be_tr.compute(act, ti, ei, w, 1, out_tr)
    assert torch.equal(out_in, out_tr)


def test_orientation_square_is_fatal(tmp_path):
    write_expert_shard(tmp_path, layer=1, expert=0, hidden=64, inter=64,
                       quant="f16", identity=IDENTITY, seed=9)
    be = _backend(tmp_path, [(1, 0)], _meta(hidden=64, inter=64))
    with pytest.raises(BackendLoadError) as ei:
        be.load()
    assert "ambiguous" in str(ei.value).lower() or "square" in str(ei.value).lower()


def test_wrong_file_kind_rejected(tmp_path):
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, file_kind="model_head", seed=1)
    meta = read_shard_metadata(sa.path)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(meta, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                     quant_scheme="f16", expected_identity=IDENTITY)
    assert "file_kind" in str(ei.value) and sa.path in str(ei.value)


def test_filename_metadata_mismatch(tmp_path):
    # layer_idx KV != filename N
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, key_layer_idx=5, seed=1)
    m = read_shard_metadata(sa.path)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                     quant_scheme="f16", expected_identity=IDENTITY)
    assert "layer_idx" in str(ei.value)
    # expert_id KV != filename M
    sb = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, key_expert_id=3, seed=1)
    with pytest.raises(BackendLoadError) as ej:
        validate_shard_against_model(read_shard_metadata(sb.path), hidden_size=HIDDEN,
                                     ffn_intermediate_size=INTER, quant_scheme="f16",
                                     expected_identity=IDENTITY)
    assert "expert_id" in str(ej.value)


@pytest.mark.parametrize("knob,swarm,frag", [
    (dict(key_hidden=128), dict(hidden_size=HIDDEN), "hidden_size"),
    (dict(key_inter=200), dict(ffn_intermediate_size=INTER), "ffn_intermediate_size"),
    (dict(key_quant="q4_0"), dict(quant_scheme="f16"), "weight_dtype_or_quant"),
    (dict(identity="other-model"), dict(expected_identity=IDENTITY), "source_model_identity"),
])
def test_hard_key_mismatch_fatal(tmp_path, knob, swarm, frag):
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", seed=1,
                            identity=knob.pop("identity", IDENTITY), **knob)
    m = read_shard_metadata(sa.path)
    kwargs = dict(hidden_size=HIDDEN, ffn_intermediate_size=INTER, quant_scheme="f16",
                  expected_identity=IDENTITY)
    kwargs.update(swarm)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(m, **kwargs)
    assert frag in str(ei.value) and sa.path in str(ei.value)


def test_source_sha256_cross_shard_mismatch_fatal(tmp_path):
    a = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                           quant="f16", identity=IDENTITY, source_sha256="a" * 64, seed=1)
    b = write_expert_shard(tmp_path, layer=1, expert=1, hidden=HIDDEN, inter=INTER,
                           quant="f16", identity=IDENTITY, source_sha256="b" * 64, seed=2)
    metas = [read_shard_metadata(a.path), read_shard_metadata(b.path)]
    with pytest.raises(BackendLoadError) as ei:
        validate_cross_shard(metas)
    assert "source_sha256" in str(ei.value)


def test_mixed_split_id_fatal(tmp_path):
    a = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                           quant="f16", identity=IDENTITY, split_id="1" * 8, seed=1)
    b = write_expert_shard(tmp_path, layer=1, expert=1, hidden=HIDDEN, inter=INTER,
                           quant="f16", identity=IDENTITY, split_id="2" * 8, seed=2)
    metas = [read_shard_metadata(a.path), read_shard_metadata(b.path)]
    with pytest.raises(BackendLoadError) as ei:
        validate_cross_shard(metas)
    assert "split_id" in str(ei.value)


def test_missing_shard_file_fatal_names_path(tmp_path):
    be = _backend(tmp_path, [(1, 0)], _meta())  # nothing written
    with pytest.raises(BackendLoadError) as ei:
        be.load()
    assert "not found" in str(ei.value)
    assert "model-layer-1-expert-0.f16.gguf_ff" in str(ei.value)


def test_unknown_shard_schema_version_fatal(tmp_path):
    # v2 is now ACCEPTED (ff-split v0v9 {1,2}); an unknown version is 3+ (or 0).
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=3, seed=1)
    m = read_shard_metadata(sa.path)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                     quant_scheme="f16", expected_identity=IDENTITY)
    assert "schema" in str(ei.value).lower()


# --- F2 (gap-fix-1): runtime-reader alignment + v2 strictness ----------------
# BOTH readers (this torch shard_io AND the C++ ff::kggml read_shard_specs, whose matching
# negatives are the U-V2-REJECT-* cells in test-ff-kggml-topology.cpp) must give the SAME
# verdict on each of these — the SI-022 reader-divergence fix. Each is a forced-FAIL
# negative; the positive control is test_f2_conformant_v2_shard_ok.


def test_f2a_missing_schema_key_rejected(tmp_path):
    """F2(a): a shard with NO shard_schema_version key is REJECTED (was: Python rejects /
    C++ defaulted to v1 — reader divergence). The key is required at the reader."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, omit_schema=True, seed=1)
    with pytest.raises(BackendLoadError) as ei:
        read_shard_metadata(sa.path)
    assert "shard_schema_version" in str(ei.value)


def test_f2a_wrong_typed_schema_key_rejected(tmp_path):
    """F2(a): a schema key of the WRONG TYPE (string, not u32) is rejected."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_as_string=True,
                            schema_version=2, seed=1)
    with pytest.raises(BackendLoadError) as ei:
        read_shard_metadata(sa.path)
    assert "u32" in str(ei.value) or "schema" in str(ei.value).lower()


def test_f2b_schema2_without_ffn_layout_rejected(tmp_path):
    """F2(b): a schema-2 shard with NO ffn_layout is REJECTED (ffn_layout REQUIRED at v2,
    never read as legacy implicit-separate)."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=2, seed=1)
    m = read_shard_metadata(sa.path)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                     quant_scheme="f16", expected_identity=IDENTITY)
    assert "ffn_layout" in str(ei.value)


def test_f2b_schema1_legacy_without_ffn_layout_ok(tmp_path):
    """F2(b) positive control: a schema-1 LEGACY shard with no ffn_layout stays VALID
    (implicit gated_separate) — the v1 legacy path is preserved for schema-1 only."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=1, seed=1)
    m = read_shard_metadata(sa.path)
    validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                 quant_scheme="f16", expected_identity=IDENTITY)  # no raise


def test_f2c_unexpected_weight_tensor_rejected(tmp_path):
    """F2(c): a gated_separate shard carrying an unexpected fused ffn_gate_up weight is
    REJECTED at the reader (exact inventory — reading only the 3 planes would compute a
    different model than the artifact declares)."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=2,
                            ffn_layout="gated_separate",
                            extra_weight_tensors=("ffn_gate_up",), seed=1)
    with pytest.raises(BackendLoadError) as ei:
        read_shard(sa.path)
    msg = str(ei.value)
    assert "ffn_gate_up" in msg or "unexpected" in msg.lower()


def test_f2d_clamp_key_rejected(tmp_path):
    """F2(d): a shard carrying the reserved clamp axis (compute unwired, SI-028) is
    REJECTED loudly rather than loaded with the key silently ignored."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=2,
                            ffn_layout="gated_separate", swiglu_clamp=7.0,
                            swiglu_clamp_mode="raw_gate_upper", seed=1)
    m = read_shard_metadata(sa.path)
    with pytest.raises(BackendLoadError) as ei:
        validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                     quant_scheme="f16", expected_identity=IDENTITY)
    assert "clamp" in str(ei.value).lower()


def test_f2_conformant_v2_shard_ok(tmp_path):
    """F2 positive control: a conformant schema-2 gated_separate shard (3 planes, no clamp)
    validates AND reads — proving the guards reject the malformation, not the shape."""
    sa = write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                            quant="f16", identity=IDENTITY, schema_version=2,
                            ffn_layout="gated_separate", seed=1)
    m = read_shard_metadata(sa.path)
    validate_shard_against_model(m, hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                                 quant_scheme="f16", expected_identity=IDENTITY)  # no raise
    t = read_shard(sa.path)
    assert set(t) == {"ffn_gate", "ffn_up", "ffn_down"}


def test_backend_lifecycle(tmp_path):
    write_expert_shard(tmp_path, layer=1, expert=0, hidden=HIDDEN, inter=INTER,
                       quant="f16", identity=IDENTITY, seed=1)
    write_expert_shard(tmp_path, layer=1, expert=1, hidden=HIDDEN, inter=INTER,
                       quant="f16", identity=IDENTITY, seed=2)
    be = _backend(tmp_path, [(1, 0), (1, 1)], _meta())
    assert be.ready() is False
    be.load()
    assert be.ready() is True
    d1 = be.describe()
    d2 = be.describe()
    assert d1 == d2  # stable/cacheable
    assert sorted(d1.loaded_experts) == [(1, 0), (1, 1)]
    assert d1.memory_footprint_bytes > 0
    be.shutdown()
    assert be.ready() is False


def test_reader_ignores_extra_non_frankenfence_kvs(tmp_path):
    plain = write_expert_shard(tmp_path / "p", layer=1, expert=0, hidden=HIDDEN,
                               inter=INTER, quant="f16", identity=IDENTITY, seed=1)
    extra = write_expert_shard(tmp_path / "e", layer=1, expert=0, hidden=HIDDEN,
                               inter=INTER, quant="f16", identity=IDENTITY, seed=1,
                               extra_kvs={"general.some_field": "junk",
                                          "custom.random": "ignored"})
    tp = read_shard(plain.path)
    te = read_shard(extra.path)
    for k in ("ffn_gate", "ffn_up", "ffn_down"):
        assert np.array_equal(tp[k].numpy(), te[k].numpy())
    # metadata reads identically (depends only on speedwagon.* keys, OQ4).
    mp, me = read_shard_metadata(plain.path), read_shard_metadata(extra.path)
    assert (mp.hidden_size, mp.source_model_identity) == (me.hidden_size, me.source_model_identity)


# --- 4.2.10 leg 2: a Speedwagon HEAD fed to the shard loader (D9) -----------
# Both must fail with a usable BackendLoadError naming the path — NEVER a raw
# numpy reshape error leaking out of GGUFReader (the lesson-13 fix this exists
# for). See _sahltt/IMPLEMENTATION_DECISIONS.md D-042 (shard head-reject).

def _as_shard_named(head_path, tmp_path):
    """Copy a head to a shard-matching filename so read_shard_metadata gets past
    the filename check and reaches the GGUFReader open / key reads."""
    import shutil
    dst = tmp_path / "model-layer-0-expert-0.q8_0.gguf_ff"
    shutil.copyfile(head_path, dst)
    return dst


def test_shard_io_rejects_head_ghost_unreadable(split_pattern_b, tmp_path):
    # A real head_ghost: stock GGUFReader's eager reshape blows up on the ghost
    # tensor-info; the D9 wrap must convert it to a clean BackendLoadError.
    shard_named = _as_shard_named(split_pattern_b["head"], tmp_path)
    with pytest.raises(BackendLoadError) as ei:
        read_shard_metadata(shard_named)
    msg = str(ei.value)
    assert str(shard_named) in msg
    assert "not readable as an expert shard" in msg
    # The raw numpy error must NOT be the surfaced type.
    assert not isinstance(ei.value, ValueError) or isinstance(ei.value, BackendLoadError)


def test_shard_io_rejects_full_source_named_as_shard(pattern_b, tmp_path):
    # Canonical v0 has no full/prefill head. A complete stock source renamed like a
    # shard is still rejected cleanly for missing shard metadata.
    source, _ = pattern_b
    shard_named = _as_shard_named(source, tmp_path)
    with pytest.raises(BackendLoadError) as ei:
        read_shard_metadata(shard_named)
    assert str(shard_named) in str(ei.value)
