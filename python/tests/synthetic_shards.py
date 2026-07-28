"""Test-only synthetic ff-split expert shard writer.

hld §8 D8; D-024 (synthetic shard writer).

Writes spec-conformant shards using the fork-tree gguf-py's stock writer:
filename ``model-layer-{N}-expert-{M}.{quant}.gguf_ff`` (ff_split §3.2, lowercase
quant tag), tensors ``ffn_gate``/``ffn_up``/``ffn_down``, and ALL 14
``speedwagon.*`` keys (§3.2.2, hld §7). Anchored to the spec TEXT only — never
ff_fixtures (todo-4's shipped read-only surface) and never todo-5 code. T8/T12
integration proves the real ff-split pipeline (recorded 4.4.x boundary).

Knobs produce each §7 negative (wrong file_kind, mismatched key, mixed split_id,
filename↔metadata mismatch, transposed orientation, bad schema).

Tensor orientation: by default ``ffn_gate``/``ffn_up`` are written numpy
``(hidden, inter)`` and ``ffn_down`` numpy ``(inter, hidden)`` — the layout the
backend uses directly for ``act[N,hidden] @ W``. ``orientation="transposed"``
writes the (out,in) transpose; the backend's D6 orientation logic must recover
identical weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import gguf
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize, quantize

from ff_backends.shard_io import (
    K_ACTIVATION_FN,
    K_EXPERT_ID,
    K_FF_SPLIT_VERSION,
    K_FFN_INTER,
    K_FFN_LAYOUT,
    K_FILE_KIND,
    K_GGUF_PY_VERSION,
    K_HIDDEN,
    K_LAYER_IDX,
    K_SCHEMA,
    K_SOURCE_IDENTITY,
    K_SOURCE_SHA256,
    K_SPLIT_ID,
    K_SWARM_SHA256,
    K_SWIGLU_CLAMP,
    K_SWIGLU_CLAMP_MODE,
    K_WEIGHT_QUANT,
)

_U32 = gguf.GGUFValueType.UINT32
_STR = gguf.GGUFValueType.STRING
_F32 = gguf.GGUFValueType.FLOAT32
_QTYPE = {"f16": GGMLQuantizationType.F16, "q8_0": GGMLQuantizationType.Q8_0,
          "f32": GGMLQuantizationType.F32}


@dataclass
class ShardArrays:
    """The logical (hidden-major) float32 weights + the written path."""
    path: str
    gate: np.ndarray   # [hidden, inter]
    up: np.ndarray     # [hidden, inter]
    down: np.ndarray   # [inter, hidden]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _add_tensor(writer, name, arr_f32, quant):
    """Add one tensor at the requested storage dtype; return what dequantize
    would recover (so callers can build an exact reference)."""
    qt = _QTYPE[quant]
    if qt == GGMLQuantizationType.F32:
        writer.add_tensor(name, arr_f32.astype(np.float32))
        return arr_f32.astype(np.float32)
    if qt == GGMLQuantizationType.F16:
        writer.add_tensor(name, arr_f32.astype(np.float16))
        return arr_f32.astype(np.float16).astype(np.float32)
    q = quantize(arr_f32.astype(np.float32), qt)
    writer.add_tensor(name, q, raw_dtype=qt)
    return dequantize(q, qt).astype(np.float32)


def write_expert_shard(
    out_dir,
    *,
    layer: int,
    expert: int,
    hidden: int,
    inter: int,
    quant: str = "f16",
    activation_fn: str = "silu",
    # todo-2-20g gap-fix-1 (G1): compute_request fatals an inadmissible/absent source arch on BOTH legs
    # (never assume an arch). Real ff-split shards carry the SOURCE model's general.architecture
    # (GGUFWriter(path, ctx.arch)); synthetic shards must too — the old "ff_expert_shard" placeholder is
    # not an admitted arch and now fails loud at dispatch. qwen3moe = the admitted neutral default.
    arch: str = "qwen3moe",
    identity: str = "toy@f16",
    split_id: str = "00000000-0000-0000-0000-000000000000",
    source_sha256: str = "0" * 64,
    swarm_yaml_sha256: str = "1" * 64,
    ff_split_version: str = "v0",
    gguf_py_version: str = "b9867",
    seed: int = 0,
    orientation: str = "in_out",
    # negative knobs — override the KV independently of filename/reality:
    file_kind: str = "expert_shard",
    schema_version: int = 1,
    key_layer_idx=None,
    key_expert_id=None,
    key_hidden=None,
    key_inter=None,
    key_quant=None,
    filename_quant=None,
    extra_kvs=None,
    # v2 / F2 reader-alignment negatives (gap-fix-1):
    omit_schema: bool = False,       # write NO shard_schema_version key at all
    schema_as_string: bool = False,  # write the schema key as a STRING (wrong type)
    ffn_layout: str | None = None,   # write speedwagon.ffn_layout (v2 REQUIRED at schema 2)
    ungated: bool = False,           # 2-20b: UNGATED layout — emit ONLY ffn_up/ffn_down (no gate)
    extra_weight_tensors=(),         # extra weight tensor names (e.g. "ffn_gate_up") -> unexpected
    swiglu_clamp: float | None = None,     # reserved clamp axis (compute unwired -> reject)
    swiglu_clamp_mode: str | None = None,  # reserved clamp mode
    # SI-056 dual-read: which metadata namespace to EMIT. Default is the new one
    # (speedwagon.); pass "frankenfence." to forge a legacy-namespace shard for
    # dual-read coverage. Only remaps the speedwagon.* keys the writer adds.
    key_namespace: str = "speedwagon.",
) -> ShardArrays:
    """Write one expert shard; return the logical float32 weights + path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname_quant = filename_quant if filename_quant is not None else quant
    path = out_dir / f"model-layer-{layer}-expert-{expert}.{fname_quant}.gguf_ff"

    rng = _rng(seed)
    gate = (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32)
    up = (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32)
    down = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32)

    if orientation == "in_out":
        w_gate, w_up, w_down = gate, up, down
    elif orientation == "transposed":
        w_gate, w_up, w_down = gate.T.copy(), up.T.copy(), down.T.copy()
    else:  # pragma: no cover
        raise ValueError(f"unknown orientation {orientation!r}")

    writer = gguf.GGUFWriter(path, arch)
    # SI-056: remap the canonical speedwagon.* keys to the requested namespace.
    _k = lambda key: (key_namespace + key[len("speedwagon."):]
                      if key.startswith("speedwagon.") else key)
    try:
        if not omit_schema:
            if schema_as_string:
                writer.add_key_value(_k(K_SCHEMA), str(schema_version), _STR)  # wrong type (F2(a))
            else:
                writer.add_key_value(_k(K_SCHEMA), int(schema_version), _U32)
        # 2-20b: an ungated shard defaults its layout key to "ungated" (the writer emits only
        # ffn_up/ffn_down below); an explicit ffn_layout still wins (negative-knob override).
        eff_ffn_layout = ffn_layout if ffn_layout is not None else ("ungated" if ungated else None)
        if eff_ffn_layout is not None:
            writer.add_key_value(_k(K_FFN_LAYOUT), str(eff_ffn_layout), _STR)
        if swiglu_clamp is not None:
            writer.add_key_value(_k(K_SWIGLU_CLAMP), float(swiglu_clamp), _F32)
        if swiglu_clamp_mode is not None:
            writer.add_key_value(_k(K_SWIGLU_CLAMP_MODE), str(swiglu_clamp_mode), _STR)
        writer.add_key_value(_k(K_FILE_KIND), str(file_kind), _STR)
        writer.add_key_value(_k(K_FF_SPLIT_VERSION), str(ff_split_version), _STR)
        writer.add_key_value(_k(K_SPLIT_ID), str(split_id), _STR)
        writer.add_key_value(_k(K_GGUF_PY_VERSION), str(gguf_py_version), _STR)
        writer.add_key_value(_k(K_SOURCE_IDENTITY), str(identity), _STR)
        writer.add_key_value(_k(K_SOURCE_SHA256), str(source_sha256), _STR)
        writer.add_key_value(_k(K_SWARM_SHA256), str(swarm_yaml_sha256), _STR)
        writer.add_key_value(_k(K_LAYER_IDX), int(layer if key_layer_idx is None else key_layer_idx), _U32)
        writer.add_key_value(_k(K_EXPERT_ID), int(expert if key_expert_id is None else key_expert_id), _U32)
        writer.add_key_value(_k(K_WEIGHT_QUANT), str(quant if key_quant is None else key_quant), _STR)
        writer.add_key_value(_k(K_HIDDEN), int(hidden if key_hidden is None else key_hidden), _U32)
        writer.add_key_value(_k(K_FFN_INTER), int(inter if key_inter is None else key_inter), _U32)
        writer.add_key_value(_k(K_ACTIVATION_FN), str(activation_fn), _STR)
        # Extra non-speedwagon.* KVs (OQ4 guard: read_shard must ignore them).
        for k, v in (extra_kvs or {}).items():
            writer.add_key_value(k, str(v), _STR)

        rec_gate = None if ungated else _add_tensor(writer, "ffn_gate", w_gate, quant)
        rec_up = _add_tensor(writer, "ffn_up", w_up, quant)
        rec_down = _add_tensor(writer, "ffn_down", w_down, quant)
        # Unexpected extra weight tensors (F2(c) exact-inventory negative): a fused
        # ffn_gate_up smuggled beside the 3 gated_separate planes must be rejected.
        for ename in extra_weight_tensors:
            _add_tensor(writer, ename, (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32), quant)

        writer.write_header_to_file(path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()

    # Recover the logical (hidden-major) weights the backend will see, at the
    # exact stored precision, for an exact test reference.
    if orientation == "transposed":
        lg = None if rec_gate is None else rec_gate.T
        lu, ld = rec_up.T, rec_down.T
    else:
        lg, lu, ld = rec_gate, rec_up, rec_down
    return ShardArrays(path=str(path),
                       gate=None if lg is None else np.ascontiguousarray(lg),
                       up=np.ascontiguousarray(lu),
                       down=np.ascontiguousarray(ld))


def write_lane_shards(out_dir, pairs, *, hidden, inter, quant="f16", **common):
    """Write shards for a set of (layer, expert) pairs sharing metadata; return
    {(layer, expert): ShardArrays}. Seed varies per pair for distinct weights."""
    base_seed = common.pop("seed", 100)
    out = {}
    for i, (layer, expert) in enumerate(pairs):
        out[(layer, expert)] = write_expert_shard(
            out_dir, layer=layer, expert=expert, hidden=hidden, inter=inter,
            quant=quant, seed=base_seed + i, **common)
    return out
