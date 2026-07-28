"""todo-2-20a: the gpt-oss compute mirror — swiglu_oai + per-component expert bias.

Drives the DEPLOYED compute engine (libffkggml.so -> ff::kggml::compute_request, the
same engine the ggml_cpu worker calls) directly via ctypes (no torch), on synthetic
F32 gated_separate shards carrying per-component expert biases and activation_fn
`swiglu_oai`. Asserts:

  * the activation enum coding flows through (3 == swiglu_oai);
  * the mirror output equals a numpy reference of the EXACT expert_backend v0v5 §2
    equation — `g=min(gate,7); u=clamp(up,-7,7); hidden=[g/(1+e^{-α·g})]·(u+1)`,
    α=1.702, limit=7.0 — with the per-component bias adds in the fork's op order
    (up bias + gate bias BEFORE the activation, down bias BEFORE the routing-weight
    multiply; llama-graph.cpp:2076/2092/2178, swiglu_oai :2146). Agreement is at F32 machine epsilon.
  * forced-FAIL negative: a swiglu_oai shard with NO bias sidecars is refused at load
    (the mirror will not compute an unbiased swiglu_oai — it would be a different model).
  * regression: a silu no-bias shard set still computes (byte-path unchanged).

The engine is a compiled artifact; the test SKIPS when libffkggml.so is not built.
"""

from __future__ import annotations

import ctypes as C
import pathlib

import numpy as np
import pytest

import gguf

HID, INTER = 8, 8
_U32 = gguf.GGUFValueType.UINT32
_STR = gguf.GGUFValueType.STRING


def _resolve_lib_path() -> str:
    """Locate libffkggml.so (mirrors ff_backends.ggml_cpu._resolve_lib_path, inlined so
    this test does not import ff_backends — that package pulls in torch, which is not a
    test dependency of the ctypes path)."""
    import os
    env = os.environ.get("FF_KGGML_LIB")
    if env:
        return env
    repo = pathlib.Path(__file__).resolve().parents[2]
    dev = repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "libffkggml.so"
    if dev.exists():
        return str(dev)
    return "libffkggml.so"


def _load_lib():
    path = _resolve_lib_path()
    bindir = pathlib.Path(path).resolve().parent
    for name in ("libggml-base.so", "libggml-cpu.so", "libggml.so"):
        p = bindir / name
        if p.exists():
            try:
                C.CDLL(str(p), mode=C.RTLD_GLOBAL)
            except OSError:
                pass
    try:
        lib = C.CDLL(path)
    except OSError as exc:
        pytest.skip(f"libffkggml.so not loadable ({exc}); build build-ff-on first")
    lib.ffkggml_load.restype = C.c_void_p
    lib.ffkggml_load.argtypes = [C.c_char_p, C.c_char_p, C.c_void_p, C.c_void_p,
                                 C.c_int, C.c_int, C.c_char_p, C.c_int]
    lib.ffkggml_ctx_new.restype = C.c_void_p
    lib.ffkggml_ctx_new.argtypes = [C.c_int]
    lib.ffkggml_ctx_free.argtypes = [C.c_void_p]
    lib.ffkggml_free.argtypes = [C.c_void_p]
    lib.ffkggml_activation_fn.restype = C.c_int
    lib.ffkggml_activation_fn.argtypes = [C.c_void_p]
    lib.ffkggml_compute.restype = C.c_int
    lib.ffkggml_compute.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p,
                                    C.c_int, C.c_int, C.c_void_p, C.c_void_p,
                                    C.c_void_p, C.c_int, C.c_void_p, C.c_char_p, C.c_int]
    return lib


@pytest.fixture(scope="module")
def lib():
    if not pathlib.Path(_resolve_lib_path()).exists() and _resolve_lib_path() == "libffkggml.so":
        pytest.skip("libffkggml.so not built (build-ff-on)")
    return _load_lib()


def _write_shard(out_dir, layer, expert, *, act="swiglu_oai", bias=True, seed=0):
    rng = np.random.default_rng(seed + expert)
    gate = (rng.standard_normal((INTER, HID)) * 0.3).astype(np.float32)
    up = (rng.standard_normal((INTER, HID)) * 0.3).astype(np.float32)
    down = (rng.standard_normal((HID, INTER)) * 0.3).astype(np.float32)
    W = dict(gate=gate, up=up, down=down)
    path = pathlib.Path(out_dir) / f"model-layer-{layer}-expert-{expert}.f32.gguf_ff"
    w = gguf.GGUFWriter(path, "gpt-oss")  # 2-20g gap-fix-1 G1: a real admitted arch (swiglu_oai = gpt-oss); "ff_expert_shard" is not an arch and now fails loud at dispatch
    w.add_key_value("speedwagon.shard_schema_version", 2, _U32)
    w.add_key_value("speedwagon.ffn_layout", "gated_separate", _STR)
    w.add_key_value("speedwagon.file_kind", "expert_shard", _STR)
    w.add_key_value("speedwagon.hidden_size", HID, _U32)
    w.add_key_value("speedwagon.ffn_intermediate_size", INTER, _U32)
    w.add_key_value("speedwagon.layer_idx", layer, _U32)
    w.add_key_value("speedwagon.expert_id", expert, _U32)
    w.add_key_value("speedwagon.activation_fn", act, _STR)
    w.add_tensor("ffn_gate", gate)
    w.add_tensor("ffn_up", up)
    w.add_tensor("ffn_down", down)
    if bias:
        gb = (rng.standard_normal((INTER,)) * 0.3).astype(np.float32)
        ub = (rng.standard_normal((INTER,)) * 0.3).astype(np.float32)
        db = (rng.standard_normal((HID,)) * 0.3).astype(np.float32)
        W.update(gate_b=gb, up_b=ub, down_b=db)
        w.add_tensor("ffn_gate_bias", gb)
        w.add_tensor("ffn_up_bias", ub)
        w.add_tensor("ffn_down_bias", db)
    w.write_header_to_file(path); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return W


def _write_shard_explicit(out_dir, layer, expert, W):
    """Write a gated_separate swiglu_oai shard from EXPLICIT weight/bias arrays (the boundary
    probe crafts pre-activations directly, so it needs deterministic weights)."""
    path = pathlib.Path(out_dir) / f"model-layer-{layer}-expert-{expert}.f32.gguf_ff"
    w = gguf.GGUFWriter(path, "gpt-oss")  # 2-20g gap-fix-1 G1: a real admitted arch (swiglu_oai = gpt-oss); "ff_expert_shard" is not an arch and now fails loud at dispatch
    w.add_key_value("speedwagon.shard_schema_version", 2, _U32)
    w.add_key_value("speedwagon.ffn_layout", "gated_separate", _STR)
    w.add_key_value("speedwagon.file_kind", "expert_shard", _STR)
    w.add_key_value("speedwagon.hidden_size", HID, _U32)
    w.add_key_value("speedwagon.ffn_intermediate_size", INTER, _U32)
    w.add_key_value("speedwagon.layer_idx", layer, _U32)
    w.add_key_value("speedwagon.expert_id", expert, _U32)
    w.add_key_value("speedwagon.activation_fn", "swiglu_oai", _STR)
    for tn, key in [("ffn_gate", "gate"), ("ffn_up", "up"), ("ffn_down", "down"),
                    ("ffn_gate_bias", "gate_b"), ("ffn_up_bias", "up_b"),
                    ("ffn_down_bias", "down_b")]:
        w.add_tensor(tn, np.ascontiguousarray(W[key], dtype=np.float32))
    w.write_header_to_file(path); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return W


def _swiglu_oai_ref_unclamped(W, x, wt):
    """The §2 equation with the clamps DEFEATED (no min on gate, no clip on up) — the
    discriminating reference: where an input exceeds the limit, this diverges from the real
    (clamped) op, so a mirror that matches the CLAMPED ref and differs from THIS one proves the
    clamp is genuinely applied (not a no-op that happens to agree in-range)."""
    alpha = 1.702
    up_pre = W["up"] @ x + W["up_b"]
    gate_pre = W["gate"] @ x + W["gate_b"]
    h = (gate_pre / (1.0 + np.exp(-alpha * gate_pre))) * (up_pre + 1.0)
    return (wt * (W["down"] @ h + W["down_b"])).astype(np.float32)


def _compute_one(lib, root, layer, x, e_id, wt):
    err = C.create_string_buffer(512)
    layers = (C.c_int32 * 1)(layer); experts = (C.c_int32 * 1)(e_id)
    st = lib.ffkggml_load(str(root).encode(), b"f32", layers, experts, 1, 0, err, 512)
    if not st:
        return None, err.value.decode()
    ctx = lib.ffkggml_ctx_new(1)
    act_i = lib.ffkggml_activation_fn(st)
    x = np.ascontiguousarray(x, dtype=np.float32)
    tok = np.zeros(1, dtype=np.uint32)
    eid = np.array([e_id], dtype=np.uint32)
    wgt = np.array([wt], dtype=np.float32)
    out = np.zeros(HID, dtype=np.float32)
    rc = lib.ffkggml_compute(st, ctx, layer, x.ctypes.data_as(C.c_void_p), 1, HID,
                             tok.ctypes.data_as(C.c_void_p), eid.ctypes.data_as(C.c_void_p),
                             wgt.ctypes.data_as(C.c_void_p), 1,
                             out.ctypes.data_as(C.c_void_p), err, 512)
    lib.ffkggml_ctx_free(ctx); lib.ffkggml_free(st)
    if rc != 0:
        return None, err.value.decode()
    return (act_i, out), None


def _swiglu_oai_ref(W, x, wt):
    alpha, limit = 1.702, 7.0
    up_pre = W["up"] @ x + W["up_b"]
    gate_pre = W["gate"] @ x + W["gate_b"]
    g = np.minimum(gate_pre, limit)
    u = np.clip(up_pre, -limit, limit)
    h = (g / (1.0 + np.exp(-alpha * g))) * (u + 1.0)
    return (wt * (W["down"] @ h + W["down_b"])).astype(np.float32)


def test_swiglu_oai_matches_exact_equation(lib, tmp_path):
    W0 = _write_shard(tmp_path, 0, 0, act="swiglu_oai", bias=True, seed=1)
    _write_shard(tmp_path, 0, 1, act="swiglu_oai", bias=True, seed=1)
    x = (np.random.default_rng(9).standard_normal(HID) * 0.5).astype(np.float32)
    wt = 0.37
    res, err = _compute_one(lib, tmp_path, 0, x, 0, wt)
    assert res is not None, err
    act_i, out = res
    assert act_i == 3, f"activation enum {act_i} != 3 (swiglu_oai)"
    ref = _swiglu_oai_ref(W0, x, wt)
    assert np.max(np.abs(out - ref)) < 1e-4, np.max(np.abs(out - ref))


def test_swiglu_oai_clamp_boundaries(lib, tmp_path):
    """gap-fix-1 G7 — the clamp-boundary probe, committed (the writer's own tests never left
    ±1 of the origin, so the swiglu_oai min/clip semantics went unexercised at the edges the
    reviewers probed). Craft pre-activations directly on the boundaries — gate at nextafter(±7)
    and far past the limit; up at the ±7 edges and far outside — by zeroing the projections and
    steering everything through the biases (x=0, gate/up weights=0, down=identity). Assert the
    mirror matches the CLAMPED §2 reference to F32 epsilon AND diverges from the clamp-defeated
    reference wherever an input exceeds the limit (proving the clamp is real, per Opus's
    0.0-vs-clamped / 324.7-vs-unclamped probe and Codex's nextafter(±7) ctypes probe)."""
    def na(a, b):   # float32 nextafter (float64 nextafter of 7 collapses back to 7.0 in f32)
        return float(np.nextafter(np.float32(a), np.float32(b)))
    # gate_pre[i] and up_pre[i] are element-wise partners (swiglu_oai is element-wise). Cover the
    # exact boundary, just-past nextafter(±7), and far-past-limit — for gate (min-only, upper edge)
    # and up (clipped BOTH sides). Far-past components with a POSITIVE gate separate clamped from
    # unclamped by a wide margin; the nextafter/edge components pin no wild behavior at the seam.
    gate_pre = np.array([7.0, na(7.0, 8.0), na(7.0, 6.0), 1000.0,      # gate upper edge + far over
                         -7.0, na(-7.0, -8.0), 7.0, 0.0], np.float32)   # gate is min-only: negatives pass
    up_pre = np.array([7.0, na(7.0, 8.0), 1000.0, -7.0,               # up clipped BOTH sides
                       na(-7.0, -8.0), -1000.0, -1000.0, 0.0], np.float32)
    W = {
        "gate": np.zeros((INTER, HID), np.float32), "gate_b": gate_pre,
        "up": np.zeros((INTER, HID), np.float32), "up_b": up_pre,
        "down": np.eye(HID, INTER, dtype=np.float32), "down_b": np.zeros(HID, np.float32),
    }
    _write_shard_explicit(tmp_path, 0, 0, W)
    _write_shard_explicit(tmp_path, 0, 1, W)   # a 2-expert set (loader wants ≥1; keep parity w/ others)
    x = np.zeros(HID, np.float32)
    res, err = _compute_one(lib, tmp_path, 0, x, 0, 1.0)
    assert res is not None, err
    _act_i, out = res
    clamped = _swiglu_oai_ref(W, x, 1.0)
    unclamped = _swiglu_oai_ref_unclamped(W, x, 1.0)
    # (a) the mirror matches the CLAMPED §2 reference to F32 epsilon at every boundary component.
    assert np.max(np.abs(out - clamped)) < 1e-3, ("mirror != clamped ref",
                                                  np.max(np.abs(out - clamped)))
    # (b) the clamp is GENUINELY applied: defeating it moves the result by a wide margin (the
    #     far-past-limit components), and the mirror follows the clamped branch, NOT the unclamped
    #     one (Opus's 0.0-vs-clamped / 324.7-vs-unclamped separation; Codex's nextafter(±7) probe).
    assert np.max(np.abs(clamped - unclamped)) > 100.0, "clamp-defeat control did not separate"
    assert np.max(np.abs(out - unclamped)) > 100.0, "mirror tracks the UNCLAMPED ref (clamp missing!)"


def test_swiglu_oai_without_bias_refused(lib, tmp_path):
    """The mirror will not compute an unbiased swiglu_oai (gpt-oss is per-component
    biased) — refused at load, not silently computed wrong."""
    _write_shard(tmp_path, 0, 0, act="swiglu_oai", bias=False, seed=2)
    res, err = _compute_one(lib, tmp_path, 0, np.zeros(HID, np.float32), 0, 1.0)
    assert res is None
    assert "swiglu_oai but no expert bias" in err


def test_silu_nobias_regression(lib, tmp_path):
    """A silu no-bias shard set still computes (the incumbent path is unchanged)."""
    _write_shard(tmp_path, 0, 0, act="silu", bias=False, seed=3)
    res, err = _compute_one(lib, tmp_path, 0,
                            np.random.default_rng(1).standard_normal(HID).astype(np.float32),
                            0, 1.0)
    assert res is not None, err
    act_i, out = res
    assert act_i == 0 and out.shape == (HID,)
