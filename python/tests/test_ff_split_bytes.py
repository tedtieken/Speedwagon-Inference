"""Group B — 4.1.1 byte preservation (name-based; NEVER concat or total/n).

ff-split rearranges bytes, never transforms them. Every check locates tensors by
NAME and compares exact bytes; the Pattern-B slab is derived from tensor-info +
quant type (the method §4.1.1 mandates), never ``total/n_experts``.
"""

from __future__ import annotations

from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES

from ff.split.classify import classify_source
from ff.split.gguf_io import read_tensor_infos
from _split_helpers import do_split


def _src_by_name(path):
    return {t.name: t for t in GGUFReader(path).tensors}


def test_head_real_tensor_bytes_match_source_by_name(split_pattern_b):
    src = _src_by_name(split_pattern_b["source"])
    head = read_tensor_infos(split_pattern_b["head"])
    checked = 0
    for name, info in head.items():
        if info.data is None:
            continue  # ghost: no bytes by design
        assert name in src, f"head tensor {name} absent from source"
        assert bytes(info.data) == src[name].data.tobytes(), name
        checked += 1
    assert checked > 0


def test_shard_bytes_match_pattern_b_source_slices(split_pattern_b, tmp_path):
    src = _src_by_name(split_pattern_b["source"])
    out = split_pattern_b["out"]
    n_experts = split_pattern_b["spec"].n_experts
    comps = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}
    for layer in (1, 2):
        for m in range(n_experts):
            shard = read_tensor_infos(out / f"model-layer-{layer}-expert-{m}.q8_0.gguf_ff")
            for comp, exps in comps.items():
                packed = src[f"blk.{layer}.{exps}.weight"]
                # slab derived from tensor-info + quant type (§4.1.1's MANDATED
                # method), NOT total/n_experts: the per-expert byte slab is the
                # inner-dim element count scaled by the quant type's bytes-per-block
                # (block_size, type_size). The outer (expert) ne dim — innermost-
                # first storage puts it LAST — must equal n_experts (contiguity of
                # whole per-expert slabs, §4.1.1's precondition).
                dims = tuple(int(x) for x in packed.shape)   # ne dims, innermost-first
                assert dims[-1] == n_experts, (layer, comp, dims)
                block_size, type_size = GGML_QUANT_SIZES[packed.tensor_type]
                inner_elems = 1
                for d in dims[:-1]:
                    inner_elems *= d
                slab = inner_elems * type_size // block_size
                want = packed.data.tobytes()[m * slab:(m + 1) * slab]
                assert bytes(shard[f"ffn_{comp}"].data) == want, (layer, m, comp)


def test_shard_bytes_match_pattern_a_source_tensors(pattern_a, tmp_path):
    src_path, spec = pattern_a
    res, _sw, _head, out = do_split(spec, src_path, tmp_path)
    src = _src_by_name(src_path)
    comps = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}
    for layer in (1, 2):
        for m in range(spec.n_experts):
            shard = read_tensor_infos(out / f"model-layer-{layer}-expert-{m}.f16.gguf_ff")
            for comp, exps in comps.items():
                per_expert = src[f"blk.{layer}.{exps}.{m}.weight"]
                assert bytes(shard[f"ffn_{comp}"].data) == per_expert.data.tobytes(), (layer, m, comp)
                # shape copied verbatim (ne dims, innermost-first)
                assert tuple(shard[f"ffn_{comp}"].shape) == tuple(int(x) for x in per_expert.shape)


def test_shexp_router_and_non_moe_stay_in_head(shexp, tmp_path):
    src_path, spec = shexp
    res, _sw, head, out = do_split(spec, src_path, tmp_path)
    head_infos = read_tensor_infos(head)
    ghost_names = _ghost_names(res)
    # shared-expert, router, and non-MoE tensors are REAL in the head, in no shard.
    want_real = [
        "blk.1.ffn_gate_shexp.weight", "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight", "blk.1.ffn_gate_inp_shexp.weight",
        "blk.1.ffn_gate_inp.weight", "blk.1.attn_norm.weight",
    ]
    for name in want_real:
        assert name in head_infos and head_infos[name].data is not None, name
        assert name not in ghost_names
    # none of them appear in any shard file
    shard_tensor_names = set()
    for sp in res.shard_paths:
        shard_tensor_names |= set(read_tensor_infos(sp))
    assert shard_tensor_names == {"ffn_gate", "ffn_up", "ffn_down"}


def test_every_routed_layer_is_ghosted_and_sharded(split_pattern_b):
    head = read_tensor_infos(split_pattern_b["head"])
    for exps in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        name = f"blk.0.{exps}.weight"
        assert name in head and head[name].data is None, name
    shard_files = [s["file"] for s in split_pattern_b["res"].manifest["shards"]]
    assert any(path.startswith("model-layer-0-") for path in shard_files)


def _ghost_names(res):
    from ff.split.gguf_io import read_kvs
    return set(read_kvs(res.head_path).get("speedwagon.ghost_tensor_names", []))
