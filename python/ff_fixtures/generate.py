"""Deterministic toy-MoE GGUF writer (hld §2, §5; b9867 loader ground truth).

Never hand-rolls GGUF bytes — uses the fork-tree gguf-py exclusively (ff_split
§3.2.1). One ``numpy.random.default_rng(seed)`` per fixture; fixed KV/tensor emission
order; no time/uuid/path content → byte-identical output across processes (hld D4).

Tensor layouts and required hparams are transcribed from the b9867 model loaders
(src/models/qwen3moe.cpp, qwen2moe.cpp, qwen35moe.cpp) — ne dims are innermost-first;
gguf-py reverses the numpy shape on write, so numpy shape here is ne reversed.

  qwen3moe  packed 3D experts, q/k norm, output.weight optional (dup fallback)
  qwen2moe  packed 3D experts + shared experts, NO q/k norm, output.weight required
  qwen35moe fused gate+up experts (the v0-rejected layout); not required to load

Weights are drawn small (~N(0, 0.02)) so F16 casts and Q8_0 quant stay well in range.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import gguf
from gguf.constants import GGMLQuantizationType
from gguf.quants import quantize

from .spec import (
    PATTERN_FUSED,
    PATTERN_PACKED,
    PATTERN_PER_EXPERT,
    FixtureSpec,
    default_specs,
)

# Fixed structural hparams shared by every toy fixture. None are load-bearing for
# correctness — they exist so the b9867 loader's required-KV reads succeed.
CONTEXT_LEN = 512
RMS_EPS = 1.0e-5
ROPE_FREQ_BASE = 10000.0
WEIGHT_SCALE = 0.02

# GGUF tokenizer token_type enum values (gguf.TokenType): NORMAL=1, UNKNOWN=2, CONTROL=3.
_TT_NORMAL = 1
_TT_UNKNOWN = 2
_TT_CONTROL = 3


def _draw(rng: np.random.Generator, shape) -> np.ndarray:
    return (rng.standard_normal(size=shape) * WEIGHT_SCALE).astype(np.float32)


class _TensorSink:
    """Adds tensors to the writer in call order, applying per-tensor dtype."""

    def __init__(self, writer: gguf.GGUFWriter, rng: np.random.Generator):
        self.w = writer
        self.rng = rng

    def f16(self, name: str, shape) -> None:
        self.w.add_tensor(name, _draw(self.rng, shape).astype(np.float16))

    def f32(self, name: str, shape) -> None:
        self.w.add_tensor(name, _draw(self.rng, shape).astype(np.float32))

    def q8(self, name: str, shape) -> None:
        q = quantize(_draw(self.rng, shape), GGMLQuantizationType.Q8_0)
        self.w.add_tensor(name, q, raw_dtype=GGMLQuantizationType.Q8_0)

    def expert(self, name: str, shape, dtype: str) -> None:
        (self.q8 if dtype == "q8_0" else self.f16)(name, shape)


# --- hparams ----------------------------------------------------------------


def _add_hparams(writer: gguf.GGUFWriter, spec: FixtureSpec) -> None:
    writer.add_name(spec.id)
    writer.add_context_length(CONTEXT_LEN)
    writer.add_embedding_length(spec.hidden)
    writer.add_block_count(spec.n_layers)
    writer.add_feed_forward_length(spec.n_ff_exp)          # dense ff (unused; safe)
    writer.add_expert_feed_forward_length(spec.n_ff_exp)   # n_ff_exp source
    writer.add_expert_count(spec.n_experts)
    writer.add_expert_used_count(spec.top_k)
    writer.add_head_count(spec.n_head)
    writer.add_head_count_kv(spec.n_kv_head)
    writer.add_key_length(spec.head_dim)
    writer.add_value_length(spec.head_dim)
    writer.add_layer_norm_rms_eps(RMS_EPS)
    writer.add_rope_dimension_count(spec.head_dim)
    writer.add_rope_freq_base(ROPE_FREQ_BASE)
    if spec.qwen35_full_attention_only:
        # qwen35moe requires the hybrid/GDN metadata even when this tiny test
        # fixture selects full attention for every block.  Those dimensions are
        # unused by the loader's full-attention branch but must remain valid.
        writer.add_rope_dimension_sections([spec.head_dim // 4] * 4)
        writer.add_ssm_conv_kernel(2)
        writer.add_ssm_inner_size(spec.hidden)
        writer.add_ssm_state_size(spec.head_dim)
        writer.add_ssm_time_step_rank(spec.n_kv_head)
        writer.add_ssm_group_count(spec.n_kv_head)
        writer.add_full_attention_interval(1)
    if spec.n_shared:
        writer.add_expert_shared_count(spec.n_shared)
        writer.add_expert_shared_feed_forward_length(spec.n_ff_shexp)


def _add_tokenizer(writer: gguf.GGUFWriter, spec: FixtureSpec) -> None:
    """Minimal SPM vocab (llama-vocab.cpp: model="llama" + non-empty tokens list is
    the hard load requirement; scores/token_type optional but included, length ==
    n_tokens). BOS/EOS/UNK declared so llama-cli's greedy 1-token run is well-formed."""
    tokens: list[str] = []
    scores: list[float] = []
    toktypes: list[int] = []
    specials = [("<unk>", _TT_UNKNOWN), ("<s>", _TT_CONTROL), ("</s>", _TT_CONTROL)]
    for i in range(spec.vocab):
        if i < len(specials):
            piece, tt = specials[i]
        else:
            piece, tt = f"tok{i:03d}", _TT_NORMAL
        tokens.append(piece)
        scores.append(0.0)
        toktypes.append(tt)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    writer.add_unk_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)


# --- tensors ----------------------------------------------------------------


def _add_global_tensors(sink: _TensorSink, spec: FixtureSpec) -> None:
    n_embd, n_vocab = spec.hidden, spec.vocab
    sink.f16("token_embd.weight", (n_vocab, n_embd))
    sink.f32("output_norm.weight", (n_embd,))
    # output.weight: required for qwen2moe, optional (dup fallback) elsewhere — always
    # emit for realism and a stable tensor count.
    sink.f16("output.weight", (n_vocab, n_embd))


def _add_attention(sink: _TensorSink, spec: FixtureSpec, bid: int) -> None:
    n_embd = spec.hidden
    attn_out = spec.head_dim * spec.n_head
    # Qwen3.5/3.6 folds an attention-output gate into Q, doubling only the Q
    # projection width; the output projection keeps the ordinary head width.
    q_out = attn_out * (2 if spec.qwen35_full_attention_only else 1)
    kv_out = spec.head_dim * spec.n_kv_head
    p = f"blk.{bid}"
    sink.f32(f"{p}.attn_norm.weight", (n_embd,))
    if spec.qwen35_full_attention_only:
        sink.f32(f"{p}.post_attention_norm.weight", (n_embd,))
    sink.f16(f"{p}.attn_q.weight", (q_out, n_embd))
    sink.f16(f"{p}.attn_k.weight", (kv_out, n_embd))
    sink.f16(f"{p}.attn_v.weight", (kv_out, n_embd))
    sink.f16(f"{p}.attn_output.weight", (n_embd, attn_out))
    if spec.arch == "qwen3moe" or spec.qwen35_full_attention_only:
        # q/k norm over head_dim (qwen2moe has none)
        sink.f32(f"{p}.attn_q_norm.weight", (spec.head_dim,))
        sink.f32(f"{p}.attn_k_norm.weight", (spec.head_dim,))


def _add_experts(sink: _TensorSink, spec: FixtureSpec, bid: int) -> None:
    n_embd, n_ff, n_e = spec.hidden, spec.n_ff_exp, spec.n_experts
    dt = spec.expert_dtype
    p = f"blk.{bid}"
    # router (ffn_gate_inp) always stays in the head; ne {n_embd, n_expert}
    sink.f32(f"{p}.ffn_gate_inp.weight", (n_e, n_embd))

    if spec.pattern == PATTERN_PACKED:
        # gate/up ne {n_embd, n_ff, n_expert} -> numpy (n_e, n_ff, n_embd)
        sink.expert(f"{p}.ffn_gate_exps.weight", (n_e, n_ff, n_embd), dt)
        sink.expert(f"{p}.ffn_up_exps.weight", (n_e, n_ff, n_embd), dt)
        # down ne {n_ff, n_embd, n_expert} -> numpy (n_e, n_embd, n_ff)
        sink.expert(f"{p}.ffn_down_exps.weight", (n_e, n_embd, n_ff), dt)
    elif spec.pattern == PATTERN_PER_EXPERT:
        for m in range(n_e):  # 2D per expert, F16 (hld §5)
            sink.f16(f"{p}.ffn_gate_exps.{m}.weight", (n_ff, n_embd))
            sink.f16(f"{p}.ffn_up_exps.{m}.weight", (n_ff, n_embd))
            sink.f16(f"{p}.ffn_down_exps.{m}.weight", (n_embd, n_ff))
    elif spec.pattern == PATTERN_FUSED:
        # fused gate+up ne {n_embd, 2*n_ff, n_expert} -> numpy (n_e, 2*n_ff, n_embd);
        # NO separate gate/up (the v0-rejected layout, ff_split §6.1/§9)
        sink.expert(f"{p}.ffn_gate_up_exps.weight", (n_e, 2 * n_ff, n_embd), dt)
        sink.expert(f"{p}.ffn_down_exps.weight", (n_e, n_embd, n_ff), dt)
    else:  # pragma: no cover
        raise ValueError(f"{spec.id}: unknown pattern {spec.pattern!r}")


def _add_shared_experts(sink: _TensorSink, spec: FixtureSpec, bid: int) -> None:
    if not spec.n_shared:
        return
    n_embd, n_ff_s = spec.hidden, spec.n_ff_shexp
    p = f"blk.{bid}"
    sink.f32(f"{p}.ffn_gate_inp_shexp.weight", (n_embd,))            # ne {n_embd}
    sink.f16(f"{p}.ffn_gate_shexp.weight", (n_ff_s, n_embd))         # ne {n_embd, n_ff_shexp}
    sink.f16(f"{p}.ffn_up_shexp.weight", (n_ff_s, n_embd))
    sink.f16(f"{p}.ffn_down_shexp.weight", (n_embd, n_ff_s))         # ne {n_ff_shexp, n_embd}


def _add_layer(sink: _TensorSink, spec: FixtureSpec, bid: int) -> None:
    _add_attention(sink, spec, bid)
    if not spec.qwen35_full_attention_only:
        sink.f32(f"blk.{bid}.ffn_norm.weight", (spec.hidden,))
    _add_experts(sink, spec, bid)
    _add_shared_experts(sink, spec, bid)


# --- public API -------------------------------------------------------------


def generate_fixture(spec: FixtureSpec, out_dir, *, seed: int | None = None) -> Path:
    """Write ``<out_dir>/<spec.id>.gguf`` deterministically; return its path.

    Validates the spec first (raises ValueError naming the offending parameter)
    BEFORE opening any file, so a bad spec leaves the out dir untouched (hld §9)."""
    spec.validate()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec.id}.gguf"
    used_seed = spec.seed if seed is None else seed
    rng = np.random.default_rng(used_seed)

    writer = gguf.GGUFWriter(path, spec.arch)
    try:
        _add_hparams(writer, spec)
        _add_tokenizer(writer, spec)
        sink = _TensorSink(writer, rng)
        _add_global_tensors(sink, spec)
        for bid in range(spec.n_layers):
            _add_layer(sink, spec, bid)

        writer.write_header_to_file(path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return path


def generate_all(out_dir, *, seed: int | None = None) -> dict[str, Path]:
    """Generate the full default set into ``out_dir``; return {id: path}."""
    out = {}
    for fid, spec in default_specs().items():
        out[fid] = generate_fixture(spec, out_dir, seed=seed)
    return out
