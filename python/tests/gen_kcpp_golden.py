"""T21 U-1/U-2 fixture generator: toy `.gguf_ff` expert shards + golden vectors.

Writes spec-conformant shards via `synthetic_shards` (the same test-only writer the
Python backend tests use) and computes golden expert-FFN outputs with the SHIPPED
`ff_backends.pytorch_cpu.PytorchCpuBackend.compute` — so the C++ `ff_kcpp` kernel
(test-ff-kcpp-golden) is validated against the production PyTorch-CPU math, not a
re-derivation. Emits a plain-text golden the C++ side parses directly.

Layout under --out:
  golden/model-layer-{L}-expert-{E}.q8_0.gguf_ff   (compute cases, quantized → dequant path)
  orient/model-layer-10-expert-{0,1}.f32.gguf_ff   (in_out vs transposed, same seed → U-1 orient)
  square/model-layer-10-expert-9.f32.gguf_ff        (hidden==inter → U-1 must reject)
  golden.txt                                        (cases: dims, activation, assignments, out)

Run: uv run --frozen python tests/gen_kcpp_golden.py --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for synthetic_shards
from synthetic_shards import write_expert_shard, write_lane_shards  # noqa: E402

from ff_backends.base import BackendConfig, ModelMetadata  # noqa: E402
from ff_backends.pytorch_cpu import PytorchCpuBackend  # noqa: E402


def _fmt(a: np.ndarray) -> str:
    # %.9g round-trips float32 exactly.
    return " ".join(f"{float(x):.9g}" for x in a.ravel())


def _compute_case(name, out_dir, *, layer, experts, hidden, inter, quant,
                  n_tokens, top_k, identity, seed):
    shard_dir = out_dir / name
    pairs = [(layer, e) for e in experts]
    write_lane_shards(shard_dir, pairs, hidden=hidden, inter=inter, quant=quant,
                      identity=identity, seed=100 + seed)

    mm = ModelMetadata(hidden_size=hidden, ffn_intermediate_size=inter,
                       activation_fn="silu", activation_dtype=torch.float32,
                       quant_scheme=quant, n_experts_per_layer=len(experts))
    cfg = BackendConfig(expert_shard_root=str(shard_dir), expert_assignment=pairs,
                        model_metadata=mm, resource_hints={"num_threads": 1},
                        expected_identity=identity)
    be = PytorchCpuBackend(cfg)
    be.load()

    rng = np.random.default_rng(7000 + seed)
    activation = torch.from_numpy((rng.standard_normal((n_tokens, hidden)) * 0.3).astype(np.float32))
    # top_k distinct experts per token, ascending assignment order (frame order).
    tok_list, exp_list, w_list = [], [], []
    for t in range(n_tokens):
        chosen = sorted(rng.choice(experts, size=top_k, replace=False).tolist())
        ws = (rng.random(top_k) + 0.1)
        ws = ws / ws.sum()
        for e, w in zip(chosen, ws):
            tok_list.append(t); exp_list.append(int(e)); w_list.append(float(w))
    token_idx = torch.tensor(tok_list, dtype=torch.int32)
    expert_indices = torch.tensor(exp_list, dtype=torch.int32)
    expert_weights = torch.tensor(w_list, dtype=torch.float32)
    out = torch.empty((n_tokens, hidden), dtype=torch.float32)
    be.compute(activation, token_idx, expert_indices, expert_weights, layer, out)

    lines = [f"case {name}"]
    lines.append(f"root {shard_dir}")
    lines.append(f"quant {quant}")
    lines.append(f"layer {layer}")
    lines.append(f"hidden {hidden}")
    lines.append(f"inter {inter}")
    lines.append("experts " + " ".join(str(e) for e in experts))
    lines.append(f"n_tokens {n_tokens}")
    lines.append(f"n_assignments {len(tok_list)}")
    lines.append("act " + _fmt(activation.numpy()))
    for t, e, w in zip(tok_list, exp_list, w_list):
        lines.append(f"asg {t} {e} {w:.9g}")
    lines.append("out " + _fmt(out.numpy()))
    lines.append("endcase")
    return "\n".join(lines)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks = []
    # toy case (small dims) + wide case (larger reduction → stresses fp32 reassociation).
    # q8_0 requires the inner (block) dim divisible by 32 → hidden/inter are multiples of 32.
    blocks.append(_compute_case("golden", out_dir, layer=10, experts=[0, 1, 2],
                                hidden=32, inter=64, quant="q8_0",
                                n_tokens=6, top_k=2, identity="toy@q8_0", seed=1))
    blocks.append(_compute_case("wide", out_dir, layer=20, experts=[0, 1, 2],
                                hidden=128, inter=384, quant="q8_0",
                                n_tokens=4, top_k=2, identity="toy@q8_0", seed=2))
    (out_dir / "golden.txt").write_text("\n".join(blocks) + "\n")

    # U-1 orientation: in_out vs transposed, SAME seed, f32 (lossless) → identical logical weights.
    orient_dir = out_dir / "orient"
    write_expert_shard(orient_dir, layer=10, expert=0, hidden=32, inter=48, quant="f32",
                       identity="toy@f32", seed=555, orientation="in_out")
    write_expert_shard(orient_dir, layer=10, expert=1, hidden=32, inter=48, quant="f32",
                       identity="toy@f32", seed=555, orientation="transposed")
    # U-1 square rejection: hidden == inter is ambiguous → load_shard must fail.
    write_expert_shard(out_dir / "square", layer=10, expert=9, hidden=32, inter=32,
                       quant="f32", identity="toy@f32", seed=1)

    print(f"[gen_kcpp_golden] wrote fixtures + golden.txt to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
