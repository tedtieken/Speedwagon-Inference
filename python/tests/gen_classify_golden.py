"""Generate the L-CLASSIFY cross-language equivalence golden (todo-2-5 BLOCKER-1).

For EVERY allowlisted architecture, enumerate the real GGUF-canonical block-tensor
names TensorNameMap produces (routed experts in Pattern B AND Pattern A form, shared
experts, router, fused, and a fixed set of non-MoE / sidecar / dense negatives), plus
an UNKNOWN-arch section, and record the splitter authority's routed verdict
(``classify.routed_disposition(...) in {"routed", "routed-bias"}``) for each.
The committed golden is what the C++ ctest ``ff-2-5-classify-equiv`` asserts
``ff::is_routed_expert_tensor_name`` reproduces exactly—proving the two classifier
implementations (SI-016) agree across the whole supported architecture set and
fail closed on the unknown arch.

Rows: ``<routed 0|1> <arch> <tensor_name>``. Regenerated in CI (a Python drift test
asserts the committed file == a fresh run), so the golden can never rot away from the
Python authority. Deterministic ordering.

Usage: python tests/gen_classify_golden.py [--out <path>] [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gguf.constants import MODEL_ARCH_NAMES, MODEL_TENSOR
from gguf.tensor_mapping import TensorNameMap

from ff.split.classify import routed_disposition

# The C++ classify.cpp allowlist (kept in lockstep — a new arch enters BOTH or neither).
ALLOWLISTED = ("qwen3moe", "qwen2moe", "qwen35moe", "deepseek2", "smallthinker",
               "olmoe", "gpt-oss", "nemotron_h_moe")
# A genuinely-unknown arch: Python -> unsupported-arch, C++ -> false (fail-closed both sides).
UNKNOWN_ARCH = "totally_not_an_arch_v0"

_NAME_TO_ARCH = {v: k for k, v in MODEL_ARCH_NAMES.items()}
_N_LAYERS = 64
_LAYERS = (0, 1, 7)          # a few block indices (< _N_LAYERS)
_EXPERTS = (0, 2)            # Pattern-A per-expert indices


def _canonical_block_names(arch: str) -> set:
    """Every GGUF-canonical block-tensor base name TensorNameMap emits for this arch
    (the value[1] of each mapping entry), specialized to the sample layers. Covers the
    arch's ACTUAL routed/shared/router/attention/norm tensor naming (not a guessed set),
    so an arch whose routed experts had a different name would surface as a disagreement."""
    nm = TensorNameMap(_NAME_TO_ARCH[arch], _N_LAYERS)
    bases = set()
    for _src, (_t, canonical) in nm.mapping.items():
        if not canonical.startswith("blk."):
            continue
        # canonical is like "blk.0.ffn_up_exps" — re-template onto our sample layers.
        parts = canonical.split(".", 2)
        if len(parts) < 3:
            continue
        tail = parts[2]  # e.g. "ffn_up_exps"
        for L in _LAYERS:
            bases.add(f"blk.{L}.{tail}")
    return bases


def _expand(base: str) -> list:
    """A canonical base -> the concrete tensor names a GGUF carries: Pattern-B
    (base.weight) and, for routed-expert bases, Pattern-A (base.<E>.weight)."""
    names = [f"{base}.weight"]
    if base.endswith("_exps"):
        names.append(f"{base}.bias")
        for e in _EXPERTS:
            names.extend((f"{base}.{e}.weight", f"{base}.{e}.bias"))
    return names


# Fixed probes every arch is tested against (regardless of TensorNameMap coverage). All are
# negatives EXCEPT the fused ffn_gate_up_exps.weight, which routed_disposition returns `routed`
# for on a fused-allowlisted arch (2-20c, v9 §7 — qwen35moe among ALLOWLISTED here); the
# splitter authority decides per (arch, name), so the golden self-derives the right verdict.
# scale sidecars, dense FFN, attention, embeddings, output all stay negative everywhere.
_FIXED_NEGATIVES = (
    "blk.1.ffn_gate_up_exps.weight",   # fused (routed=1 on qwen35moe; 0 elsewhere — 2-20c)
    "blk.1.ffn_gate_exps_s.weight",    # scale sidecar (_exps_s != _exps.)
    "blk.1.ffn_up_exps.scale",         # scale sidecar
    "blk.1.ffn_gate.weight",           # dense FFN
    "blk.1.ffn_up.weight",
    "blk.1.ffn_down.weight",
    "blk.1.attn_q.weight",
    "blk.1.attn_output.weight",
    "blk.1.attn_norm.weight",
    "blk.1.ffn_norm.weight",
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
)


def build_rows() -> list:
    rows = []
    seen = set()

    def add(arch, name, py_unsupported=False):
        key = (arch, name)
        if key in seen:
            return
        seen.add(key)
        if py_unsupported:
            routed = 0                          # unsupported arch: fail-closed (not routed)
        else:
            routed = 1 if routed_disposition(arch, name) in {"routed", "routed-bias"} else 0
        rows.append((routed, arch, name))

    for arch in ALLOWLISTED:
        assert arch in _NAME_TO_ARCH, f"allowlisted arch {arch!r} unknown to gguf-py"
        names = set()
        for base in _canonical_block_names(arch):
            names.update(_expand(base))
        names.update(_FIXED_NEGATIVES)
        for name in sorted(names):
            add(arch, name)

    # unknown arch: every name must be rejected by BOTH (Python unsupported-arch, C++ false).
    for name in ("blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.2.weight", "token_embd.weight"):
        assert routed_disposition(UNKNOWN_ARCH, name) == "unsupported-arch"
        add(UNKNOWN_ARCH, name, py_unsupported=True)

    # deterministic order
    rows.sort(key=lambda r: (r[1], r[2]))
    return rows


def render(rows) -> str:
    header = ("# todo-2-5 L-CLASSIFY golden — <routed 0|1> <arch> <tensor_name>.\n"
              "# GENERATED by python/tests/gen_classify_golden.py from ff.split.classify\n"
              "# (the splitter authority). A Python drift test regenerates + compares; the\n"
              "# C++ ctest ff-2-5-classify-equiv asserts ff::is_routed_expert_tensor_name\n"
              "# reproduces every row. Do not hand-edit.\n")
    body = "".join(f"{r} {a} {n}\n" for (r, a, n) in rows)
    return header + body


def main(argv):
    ap = argparse.ArgumentParser()
    default = Path(__file__).resolve().parents[2] / "cpp/ff/tests/vectors/classify_golden.txt"
    ap.add_argument("--out", default=str(default))
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed file differs")
    a = ap.parse_args(argv)
    text = render(build_rows())
    out = Path(a.out)
    if a.check:
        cur = out.read_text() if out.exists() else ""
        if cur != text:
            print(f"classify_golden drift: {out} is stale — rerun gen_classify_golden.py", file=sys.stderr)
            return 1
        print(f"[gen_classify_golden] OK (no drift): {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"[gen_classify_golden] wrote {sum(1 for _ in text.splitlines() if not _.startswith('#'))} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
