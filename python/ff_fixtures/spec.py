"""Fixture specifications — the single source of truth per fixture.

One ``FixtureSpec`` object drives BOTH the GGUF header KVs/tensors (``generate``)
and the paired swarm.yaml (``swarm``), so the two cannot drift (hld §6). Shapes and
dtypes here are semantic model facts; arch-specific KV emission lives in
``generate.py``, arch-specific tensor layout in ``layout.py``.

Determinism (hld D4): a spec plus a seed fully determines the output bytes. No
time/uuid/path content enters the GGUF; paths live only in the swarm.yaml, which is
excluded from byte-pinning.
"""

from __future__ import annotations

from dataclasses import dataclass

# Q8_0 block geometry (ggml): 32 elements per block, 34 bytes per block
# (2-byte f16 scale + 32 int8 quants). ff_split §7 slicing precondition.
Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34

# Pattern tags.
PATTERN_PACKED = "packed"       # Pattern B: one 3D tensor per component, expert outermost
PATTERN_PER_EXPERT = "per_expert"  # Pattern A: one 2D tensor per expert
PATTERN_FUSED = "fused"         # gate+up fused into one tensor (v0 rejects this)


@dataclass(frozen=True)
class FixtureSpec:
    """Everything needed to render one fixture deterministically."""

    id: str
    arch: str                # real b9867 arch string: qwen3moe | qwen2moe | qwen35moe
    pattern: str             # PATTERN_PACKED | PATTERN_PER_EXPERT | PATTERN_FUSED
    n_layers: int
    n_experts: int
    top_k: int
    hidden: int              # n_embd
    n_ff_exp: int            # expert FFN intermediate size
    n_head: int
    n_kv_head: int
    head_dim: int
    vocab: int
    expert_dtype: str        # "q8_0" | "f16" — quant/dtype of routed expert weights
    # Shared experts (qwen2moe): 0 or 1.
    n_shared: int = 0
    n_ff_shexp: int = 0
    shexp_dtype: str = "f16"
    seed: int = 0
    # Whether this fixture is expected to load in stock b9867 llama-cli.
    loadable: bool = True
    # Test-only Qwen3.5/3.6 simplification: make every block full-attention so a
    # tiny fixture exercises the real qwen35moe loader without recurrent-state
    # tensors.  The production architecture still sees its required SSM KVs.
    qwen35_full_attention_only: bool = False

    @property
    def moe_layers(self) -> tuple[int, ...]:
        """All toy layers are MoE (a qwen*moe source has routed experts on every
        block; declaring a layer dense would fail ff-split §9). hld §5."""
        return tuple(range(self.n_layers))

    @property
    def weight_dtype_or_quant(self) -> str:
        """ff_split §3.2 lowercase tag for the swarm cross-check."""
        return self.expert_dtype

    def validate(self) -> None:
        """Raise ValueError (naming the offending parameter) BEFORE any file is
        written, per hld §9. Q8_0 requires row lengths that are whole blocks."""
        for name, val in (
            ("n_layers", self.n_layers), ("n_experts", self.n_experts),
            ("top_k", self.top_k), ("hidden", self.hidden),
            ("n_ff_exp", self.n_ff_exp), ("n_head", self.n_head),
            ("n_kv_head", self.n_kv_head), ("head_dim", self.head_dim),
            ("vocab", self.vocab),
        ):
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{self.id}: {name} must be a positive integer, got {val!r}")
        if self.top_k > self.n_experts:
            raise ValueError(f"{self.id}: top_k ({self.top_k}) > n_experts ({self.n_experts})")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"{self.id}: n_head ({self.n_head}) must be a multiple of n_kv_head ({self.n_kv_head})")
        if self.expert_dtype not in ("q8_0", "f16"):
            raise ValueError(f"{self.id}: expert_dtype must be q8_0|f16, got {self.expert_dtype!r}")
        # Q8_0 quantizes along the last (row) dimension: the row length must be a
        # whole number of 32-element blocks, for every quantized expert tensor.
        if self.expert_dtype == "q8_0":
            for name, val in (("hidden", self.hidden), ("n_ff_exp", self.n_ff_exp)):
                if val % Q8_0_BLOCK_ELEMS != 0:
                    raise ValueError(
                        f"{self.id}: Q8_0 experts require {name} % {Q8_0_BLOCK_ELEMS} == 0, "
                        f"got {name}={val}")
        if self.n_shared:
            if self.arch not in ("qwen2moe", "qwen35moe"):
                raise ValueError(
                    f"{self.id}: shared experts only modeled for qwen2moe/qwen35moe, "
                    f"arch={self.arch!r}")
            if self.n_ff_shexp <= 0:
                raise ValueError(f"{self.id}: n_shared>0 requires n_ff_shexp>0, got {self.n_ff_shexp}")
        if self.qwen35_full_attention_only:
            if self.arch != "qwen35moe" or self.pattern != PATTERN_FUSED:
                raise ValueError(
                    f"{self.id}: qwen35_full_attention_only requires qwen35moe/fused")
            if self.head_dim % 4 != 0:
                raise ValueError(
                    f"{self.id}: qwen35_full_attention_only requires head_dim % 4 == 0")


# --- the default fixture set (hld §5) ---------------------------------------

DEFAULT_SPECS: dict[str, FixtureSpec] = {
    "toy_moe_pattern_b": FixtureSpec(
        id="toy_moe_pattern_b", arch="qwen3moe", pattern=PATTERN_PACKED,
        n_layers=3, n_experts=4, top_k=2, hidden=64, n_ff_exp=96,
        n_head=2, n_kv_head=1, head_dim=32, vocab=64,
        expert_dtype="q8_0", seed=0, loadable=True),
    "toy_moe_pattern_a": FixtureSpec(
        id="toy_moe_pattern_a", arch="qwen3moe", pattern=PATTERN_PER_EXPERT,
        n_layers=3, n_experts=4, top_k=2, hidden=40, n_ff_exp=56,
        n_head=2, n_kv_head=1, head_dim=20, vocab=64,
        expert_dtype="f16", seed=0, loadable=False),  # no per-expert load path at b9867 (hld §9)
    "toy_moe_shexp": FixtureSpec(
        id="toy_moe_shexp", arch="qwen2moe", pattern=PATTERN_PACKED,
        n_layers=3, n_experts=4, top_k=2, hidden=64, n_ff_exp=96,
        n_head=2, n_kv_head=1, head_dim=32, vocab=64,
        expert_dtype="q8_0", n_shared=1, n_ff_shexp=96, shexp_dtype="f16",
        seed=0, loadable=True),
    "toy_moe_fused": FixtureSpec(
        id="toy_moe_fused", arch="qwen35moe", pattern=PATTERN_FUSED,
        n_layers=2, n_experts=4, top_k=2, hidden=64, n_ff_exp=96,
        n_head=2, n_kv_head=1, head_dim=32, vocab=64,
        expert_dtype="f16", seed=0, loadable=False),  # rejection fixture, not loaded
}


def default_specs() -> dict[str, FixtureSpec]:
    return dict(DEFAULT_SPECS)
