"""todo-2-4 — ACTIVATION_TABLE support-switch coverage (test-plan §2 P-TBL-1/2).

The table (source_check.ACTIVATION_TABLE) is the single per-arch support gate: an arch
enters it only after its full post-routing build_moe_ffn at b9867 is verified mirror-
representable, with a src/models/<arch>.cpp cite. These tests pin the todo-2-4 additions
(deepseek2->silu, smallthinker->relu, olmoe->silu) resolve and carry cites, and that an
arch outside the table still fails through the `activation` branch (unchanged).
"""

from __future__ import annotations

import inspect

import pytest

from ff.split import source_check
from ff.split.errors import FFSplitError


def test_activation_table_deepseek2_smallthinker_olmoe():
    """P-TBL-1: the todo-2-4 entries resolve to the b9867-verified activation, and each
    carries a source cite comment next to the table (support-invariant enforcement)."""
    tbl = source_check.ACTIVATION_TABLE
    assert tbl["deepseek2"] == "silu"
    assert tbl["smallthinker"] == "relu"   # the non-SiLU reglu mirror branch
    assert tbl["olmoe"] == "silu"
    # incumbent qwen entries unchanged.
    assert tbl["qwen35moe"] == "silu" and tbl["qwen3moe"] == "silu" and tbl["qwen2moe"] == "silu"
    # Cite discipline: the module source names each added arch's src/models cite.
    src = inspect.getsource(source_check)
    for arch, cite in (("deepseek2", "deepseek2.cpp"),
                       ("smallthinker", "smallthinker.cpp"),
                       ("olmoe", "olmoe.cpp")):
        assert cite in src, f"ACTIVATION_TABLE entry {arch!r} lacks a src/models cite comment"


def test_unknown_arch_activation_fatal_unchanged():
    """P-TBL-2: an arch outside the table (yet gguf-py-known enough to reach read_source_facts)
    still fails through the `activation` branch, exit 3 — the conservative gate is unchanged."""
    class _Reader:
        def get_field(self, key):
            return None
    with pytest.raises(FFSplitError) as ei:
        source_check.read_source_facts(_Reader(), "grok", classification=None, mtp_count=0)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "activation"
    assert "grok" in exc.message and "table" in exc.message.lower()
