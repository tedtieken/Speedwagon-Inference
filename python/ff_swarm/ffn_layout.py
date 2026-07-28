"""The FFN-layout vocabulary — single code-authority for the layout tokens.

The SPEC authority is **ff-split v0v9 §3.2** (it owns the vocabulary and its
structural derivation from the tensor set). The *token strings* live here, in the
lowest shared package, so ff-split (`ff.split.classify`), swarm.yaml validation
(`ff_swarm.validate`), and describe/Builder all cite one constant rather than each
spelling `"gated_separate"` independently (the single-authority-vocabulary
condition). ff.split re-exports these so its callers keep importing from
`ff.split.classify`.
"""

from __future__ import annotations

LAYOUT_GATED_SEPARATE = "gated_separate"
LAYOUT_GATED_FUSED = "gated_fused"
LAYOUT_UNGATED = "ungated"

# ff-split v0v9 §3.2 layout vocabulary.
FFN_LAYOUTS = (LAYOUT_GATED_SEPARATE, LAYOUT_GATED_FUSED, LAYOUT_UNGATED)


def is_ffn_layout(token: str) -> bool:
    return token in FFN_LAYOUTS
