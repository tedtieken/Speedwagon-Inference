"""The activation registry — the SINGLE vocabulary authority for activation tokens
across the spec set (expert_backend v0v5 §2, doc-owner ruling 2026-07-15; SI-014/
SI-024/SI-030 "single-authority vocabularies" condition).

ff-split (`ff.split.source_check`), swarm.yaml validation (`ff_swarm.validate`),
and the describe schema (`ff.builder` / `ff_worker.describe`) all CITE this module
rather than keeping their own token lists — a token is inseparable from its
equation, and growing an independent list anywhere is the drift this module exists
to prevent. The equations themselves live in expert_backend v0v5 §2; here we own
only the token set, the source-spelling normalization, and the layout combination
matrix that the citing validators enforce.

VOCABULARY vs CAPABILITY (F5 clarification, D-210 (capability-vs-vocabulary)
amending D-209 (single-authority activation registry)). The
single-authority rule governs *vocabularies* — the closed sets of legal tokens
(this activation registry; the ff-split v0v9 FFN-layout set). It does NOT govern
*capability subsets*: a given backend (the torch reference `ff_backends`, the C++
`ff::kggml` / `ff::kcpp` mirrors) computes only a SUBSET of the vocabulary today
(e.g. the mirrors execute silu|gelu|relu; the torch backend computes only
`gated_separate`). Those per-backend "what I can compute" lists are legitimately
their own — they are capability declarations, not competing vocabularies — and a
backend narrows the shared vocabulary by fail-fast rejection, never by keeping a
rival token set. The combination matrix below is the vocabulary-level legality
(what the SPEC admits); a backend's runtime reject of a still-unwired-but-legal
combination is a capability boundary, logged where it fires.
"""

from __future__ import annotations

# The v0 registry token set (expert_backend v0v5 §2 table). Order is presentation
# order, not significance.
#
# `situ` (SI-059): the routed-expert gate activation of arch `kimi-linear` (Kimi-K3).
# SiTU = beta·tanh(gate/beta)·sigmoid(gate) as the SwiGLU gate (SituAndMul returns
# situ_a·up), beta=4.0 (modeling_kimi_linear.py:SituAndMul; config hidden_act="situ";
# indep. ref PR ggml-org/llama.cpp#26185). It is a VOCABULARY token only:
# representable-not-computed — b9867's engine has no Situ op and neither the ff::kggml
# mirror nor the fork's build_moe_ffn computes it, so it is admitted for STORAGE (the
# split is activation-agnostic) but SERVING K3 needs a worker SiTU kernel (out of scope
# here). This extends §2's listed set by one token; the paper trail is SI-059.
ACTIVATION_REGISTRY = ("silu", "gelu", "relu", "relu_sqr", "swiglu_oai", "situ")

# Explicit source-spelling → canonical-token map (expert_backend v0v5 §2): the HF
# spelling `relu2` maps to the engine's canonical `relu_sqr` (== LLM_FFN_RELU_SQR) at
# conversion/split time. A source spelling not in this map that is already a canonical
# token passes through; anything else is unknown (fatal at the caller).
SOURCE_SPELLING_MAP = {
    "relu2": "relu_sqr",
}

# Combination matrix (expert_backend v0v5 §2, LITERAL — line 206): which ffn_layout
# each activation admits. Unsupported combinations FAIL at load/startup (never at
# compute). Cited by the Builder/swarm validators; ff-split's own per-layer coverage
# fail-fasts are defense in depth behind it.
#
# SI-033 (WIDENED for 2-20c, D-218 (fused ffn_gate_up enabler) — paper trail below; see SPEC_ISSUES.md SI-033).
# GENUINE spec conflict between two owning specs:
#   * expert_backend v0v5 §2 line 206 (owns the combination matrix): "silu/gelu/relu →
#     gated_separate as today" — does NOT list gated_fused for any activation.
#   * ff-split v0v9 §6.1 item 5 / §7 (owns the classifier/layout) line 521: fused
#     FFN_GATE_UP_EXP splits under `gated_fused` for the b9867 fused allowlist
#     {deepseek2, qwen35moe, deepseek2ocr, cohere2moe, qwen3next, gemma4} — EVERY one of
#     which is a gated silu/gelu activation. Held literally, §2 line 206 makes the entire
#     fused feature dead (no allowlisted arch could ever split fused), which cannot be the
#     intent: expert_backend v0v5 §2 line 203 explicitly SPECIFIES the gated_fused compute
#     ("the single ffn_gate_up weight computes one matmul whose f32 output splits into
#     gate/up views"). §2 line 206 was simply not widened when the fused allowlist landed.
# 2-20c is the row that WIRES fused compute (the ff::kggml fused mirror + byte-exact
# oracle). Per CLAUDE.md spec-conflict protocol, blocked-and-recorded: SI-033 is refreshed
# with this disposition and the doc-owner reconciles §2 line 206 with v9 §7. The minimal
# honest workaround: the gated split family (silu/gelu/relu — swiglu/geglu/reglu, whose
# matmul output splits into gate/up) admits BOTH gated_separate and gated_fused. swiglu_oai
# stays gated_separate-only (§2 v0 restriction; no swiglu_oai arch is on the fused
# allowlist) and relu_sqr stays ungated-only (structurally ungated). The ARCH-level fused
# allowlist (classify.FUSED_ARCH_ALLOWLIST) is the second gate: a fused tensor on a
# non-allowlisted arch still fails the classifier's fused branch regardless of this matrix.
_LAYOUT_COMPAT = {
    "silu": ("gated_separate", "gated_fused"),    # v9 §7: fused-allowlist archs are silu
    "gelu": ("gated_separate", "gated_fused"),    # (gemma4 fused-allowlisted)
    "relu": ("gated_separate", "gated_fused"),    # reglu split output → gate/up views
    "relu_sqr": ("ungated",),                     # structurally ungated (b9867 aborts if gated)
    "swiglu_oai": ("gated_separate",),            # v0: gated_separate only (§2; not fused-allowlisted)
    # situ (SI-059): K3/kimi-linear routed experts are the standard SwiGLU MLP with SiTU
    # as the gate — separate gate/up/down projections (SituAndMul(gate_proj) * up_proj,
    # then down_proj). Not on the fused allowlist => gated_separate only. Vocabulary-legal
    # but representable-not-computed (no b9867 SiTU kernel); serving is the separate gap.
    "situ": ("gated_separate",),
}


def is_registry_token(token: str) -> bool:
    """True iff ``token`` is a canonical activation-registry token."""
    return token in ACTIVATION_REGISTRY


def normalize_activation(token: str) -> str:
    """Map a source/config activation spelling to its canonical registry token,
    applying the explicit source-spelling map (``relu2`` → ``relu_sqr``). Raises
    ``ValueError`` naming the token if it is not a registry token after mapping."""
    canonical = SOURCE_SPELLING_MAP.get(token, token)
    if canonical not in ACTIVATION_REGISTRY:
        raise ValueError(
            f"unknown activation {token!r} (canonical {canonical!r}): not a token of the "
            f"expert_backend v0v5 activation registry {ACTIVATION_REGISTRY}")
    return canonical


def layouts_for(activation: str) -> tuple:
    """The ffn_layouts an activation token admits (combination matrix). Empty tuple
    for an unknown token (the caller should have normalized/validated first)."""
    return _LAYOUT_COMPAT.get(activation, ())


def activation_layout_compatible(activation: str, layout: str) -> bool:
    """True iff (activation, layout) is an admitted combination (expert_backend §2)."""
    return layout in _LAYOUT_COMPAT.get(activation, ())
