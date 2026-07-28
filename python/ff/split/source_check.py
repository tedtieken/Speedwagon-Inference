"""Source-GGUF fact reads + the ff_split_v0_v8 §9 source-vs-swarm cross-check.

Every §9 field is compared against source-side evidence and is fatal on mismatch
(exit 3), with the offending field named (§9 closing rule). The evidence map is
hld §6.4; per-arch KV names are derived from ``gguf.constants.Keys`` rather than
prose (lesson-11 applied to ourselves). Two fields have no GGUF representation at
b9867 and are handled per hld P4 / SI-C:

  * ``activation_fn``    — no activation KV exists in any qwen*moe GGUF at b9867
    (F7: the MoE FFN is arch-implicit SiLU — src/models/qwen3moe.cpp:144,
    qwen2moe.cpp:139, qwen35moe.cpp:501/:508, second site :679/:686 — review-1
    N-1 cite fix). Checked against a b9867-verified
    arch->activation table; an arch absent from the table is fatal.
  * ``activation_dtype`` — no source evidence at all (it is the REOP wire/compute
    dtype, an operational choice); enum-validated by ff_swarm, recorded here as
    not-evaluable (never a mismatch fatal).
"""

from __future__ import annotations

from dataclasses import dataclass

from gguf.constants import GGMLQuantizationType, Keys

from ff_swarm.activation import activation_layout_compatible, normalize_activation

from .errors import EXIT_SOURCE, FFSplitError

# b9867-verified arch -> MoE-FFN activation (F7 cites above). Extending this is a
# one-line + one-cite change; an arch outside it is fatal (conservative, but moot
# under the unsupported-arch guard which already bounds archs to gguf-py-known).
#
# The support invariant (todo-2-4 spec-arch-hld §3; extended 2-20a): an arch enters
# this table ONLY after its FULL post-routing build_moe_ffn path at b9867 is verified
# mirror-representable AND mirror-computable — separate or fused gate/up/down (fused is
# 2-20c), gated or ungated (ungated is 2-20b), per-component expert BIASES wired (2-20a,
# indexed add_id in the fork's op order), no scale sidecars (2-20d), no swiglu clamp
# (2-20d), weights-after-down, activation a token of the expert_backend v0v5 registry
# (silu | gelu | relu | relu_sqr | swiglu_oai; the ff::kggml mirror computes
# silu|gelu|relu|swiglu_oai today — relu_sqr/fused stay representable-not-computed) —
# with a src/models/<arch>.cpp cite recorded per entry. This table is the single per-arch
# support gate; classify's fused/coverage/stale-mapping fail-fasts are defense in depth.
#
# Evidence standard (human ruling 2026-07-12, "cite-to-enter, probe-to-claim", recorded
# under adr-009): a file:line CITE is sufficient for the splitter to ACCEPT an arch (enter
# the table). But only archs EXECUTED e2e graduate to "verified"; the rest are
# "expected-supported (unverified)" and public support is claimed ONLY for the verified set
# (lesson-33). The SOON small-model suite converts the rest later.
#   VERIFIED (executed e2e in this project): qwen35moe (incumbent), smallthinker, deepseek2,
#     gpt-oss (2-20a rung-2 byte-exact), nemotron_h_moe (2-20b rung-2 byte-exact).
#   EXPECTED-SUPPORTED (cite-only, unverified): qwen3moe, qwen2moe, olmoe.
ACTIVATION_TABLE = {
    # qwen*moe: arch-implicit SiLU MoE FFN (F7; qwen3moe.cpp:144, qwen2moe.cpp:139,
    # qwen35moe.cpp:501 build_moe_ffn / LLM_FFN_SILU :508, second site :679/:686 —
    # separate gate/up). qwen35moe VERIFIED (incumbent); qwen3moe/
    # qwen2moe expected-supported (cite-only).
    "qwen3moe": "silu",
    "qwen2moe": "silu",
    "qwen35moe": "silu",
    # todo-2-4 additions (each cited into the fork's src/models/ at b9867 152d337):
    # deepseek2: build_moe_ffn at deepseek2.cpp:387, LLM_FFN_SILU at :394 (separate
    #   gate/up/down :388-391; shared experts are head-local, built outside build_moe_ffn).
    #   VERIFIED (executed e2e: DeepSeek-V2-Lite-Chat Q4_K_M).
    "deepseek2": "silu",
    # smallthinker: build_moe_ffn at smallthinker.cpp:151, LLM_FFN_RELU at :158
    #   (separate ffn_gate_exps/up_exps/down_exps, unconditional create_tensor :61-64) —
    #   the reglu mirror branch. VERIFIED (executed e2e: SmallThinker-4B-A0.6B Q4_K).
    "smallthinker": "relu",
    # olmoe: build_moe_ffn at olmoe.cpp:137, LLM_FFN_SILU at :144 (separate gate/up,
    #   softmax gating). EXPECTED-SUPPORTED (cite-only) — NOT executed e2e in todo-2-4.
    "olmoe": "silu",
    # gpt-oss (2-20a): SEPARATE-gated MoE FFN with per-component expert biases + the
    #   swiglu_oai gated activation. build_moe_ffn at openai-moe.cpp:134-141 with
    #   type_op=LLM_FFN_SWIGLU_OAI_MOE, the fused (gate_up) arg NULL — separate
    #   ffn_gate/up/down_exps created :46-49, per-component expert biases ffn_{gate,up,
    #   down}_exps_b :54-56 (openai-moe.cpp). The swiglu_oai equation (α=1.702, limit=7.0
    #   hardcoded) is expert_backend v0v5 §2. VERIFIED e2e: gpt-oss-20b MXFP4 executed
    #   greedy on CPU at b9867 (mul_mat_id MXFP4 CPU-supported — probe-to-claim, 2-20a).
    "gpt-oss": "swiglu_oai",
    # nemotron_h_moe (2-20b): the hybrid mamba2 arch's routed-expert MoE FFN is
    #   STRUCTURALLY UNGATED relu² — build_moe_ffn at nemotron-h.cpp:220-235 with
    #   gate_exps=nullptr and type_op=LLM_FFN_RELU_SQR (:228). The engine ABORTS on a
    #   gated relu² (llama-graph.cpp:2160-2166), so the token IMPLIES ffn_layout=ungated
    #   (expert_backend v0v5 §2). The HF source spelling is `relu2`; it maps explicitly to
    #   the canonical `relu_sqr` through the single-authority registry (SOURCE_SPELLING_MAP)
    #   at read time below. NOTE the seam-width contract: this arch supports a MoE latent
    #   projection (moe_latent_size); a source with moe_latent_size>0 has an expert-hidden
    #   width != the seam width and is FAIL-CLOSED (check_seam_width_contract, SI-026). The
    #   oracle carries NO moe_latent_size (moe_n_embd == n_embd). Shared experts + the router
    #   bias (exp_probs_b) are head-side (never routed sidecars).
    #   VERIFIED e2e (2-20b): the rung-2 run dispatched layer-27's 128 ungated relu² experts
    #   over REOP BYTE-FOR-BYTE vs the head-local reference (3 prompts × 256 tokens).
    "nemotron_h_moe": "relu2",
    # kimi-linear (K3) — SERVE-ADMITTED as of SI-059 (SiTU op landed). The routed
    #   experts are the standard SwiGLU MLP with SiTU as the gate activation: SituAndMul
    #   (modeling_kimi_linear.py:~64-82) computes situ_a = beta·tanh(gate/beta)·sigmoid(gate)
    #   and returns situ_a·up; the EXPERT MLP KimiBlockSparseMLP (~line 242) selects it via
    #   `if config.hidden_act == "situ"`. config.json text_config: hidden_act="situ",
    #   activation_situ_beta=4.0, activation_situ_linear_beta=25.0. Indep. reference: the
    #   "Situ" activation in PR ggml-org/llama.cpp#26185. Separate gate/up/down => gated_separate.
    #   The fork's ff_build_moe_ffn now computes SiTU via LLM_FFN_SITU (beta=4.0 hardcoded,
    #   D-SI-059-1), so K3 GRADUATED out of STORAGE_ONLY_ARCHS: it is serve-representable
    #   (expected-supported) — split AND worker compute both work; not yet run e2e (not VERIFIED).
    "kimi-linear": "situ",
}

# Support status as DATA (adr-009 "cite-to-enter, probe-to-claim"): every arch in
# ACTIVATION_TABLE is ADMITTED (the splitter accepts it on a file:line cite); only archs
# EXECUTED e2e in this project graduate to VERIFIED, and public support is claimed ONLY for
# the verified set (lesson-33). This encodes, as a readable set, the status the per-entry
# comments above already record — so a describe/on-ramp reader (ff model inspect) can surface the
# honest "in/out of the proven set" signal without re-deriving it from prose. Kept here, next
# to the table, so the two cannot drift (single-authority). VERIFIED_ARCHS ⊆ ACTIVATION_TABLE.
VERIFIED_ARCHS = frozenset({
    "qwen35moe",        # incumbent
    "smallthinker",     # SmallThinker-4B-A0.6B Q4_K
    "deepseek2",        # DeepSeek-V2-Lite-Chat Q4_K_M
    "gpt-oss",          # gpt-oss-20b MXFP4 (2-20a rung-2 byte-exact)
    "nemotron_h_moe",   # 2-20b rung-2 byte-exact
})

# STORAGE-ONLY (representable-not-computed) archs (SI-059): admitted to the ACTIVATION_TABLE
# so ff-split can produce shards (the split is activation-agnostic — weights, not compute),
# but the SERVING path cannot run them yet because b9867 has no kernel for their activation.
# These are DELIBERATELY absent from the C++ serve-side allowlists (kggml.cpp kNeutralArches,
# ghost classify.cpp) — a K3 shard set exists on disk but the current worker would fail loud
# on load rather than silently mis-serve. The arch->allowlist drift lock (test_ff_arch_
# allowlist_drift) carves these out: the three serve-side sets stay identical to
# ACTIVATION_TABLE keys MINUS STORAGE_ONLY_ARCHS. Promote an arch out of this set only when a
# worker kernel for its activation lands (for kimi-linear: a SiTU kernel).
#
# EMPTY as of SI-059: kimi-linear (SiTU) GRADUATED — the SiTU kernel landed in the fork's
# ff_build_moe_ffn (LLM_FFN_SITU, D-SI-059-1), so K3 is now serve-admitted and present in the
# two C++ serve-side allowlists (kNeutralArches, classify.cpp). The set stays defined (not
# deleted) as the machinery for the next split-only-then-serve arch; re-add an arch here the
# moment ff-split admits it but no worker kernel computes its activation yet.
STORAGE_ONLY_ARCHS: frozenset[str] = frozenset()
# cite-only, unverified, AND serve-representable (excludes the storage-only set).
EXPECTED_SUPPORTED_ARCHS = frozenset(ACTIVATION_TABLE) - VERIFIED_ARCHS - STORAGE_ONLY_ARCHS


def support_status(arch: str) -> str:
    """The honest support signal for an arch: ``"verified"`` (executed e2e here),
    ``"expected-supported"`` (admitted on a cite but not yet run e2e in this project),
    ``"storage-only"`` (split-admitted but not serve-computable at b9867 — shards can be
    produced, but serving needs a worker activation kernel; SI-059), or ``"unadmitted"``
    (not in the ACTIVATION_TABLE — ff-split rejects it)."""
    if arch in VERIFIED_ARCHS:
        return "verified"
    if arch in STORAGE_ONLY_ARCHS:
        return "storage-only"
    if arch in ACTIVATION_TABLE:
        return "expected-supported"
    return "unadmitted"


# ggml quant/dtype -> the ff_split §3.2 lowercase tag.
_GGML_TAG = {t: t.name.lower() for t in GGMLQuantizationType}


@dataclass
class SourceFacts:
    hidden_size: int
    ffn_intermediate_size: int
    n_layers: int
    n_routed_experts_per_layer: int
    router_top_k: int
    n_shared_experts_per_layer_kv: int | None
    weight_dtype_or_quant: str
    activation_fn: str  # from the arch table (not a KV)


def _kv(reader, key):
    f = reader.get_field(key)
    return f.contents() if f is not None else None


def read_source_facts(reader, arch: str, classification, mtp_count: int = 0) -> SourceFacts:
    """Read the §9-relevant facts from the source header + classifier evidence.

    ``mtp_count`` (T24 inc-2, finding #1): the number of trailing NextN/MTP blocks
    (``<arch>.nextn_predict_layers``). The §9 ``n_layers`` compared against the swarm is the
    TRUNK block count — block_count minus the MTP head block(s) — matching the engine's
    ``llama_model_n_layer`` (which excludes NextN blocks) and the 3.5 convention (n_layers ==
    trunk). Zero for every non-MTP source (unchanged)."""
    def llm(attr):
        return getattr(Keys.LLM, attr).format(arch=arch)

    hidden = _kv(reader, llm("EMBEDDING_LENGTH"))
    ffn = _kv(reader, llm("EXPERT_FEED_FORWARD_LENGTH"))
    block_count = _kv(reader, llm("BLOCK_COUNT"))
    n_layers = (block_count - mtp_count) if block_count is not None else None
    expert_count = _kv(reader, llm("EXPERT_COUNT"))
    top_k = _kv(reader, llm("EXPERT_USED_COUNT"))
    shared_kv = _kv(reader, llm("EXPERT_SHARED_COUNT"))

    if arch not in ACTIVATION_TABLE:
        raise FFSplitError(
            EXIT_SOURCE,
            f"cannot verify activation_fn: arch {arch!r} not in the b9867 arch->activation "
            f"table (add it with a source cite)",
            branch="activation")

    # Normalize the table's activation through the single-authority registry: this is
    # the relu2 -> relu_sqr conversion/split-time mapping site (expert_backend v0v5 §2).
    # Today's table values are already canonical, so this is a passthrough that pins the
    # tokens to the registry and lets a future arch entry carry an HF source spelling.
    try:
        activation_fn = normalize_activation(ACTIVATION_TABLE[arch])
    except ValueError as exc:
        raise FFSplitError(EXIT_SOURCE, f"activation_fn for arch {arch!r}: {exc}",
                           branch="activation") from exc

    return SourceFacts(
        hidden_size=hidden,
        ffn_intermediate_size=ffn,
        n_layers=n_layers,
        n_routed_experts_per_layer=expert_count,
        router_top_k=top_k,
        n_shared_experts_per_layer_kv=shared_kv,
        weight_dtype_or_quant=_derive_weight_tag(reader, classification),
        activation_fn=activation_fn,
    )


def check_activation_layout(facts, classification) -> None:
    """The arch's activation and each layer's STRUCTURALLY-derived layout must be an
    admitted combination (expert_backend v0v5 §2 combination matrix, the single vocabulary
    authority). ``classify_source`` derives the layout purely from the routed-weight tensor
    set; this binds it to the arch's activation so a MALFORMED source is rejected LOUDLY
    rather than silently relabelled:

      * a ``relu_sqr`` (nemotron_h_moe) source that carries a gate tensor classifies as
        ``gated_separate`` — relu² admits ONLY ``ungated`` (the engine aborts on a gated
        relu², llama-graph.cpp:2160-2166), so this FAILS here;
      * a gated arch (``silu``/etc.) source that is MISSING its gate classifies as
        ``ungated`` — those admit only ``gated_separate``, so this FAILS here (a broken
        gated source is never silently split as ungated)."""
    act = facts.activation_fn
    for layer in sorted(classification.moe_layers):
        layout = classification.layer_layout(layer)
        if not activation_layout_compatible(act, layout):
            raise FFSplitError(
                EXIT_SOURCE,
                f"layer {layer}: activation_fn={act!r} does not admit the source-derived "
                f"ffn_layout={layout!r} (expert_backend v0v5 §2 combination matrix) — a "
                f"malformed source (e.g. a gate tensor on an ungated relu² arch, or a "
                f"missing gate on a gated arch)",
                branch="activation-layout")


def check_seam_width_contract(reader, arch: str) -> None:
    """SI-026 fail-closed: the routed-expert hidden width MUST equal the seam width.

    The seam captures the routed-expert-block ENTRY activation at the model's ``n_embd``
    (the seam width). ``nemotron_h_moe`` supports a MoE *latent* projection: when
    ``<arch>.moe_latent_size > 0`` the experts run at ``moe_latent_size`` (nemotron-h.cpp:44
    ``moe_n_embd = moe_latent_size > 0 ? moe_latent_size : n_embd``), a DIFFERENT width the
    head folds back with ``ffn_latent_up`` AFTER the block (nemotron-h.cpp:238-239). That
    dimension change is a new contract v0 does not carry: absorbing it silently would ship a
    head whose seam-captured activation width no longer matches the shard tensors. Reject it
    LOUDLY (never absorbed). ``moe_latent_size`` absent or 0 => no latent projection => the
    experts run at the seam width, which is the only shape v0 supports.

    Generic over archs: the ``%s.moe_latent_size`` KV is absent for every non-latent arch
    (=> None => pass); only a source that actually declares a positive latent width fails."""
    latent = _kv(reader, f"{arch}.moe_latent_size")
    if latent is not None and int(latent) > 0:
        raise FFSplitError(
            EXIT_SOURCE,
            f"source declares {arch}.moe_latent_size={int(latent)} > 0: the routed experts run "
            f"at a latent hidden width that differs from the seam width (n_embd) — this "
            f"dimension contract is not supported in v0 and is FAIL-CLOSED (SI-026); never "
            f"silently absorbed",
            branch="latent-width")


def _derive_weight_tag(reader, classification) -> str:
    """weight_dtype_or_quant (hld §6.4): general.file_type name lowercased when
    present, else the uniform routed-expert ggml type tag; non-uniform => fatal."""
    ft = _kv(reader, Keys.General.FILE_TYPE)
    if ft is not None:
        try:
            from gguf.constants import LlamaFileType
            return LlamaFileType(ft).name.lower().removeprefix("mostly_")
        except Exception:
            pass  # fall through to the routed-expert type tag
    types = set()
    for comps in classification.routed.values():
        for group in comps.values():
            types.add(group.ggml_type())
    if len(types) != 1:
        raise FFSplitError(
            EXIT_SOURCE,
            f"cannot verify weight_dtype_or_quant: routed experts have non-uniform ggml types "
            f"{sorted(t.name for t in types)}",
            branch="weight-dtype")
    return _GGML_TAG[types.pop()]


def cross_check(facts: SourceFacts, classification, meta) -> None:
    """Compare swarm ``model.metadata`` (``meta``) against source evidence; raise
    the first mismatch (exit 3) naming the field. ``meta`` is a ff_swarm
    ModelMetadata."""
    def eq(field, source_val, swarm_val):
        if source_val is None:
            raise FFSplitError(EXIT_SOURCE,
                               f"cannot verify {field}: source GGUF carries no evidence",
                               branch="metadata")
        if source_val != swarm_val:
            raise FFSplitError(
                EXIT_SOURCE,
                f"metadata mismatch on {field}: source={source_val!r} swarm={swarm_val!r}",
                branch="metadata")

    eq("hidden_size", facts.hidden_size, meta.hidden_size)
    eq("ffn_intermediate_size", facts.ffn_intermediate_size, meta.ffn_intermediate_size)
    eq("n_layers", facts.n_layers, meta.n_layers)
    eq("n_routed_experts_per_layer", facts.n_routed_experts_per_layer,
       meta.n_routed_experts_per_layer)
    eq("router_top_k", facts.router_top_k, meta.router_top_k)
    eq("weight_dtype_or_quant", facts.weight_dtype_or_quant, meta.weight_dtype_or_quant)
    eq("activation_fn", facts.activation_fn, meta.activation_fn)
    # activation_dtype: not-evaluable at source; ff_swarm already enum-validated it (SI-C).

    # n_shared: prefer the KV when the arch carries one, else the classifier count.
    if facts.n_shared_experts_per_layer_kv is not None:
        eq("n_shared_experts_per_layer", facts.n_shared_experts_per_layer_kv,
           meta.n_shared_experts_per_layer)
    elif classification.n_shared != meta.n_shared_experts_per_layer:
        raise FFSplitError(
            EXIT_SOURCE,
            f"metadata mismatch on n_shared_experts_per_layer: classifier="
            f"{classification.n_shared!r} swarm={meta.n_shared_experts_per_layer!r}",
            branch="metadata")

    # moe_layers: classifier layers-with-routed-experts must equal metadata, both
    # directions fatal (§9). Domain is [0, n_layers) (mtp empty in v0).
    src_moe = set(classification.moe_layers)
    swarm_moe = set(meta.moe_layers)
    if src_moe != swarm_moe:
        only_src = sorted(src_moe - swarm_moe)
        only_swarm = sorted(swarm_moe - src_moe)
        raise FFSplitError(
            EXIT_SOURCE,
            f"moe_layers mismatch: source-only={only_src} swarm-only={only_swarm}",
            branch="metadata")

    # F4/SI-029: ffn_layout_by_layer is LOAD-BEARING. When the swarm declares a per-layer
    # layout, the DECLARED layout must equal the layout the classifier derived from the
    # source tensor set for that layer; a mismatch (e.g. all-fused declared vs a separate
    # source) is fatal, naming BOTH values — never syntax-checked-then-discarded.
    declared = getattr(meta, "ffn_layout_by_layer", None)
    if declared:
        for layer in sorted(classification.moe_layers):
            want = declared.get(layer)
            if want is None:
                continue  # key-coverage vs moe_layers is a swarm-validation concern
            got = classification.layer_layout(layer)
            if want != got:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"ffn_layout_by_layer mismatch on layer {layer}: swarm declared "
                    f"{want!r} but the source classifies as {got!r}",
                    branch="metadata")
