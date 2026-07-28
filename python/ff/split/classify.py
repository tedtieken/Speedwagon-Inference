"""Source-tensor classification (ff_split_v0_v8 §6.1, made concrete in hld §4).

Every source tensor is classified via gguf-py's ``TensorNameMap`` into one of:
routed expert / shared expert / router gate / non-MoE (pass-through) — with two
fatal branches, ``fused`` and ``stale-mapping`` (unrecognized MoE marker), and a
conservative ``unsupported-arch`` guard up front (hld P3; parity with ghost §2
item 6: unknown arch => is_routed_expert_tensor_name false => the loader would
reject, so we never emit a head it must refuse).

Pattern A (per-expert 2D tensors ``blk.N.ffn_gate_exps.M.weight``) and Pattern B
(one packed 3D tensor with the expert dim outermost) are detected per
(layer, component); the detected pattern is uniform across layers and recorded in
the manifest (P8). Fused sources are rejected before any pattern concern.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gguf.constants import GGML_QUANT_SIZES, MODEL_ARCH_NAMES, MODEL_TENSOR, Keys
from gguf.tensor_mapping import TensorNameMap

from ff_swarm.ffn_layout import (
    FFN_LAYOUTS,
    LAYOUT_GATED_FUSED,
    LAYOUT_GATED_SEPARATE,
    LAYOUT_UNGATED,
)

from .errors import EXIT_ALIGN, EXIT_SOURCE, FFSplitError

# MODEL_TENSOR class -> disposition (hld §4 table).
_ROUTED = {
    MODEL_TENSOR.FFN_GATE_EXP: "gate",
    MODEL_TENSOR.FFN_UP_EXP: "up",
    MODEL_TENSOR.FFN_DOWN_EXP: "down",
}
_SHEXP = {
    MODEL_TENSOR.FFN_GATE_SHEXP,
    MODEL_TENSOR.FFN_UP_SHEXP,
    MODEL_TENSOR.FFN_DOWN_SHEXP,
    MODEL_TENSOR.FFN_GATE_INP_SHEXP,
}
_SHEXP_COMPONENT = {
    MODEL_TENSOR.FFN_GATE_SHEXP: "gate",
    MODEL_TENSOR.FFN_UP_SHEXP: "up",
    MODEL_TENSOR.FFN_DOWN_SHEXP: "down",
    MODEL_TENSOR.FFN_GATE_INP_SHEXP: "gate_inp",
}
# The router gate (ffn_gate_inp). NOTE (v9 §3.2 / §6.1 item 6, router-bias): the
# router-side bias `ffn_gate_inp.bias` (gpt-oss ships one — openai-moe.cpp:52) affects
# routing BEFORE the seam — it is head-side ONLY and is never a routed-expert bias
# SIDECAR. It classifies to _ROUTER here (not _ROUTED), so it lands in head_tensors,
# never in routed_bias; a router bias is NOT the SI-023 expert-bias role. The per-layer
# "exactly one router gate" uniqueness check counts only the router gate WEIGHT (2-20a:
# D-2-20a-1); the router bias passes through to the head like the router itself. (The
# 2-20-core placeholder failed LOUDLY on a router bias because no bias-bearing arch was
# yet admitted; gpt-oss is that arch, and v9 makes the router bias head-side, so the
# honest behavior is to admit it head-side, not to reject a valid model.)
_ROUTER = {MODEL_TENSOR.FFN_GATE_INP}
_FUSED = {MODEL_TENSOR.FFN_GATE_UP_EXP}
COMPONENTS = ("gate", "up", "down")

# ff-split v0v9 §6.1 item 5 / §7 (amended 2026-07-15, SI-027): the fused
# FFN_GATE_UP_EXP tensor splits under `gated_fused` ONLY for architectures on the b9867
# fused allowlist. A fused tensor on any OTHER architecture still fails the classifier's
# `fused` branch (the pre-2-20c behavior, preserved). deepseek32 loads separate and is
# deliberately NOT fused-capable (§7). This is the arch-level gate; the activation↔layout
# combination matrix (ff_swarm.activation._LAYOUT_COMPAT) is the second, orthogonal gate.
# Of this set, only deepseek2 + qwen35moe are also in the b9867 splitter ACTIVATION_TABLE
# (source_check) and gguf-py-known today; the rest enter with a source cite when admitted.
# NOTE (spelling): v9 §7 writes "deepseek2ocr", but gguf-py's MODEL_ARCH_NAMES at b9867
# spells it "deepseek2-ocr" (hyphenated) — the allowlist must match the string
# resolve_arch_enum actually sees, so the gguf-py spelling is authoritative here (recorded
# in SPEC_ISSUES.md SI-033). At b9867 the archs whose TensorNameMap actually maps
# FFN_GATE_UP_EXP are {cohere2moe, deepseek2-ocr, gemma4, mistral4, qwen35moe, qwen3next};
# `mistral4` is NOT on §7's allowlist, so a fused mistral4 source is correctly rejected.
FUSED_ARCH_ALLOWLIST = frozenset({
    "deepseek2", "qwen35moe", "deepseek2-ocr", "cohere2moe", "qwen3next", "gemma4",
})
# The single fused routed-WEIGHT component token (the [H, 2I] carry-fused tensor; first I
# columns gate, second I up — v9 §3.2). It is NOT a member of COMPONENTS (gate/up/down):
# it forms its own {gate_up, down} => gated_fused layout key.
FUSED_COMPONENT = "gate_up"

# ff-split v0v9 §3.2 FFN-layout vocabulary (the "exactly 3 weights" invariant is
# gone; the WEIGHT component set of a layer determines the layout). gated_fused and
# ungated are the REPRESENTATION targets: the writer/manifest/reader machinery below
# knows how to describe them, but the classifier only *reaches* gated_separate from a
# source in 2-20-core — a fused source still fails the fused branch (flipped in 2-20c)
# and an ungated source still fails the coverage branch (flipped in 2-20b). The vocab
# is cited here rather than re-invented (token strings from ff_swarm.ffn_layout, the
# single code-authority); the WEIGHT-component→layout map is the source of truth the
# shard's `speedwagon.ffn_layout` key must agree with.
# WEIGHT component set (frozenset) -> layout (ff-split v0v9 §3.2). "gate_up" is the
# fused component (FFN_GATE_UP_EXP); physical weight count = len(set), logical
# projection count = 3 for gated (separate or fused), 2 for ungated.
_LAYOUT_BY_WEIGHTS = {
    frozenset({"gate", "up", "down"}): LAYOUT_GATED_SEPARATE,
    frozenset({"gate_up", "down"}): LAYOUT_GATED_FUSED,
    frozenset({"up", "down"}): LAYOUT_UNGATED,
}
_LOGICAL_PROJECTIONS = {LAYOUT_GATED_SEPARATE: 3, LAYOUT_GATED_FUSED: 3, LAYOUT_UNGATED: 2}

_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_PATTERN_A_RE = re.compile(r"^(blk\.\d+\..*)\.(\d+)\.(weight|bias)$")
_QWEN35_SHEXP_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate_inp|gate|up|down)_shexp(?:\.(\d+))?\.weight$")
# MoE markers that make an *unclassifiable* name a stale-mapping fatal (§6.1 item 7).
_MOE_MARKERS = ("_exps", "_shexp", "gate_inp")


def layout_of(weight_components) -> str:
    """Map a WEIGHT-component set to its ff-split v0v9 layout, or raise a coverage
    fatal naming the unrecognized set (defense in depth — the classifier's own
    fused/coverage fail-fasts fire first for the sets that are out of v0-core scope)."""
    key = frozenset(weight_components)
    layout = _LAYOUT_BY_WEIGHTS.get(key)
    if layout is None:
        raise FFSplitError(EXIT_SOURCE,
                           f"routed weight components {sorted(weight_components)} do not form a "
                           f"known FFN layout ({', '.join(FFN_LAYOUTS)})",
                           branch="coverage")
    return layout


def logical_projection_count(layout: str) -> int:
    return _LOGICAL_PROJECTIONS[layout]


# Canonical shard WEIGHT write order per layout (v0v9 §3.2.1 "layout weights in
# canonical component order (gate, up, down — or gate_up, down)").
_WEIGHT_ORDER = {
    LAYOUT_GATED_SEPARATE: ("gate", "up", "down"),
    LAYOUT_GATED_FUSED: ("gate_up", "down"),
    LAYOUT_UNGATED: ("up", "down"),
}


def weight_order(layout: str) -> tuple:
    """The canonical routed-WEIGHT component order for a layout's shard tensors."""
    return _WEIGHT_ORDER[layout]


@dataclass
class RoutedGroup:
    component: str
    pattern: str                         # "A" | "B"
    packed: object | None = None         # ReaderTensor (Pattern B)
    per_expert: dict = field(default_factory=dict)  # expert_id -> ReaderTensor (Pattern A)

    def expert_tensor(self, expert_id: int):
        """The ReaderTensor-or-slice bytes for one expert of this component."""
        if self.pattern == "B":
            return self.packed.data[expert_id]
        return self.per_expert[expert_id].data

    def ggml_type(self):
        return (self.packed if self.pattern == "B" else next(iter(self.per_expert.values()))).tensor_type


@dataclass
class Classification:
    arch: str
    n_layers: int
    n_experts: int
    n_shared: int
    pattern: str                          # overall "A" | "B"
    moe_layers: list                      # sorted layers carrying routed experts
    routed: dict                          # layer -> {component -> RoutedGroup} (WEIGHTS)
    routed_names: dict                    # layer -> [source tensor names that are routed WEIGHTS]
    head_tensors: dict                    # name -> ReaderTensor (non-routed, source order)
    # SI-023 / ff-split v0v9 §3.2: routed-expert BIAS sidecars, a role DISTINCT from
    # weights (the b9867 try_suffixes collapse made these overwrite the weights). Empty
    # for the no-bias sources of 2-20-core's incumbents; populated for a bias-carrying
    # source. Biases stay REAL in the head and are ALSO sliced into shards.
    routed_bias: dict = field(default_factory=dict)   # layer -> {component -> RoutedGroup} (BIAS)
    bias_names: dict = field(default_factory=dict)     # layer -> [source bias tensor names]
    layout: dict = field(default_factory=dict)         # layer -> ffn_layout (v0v9 §3.2)

    def layer_layout(self, layer: int) -> str:
        """The ff-split v0v9 FFN layout of a routed (MoE) layer."""
        return self.layout[layer]

    def has_bias(self, layer: int) -> bool:
        return layer in self.routed_bias and bool(self.routed_bias[layer])


def resolve_arch_enum(arch: str):
    """Map the GGUF ``general.architecture`` string to a MODEL_ARCH enum, or
    raise the unsupported-arch branch (exit 3)."""
    name_to_arch = {v: k for k, v in MODEL_ARCH_NAMES.items()}
    if arch not in name_to_arch:
        raise FFSplitError(
            EXIT_SOURCE,
            f"unsupported architecture {arch!r}: not known to gguf-py "
            f"(update gguf-py / TensorNameMap to add it)",
            branch="unsupported-arch")
    return name_to_arch[arch]


def _split_name(name: str):
    """Return (lookup_key, expert_id_or_None, kind) where ``kind`` ∈ {"weight",
    "bias", None}. Strips a trailing Pattern-A ``.M`` expert index so the base name
    matches TensorNameMap (F6), and — crucially for SI-023 — carries the tensor's
    own ``.weight`` / ``.bias`` suffix out so the caller can keep weight and bias in
    DISTINCT roles instead of collapsing them via ``try_suffixes``."""
    m = _PATTERN_A_RE.match(name)
    if m:
        return f"{m.group(1)}.{m.group(3)}", int(m.group(2)), m.group(3)
    for suf in ("weight", "bias"):
        if name.endswith("." + suf):
            return name, None, suf
    return name, None, None


def _normalize(name: str):
    """Return (lookup_key, expert_id_or_None) — the pre-SI-023 helper kept for the
    ``routed_disposition`` cross-language equivalence leg; delegates to ``_split_name``."""
    lookup, expert_id, _kind = _split_name(name)
    return lookup, expert_id


def routed_disposition(arch: str, name: str, n_layers: int = 64) -> str:
    """The per-name disposition classify_source assigns, exposed for the todo-2-5
    L-CLASSIFY cross-language equivalence leg (BLOCKER-1). Returns one of
    ``routed`` | ``routed-bias`` | ``shexp`` | ``router`` | ``fused`` | ``stale`` |
    ``other`` | ``unsupported-arch``. A routed-expert BIAS is ``routed-bias`` — a
    DISTINCT verdict from ``routed`` (SI-023): biases stay head-real and are never
    ghosted, so the C++ ghost classifier must NOT treat them as routed weights.
    Reuses the SAME authority classify_source uses —
    ``resolve_arch_enum`` + gguf-py ``TensorNameMap`` + the module ``_ROUTED`` /
    ``_SHEXP`` / ``_ROUTER`` / ``_FUSED`` / ``_MOE_MARKERS`` tables + ``_normalize``
    — so a name is classified in exactly one place. The C++ live-load classifier
    ``ff::is_routed_expert_tensor_name`` is a SECOND implementation (SI-016: two
    implementations, equivalence-proven-by-test + fail-closed on unknown arch); the
    ``routed`` verdict here is what that test asserts the C++ side must reproduce.
    ``test_classify_disposition_mirrors_classify_source`` pins that this helper's
    ``routed`` verdict == ``classify_source().routed_names`` membership on real
    fixtures, so the split hot path and this helper cannot drift."""
    try:
        arch_enum = resolve_arch_enum(arch)
    except FFSplitError as e:
        if getattr(e, "branch", None) == "unsupported-arch":
            return "unsupported-arch"
        raise
    nm = TensorNameMap(arch_enum, n_layers)
    lookup, _expert_id, kind = _split_name(name)
    cls = nm.get_type(lookup, try_suffixes=(".weight", ".bias"))
    if cls in _FUSED:
        # v9 §7 (2-20c): a fused WEIGHT on a fused-allowlisted arch is a routed expert
        # (ghosted + split); on any other arch it stays the `fused` reject. A fused BIAS
        # sidecar is forbidden on every arch (§3.2) — never "routed" (keeps the C++ ghost
        # equivalence: is_routed_expert_tensor_name matches only the fused .weight forms).
        if arch in FUSED_ARCH_ALLOWLIST and kind != "bias":
            return "routed"
        return "fused"
    if cls in _ROUTED:
        return "routed-bias" if kind == "bias" else "routed"
    if cls is None:
        norm = lookup.lower()
        return "stale" if any(mk in norm for mk in _MOE_MARKERS) else "other"
    if cls in _SHEXP:
        return "shexp"
    if cls in _ROUTER:
        return "router"
    return "other"


def _reader_kv(reader, key: str):
    field = reader.get_field(key)
    return field.contents() if field is not None else None


def _resolve_shared_count(reader, arch: str, moe_layers, shexp_tensors: dict,
                          declared: int | None) -> int:
    """Resolve and validate the source's shared-expert count.

    Most b9867 architectures own an explicit ``expert_shared_count`` contract, so
    their prior fail-closed behavior is preserved.  Qwen3.5/3.6 is the one admitted
    exception: its pinned loader does not read that KV.  It constructs exactly one
    unindexed gated shared FFN from four named tensors on every MoE block, with the
    dimensions supplied by ``embedding_length`` and
    ``expert_shared_feed_forward_length`` (qwen35moe.cpp:4-6, :57-62, :97-106,
    :109-133 at b9867).  Only that complete, shape-consistent contract proves 1.
    """
    declared_count = None if declared is None else int(declared)
    has_shared = bool(shexp_tensors)
    if arch != "qwen35moe":
        if declared_count is None and has_shared:
            raise FFSplitError(
                EXIT_SOURCE,
                "source has shared-expert tensors but no derivable expert_shared_count",
                branch="metadata")
        return declared_count if declared_count is not None else 0

    if not has_shared:
        if declared_count not in (None, 0):
            raise FFSplitError(
                EXIT_SOURCE,
                f"qwen35moe expert_shared_count={declared_count} conflicts with no "
                "shared-expert tensor contract",
                branch="metadata")
        return 0

    hidden = _reader_kv(reader, Keys.LLM.EMBEDDING_LENGTH.format(arch=arch))
    shared_ff = _reader_kv(
        reader, Keys.LLM.EXPERT_SHARED_FEED_FORWARD_LENGTH.format(arch=arch))
    if hidden is None or shared_ff is None or int(hidden) <= 0 or int(shared_ff) <= 0:
        raise FFSplitError(
            EXIT_SOURCE,
            "qwen35moe shared-expert tensors require positive embedding_length and "
            "expert_shared_feed_forward_length to prove their b9867 shapes",
            branch="metadata")
    hidden = int(hidden)
    shared_ff = int(shared_ff)

    expected_layers = set(int(layer) for layer in moe_layers)
    actual_layers = set(shexp_tensors)
    if None in actual_layers:
        names = sorted(tensor.name for tensors in shexp_tensors[None].values()
                       for tensor in tensors)
        raise FFSplitError(
            EXIT_SOURCE,
            f"qwen35moe shared-expert tensors are not block-scoped: {names}",
            branch="coverage")
    if actual_layers != expected_layers:
        raise FFSplitError(
            EXIT_SOURCE,
            "qwen35moe shared-expert layers do not match routed MoE layers: "
            f"missing={sorted(expected_layers - actual_layers)} "
            f"extra={sorted(actual_layers - expected_layers)}",
            branch="coverage")

    required = {"gate_inp", "gate", "up", "down"}
    expected_shapes = {
        "gate_inp": (hidden,),
        "gate": (hidden, shared_ff),
        "up": (hidden, shared_ff),
        "down": (shared_ff, hidden),
    }
    for layer in sorted(expected_layers):
        components = {}
        indexed = []
        invalid = []
        for tensor_class, tensors in shexp_tensors[layer].items():
            component = _SHEXP_COMPONENT[tensor_class]
            for tensor in tensors:
                match = _QWEN35_SHEXP_RE.fullmatch(tensor.name)
                if match is None or int(match.group(1)) != layer or match.group(2) != component:
                    invalid.append(tensor.name)
                    continue
                if match.group(3) is not None:
                    indexed.append(tensor.name)
                    continue
                if component in components:
                    invalid.append(tensor.name)
                    continue
                components[component] = tensor
        if indexed:
            raise FFSplitError(
                EXIT_SOURCE,
                f"layer {layer}: indexed qwen35moe shared-expert layouts are ambiguous "
                f"and unsupported by b9867: {sorted(indexed)}",
                branch="coverage")
        if invalid:
            raise FFSplitError(
                EXIT_SOURCE,
                f"layer {layer}: shared-expert tensors do not match the exact b9867 "
                f"qwen35moe names: {sorted(invalid)}",
                branch="coverage")
        present = set(components)
        if present != required:
            raise FFSplitError(
                EXIT_SOURCE,
                f"layer {layer}: incomplete qwen35moe shared-expert component set: "
                f"missing={sorted(required - present)} extra={sorted(present - required)}",
                branch="coverage")
        for component in sorted(required):
            shape = tuple(int(value) for value in components[component].shape)
            if shape != expected_shapes[component]:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"layer {layer}: qwen35moe shared-expert {component} shape {shape} "
                    f"!= b9867 shape {expected_shapes[component]}",
                    branch="coverage")

    if declared_count is not None and declared_count != 1:
        raise FFSplitError(
            EXIT_SOURCE,
            f"qwen35moe expert_shared_count={declared_count} conflicts with the complete "
            "unindexed b9867 tensor contract, which proves exactly 1",
            branch="metadata")
    return 1


def classify_source(reader, arch: str, n_layers: int, n_experts: int,
                    n_shared: int | None, mtp_layers=()) -> Classification:
    arch_enum = resolve_arch_enum(arch)
    # The normalized namespace includes trailing MTP/NextN blocks.  b9867 uses the
    # ordinary FFN tensor classes for their routed experts; only the ``nextn.*``
    # auxiliaries are special.  Give TensorNameMap the complete block span so those
    # routed weights classify normally, then keep the auxiliaries on the head by role.
    mtp_set = set(int(x) for x in (mtp_layers or ()))
    map_layers = max([int(n_layers), *(x + 1 for x in mtp_set)])
    nm = TensorNameMap(arch_enum, map_layers)

    routed: dict = {}
    routed_names: dict = {}
    bias_names: dict = {}
    head_tensors: dict = {}
    # gather per (layer, component): packed tensor and/or per-expert tensors.
    # SI-023: WEIGHT and BIAS are kept in SEPARATE maps (the same (layer, comp) key
    # is a different role by suffix) so neither can overwrite the other.
    b_packed: dict = {}         # (layer, comp) -> ReaderTensor        [WEIGHT, Pattern B]
    a_experts: dict = {}        # (layer, comp) -> {expert_id: RT}      [WEIGHT, Pattern A]
    b_packed_bias: dict = {}    # (layer, comp) -> ReaderTensor        [BIAS,   Pattern B]
    a_experts_bias: dict = {}   # (layer, comp) -> {expert_id: RT}      [BIAS,   Pattern A]
    shexp_counts: dict = {}   # layer -> component-count
    shexp_tensors: dict = {}  # layer -> MODEL_TENSOR class -> [ReaderTensor]
    router_counts: dict = {}  # layer -> count

    for t in reader.tensors:
        name = t.name
        blk = _BLK_RE.match(name)
        layer = int(blk.group(1)) if blk else None

        lookup, expert_id, kind = _split_name(name)
        cls = nm.get_type(lookup, try_suffixes=(".weight", ".bias"))

        if cls in _FUSED:
            # ff-split v0v9 §6.1 item 5 / §7 (2-20c, SI-027): a fused FFN_GATE_UP_EXP WEIGHT
            # on a fused-allowlisted arch is a routed expert under `gated_fused` (carry-fused
            # Option A — the [H, 2I] slab is sliced per expert verbatim; NO un-fusing, the
            # gate/up midpoint is never split). On any non-allowlisted arch, and for any fused
            # SIDECAR (bias/scale — all fused sidecars are forbidden, §3.2), it stays fatal.
            if arch not in FUSED_ARCH_ALLOWLIST:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"fused expert tensor {name!r} classifies as {cls.name} on arch {arch!r}, "
                    f"which is not on the fused allowlist {sorted(FUSED_ARCH_ALLOWLIST)} "
                    f"(v9 §7) — convert the source to unfused experts",
                    branch="fused")
            if kind == "bias":
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"fused sidecar {name!r} ({cls.name}) — all fused-layout sidecars are "
                    f"forbidden in v0 (ff-split v0v9 §3.2 scope restriction)",
                    branch="fused")
            comp = FUSED_COMPONENT
            routed_names.setdefault(layer, []).append(name)
            if expert_id is None:  # Pattern B packed fused tensor [H, 2I, n_experts]
                b_packed[(layer, comp)] = t
            else:                  # Pattern A per-expert fused tensor
                a_experts.setdefault((layer, comp), {})[expert_id] = t
            continue

        if cls in _ROUTED:
            comp = _ROUTED[cls]
            if kind == "bias":
                # DISTINCT bias role (SI-023): head-real sidecar, sliced into shards.
                bias_names.setdefault(layer, []).append(name)
                if expert_id is None:
                    b_packed_bias[(layer, comp)] = t
                else:
                    a_experts_bias.setdefault((layer, comp), {})[expert_id] = t
            else:
                routed_names.setdefault(layer, []).append(name)
                if expert_id is None:  # Pattern B packed tensor
                    b_packed[(layer, comp)] = t
                else:                  # Pattern A per-expert tensor
                    a_experts.setdefault((layer, comp), {})[expert_id] = t
            continue

        if cls is None:
            norm = lookup.lower()
            if any(mk in norm for mk in _MOE_MARKERS):
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"tensor {name!r} carries an MoE marker but does not classify for arch "
                    f"{arch!r} — a stale or incomplete gguf-py TensorNameMap (update gguf-py)",
                    branch="stale-mapping")
            head_tensors[name] = t
            continue

        # mapped, non-routed class
        if cls in _SHEXP:
            shexp_counts[layer] = shexp_counts.get(layer, 0) + 1
            shexp_tensors.setdefault(layer, {}).setdefault(cls, []).append(t)
        elif cls in _ROUTER and kind != "bias":
            # Count only the router GATE WEIGHT for the per-layer uniqueness check. A
            # router-side BIAS (ffn_gate_inp.bias; gpt-oss ships one) is head-side and
            # is NOT a second router gate (v9 §3.2 / §6.1 item 6) — it still passes
            # through to head_tensors below.
            router_counts[layer] = router_counts.get(layer, 0) + 1
        head_tensors[name] = t

    # -- assemble RoutedGroups + detect pattern per (layer, component) --------
    routed, patterns_seen, moe_layers = _assemble_groups(
        b_packed, a_experts, n_experts, role="weight")
    # BIAS sidecars (SI-023): same Pattern A/B machinery, distinct role. Bias groups
    # ride the same pattern as the weights (a mixed pattern would already have failed
    # on the weights). Presence-uniformity is checked in the per-layer pass below.
    routed_bias, bias_patterns, _bias_layers = _assemble_groups(
        b_packed_bias, a_experts_bias, n_experts, role="bias")

    patterns_seen |= bias_patterns
    if len(patterns_seen) > 1:
        raise FFSplitError(EXIT_SOURCE,
                           f"source mixes Pattern A and Pattern B across layers ({patterns_seen})",
                           branch="coverage")
    pattern = patterns_seen.pop() if patterns_seen else "B"
    n_shared = _resolve_shared_count(
        reader, arch, moe_layers, shexp_tensors, n_shared)

    # -- per-moe-layer count cross-check (§9 step 5) + ffn_layout (v0v9 §3.2) --
    # layout is derived AFTER the missing-component check so an incomplete/ungated
    # source still surfaces the exact coverage message (2-20-core reaches only
    # gated_separate; fused/ungated stay rejected upstream -> 2-20c/b).
    layout: dict = {}
    for layer in sorted(moe_layers):
        comps = routed.get(layer, {})
        # The routed WEIGHT component set determines the layout (v0v9 §3.2; the "exactly 3
        # weights" invariant is gone). {up, down} => ungated (2-20b, flipped here); {gate,
        # up, down} => gated_separate; fused sources never reach this loop. An unrecognized
        # set is a coverage fatal: for a gated-shaped subset name the missing component(s)
        # (the historical message); otherwise the generic layout_of error. The activation↔
        # layout legality (a gate on an ungated arch, or a missing gate on a gated arch) is
        # bound to the arch in source_check.check_activation_layout — this loop is purely
        # structural, so an ungated tensor set is admitted here and the arch check rules it.
        if frozenset(comps.keys()) not in _LAYOUT_BY_WEIGHTS:
            missing = [c for c in COMPONENTS if c not in comps]
            if missing:
                raise FFSplitError(EXIT_SOURCE,
                                   f"layer {layer}: routed components {missing} missing",
                                   branch="coverage")
        layout[layer] = layout_of(comps.keys())
        if router_counts.get(layer, 0) != 1:
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer}: expected exactly one router gate (ffn_gate_inp), "
                               f"found {router_counts.get(layer, 0)}",
                               branch="coverage")
        if n_shared and shexp_counts.get(layer, 0) < n_shared:
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer}: expected shared-expert tensors for "
                               f"n_shared={n_shared}, found {shexp_counts.get(layer, 0)}",
                               branch="coverage")
        # Bias-sidecar presence is UNIFORM across a layer (v0v9 §3.2): a bias on some
        # components but not all is fatal. Bias sidecars are gated_separate-only (fused
        # sidecars are rejected; the only reachable layout in 2-20-core is separate).
        bcomps = set(routed_bias.get(layer, {}).keys())
        if bcomps and bcomps != set(comps):
            missing_b = sorted(set(comps) - bcomps)
            extra_b = sorted(bcomps - set(comps))
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer}: routed-expert bias sidecars are non-uniform — "
                               f"missing={missing_b} extra={extra_b} (bias presence must be "
                               f"uniform across a layer's components)",
                               branch="coverage")
        if bcomps and layout[layer] != LAYOUT_GATED_SEPARATE:
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer}: bias sidecars are only legal for "
                               f"{LAYOUT_GATED_SEPARATE} (got {layout[layer]})",
                               branch="coverage")

    return Classification(
        arch=arch, n_layers=n_layers, n_experts=n_experts, n_shared=n_shared,
        pattern=pattern, moe_layers=sorted(moe_layers), routed=routed,
        routed_names={k: sorted(v) for k, v in routed_names.items()},
        head_tensors=head_tensors,
        routed_bias=routed_bias,
        bias_names={k: sorted(v) for k, v in bias_names.items()},
        layout=layout)


def _assemble_groups(b_packed: dict, a_experts: dict, n_experts: int, *, role: str):
    """Assemble ``{layer: {component: RoutedGroup}}`` from the gathered Pattern-B
    packed tensors and Pattern-A per-expert tensors of ONE role (weight or bias),
    with the coverage + slab-alignment fail-fasts. Returns (groups, patterns_seen,
    layers). Shared by the weight and (SI-023) bias passes so the two roles use the
    identical slicing/verification logic."""
    groups: dict = {}
    patterns_seen: set = set()
    layers: set = set()
    for (layer, comp), packed in b_packed.items():
        if (layer, comp) in a_experts:
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer} component {comp!r} ({role}): mixed Pattern A and "
                               f"Pattern B tensors for the same routed component",
                               branch="coverage")
        # ne outermost == n_experts (numpy view outer dim, todo-4 §2 transcription)
        if packed.data.shape[0] != n_experts:
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer} component {comp!r} ({role}): packed expert tensor "
                               f"outer dim {packed.data.shape[0]} != n_experts {n_experts}",
                               branch="coverage")
        _check_slab_alignment(packed, n_experts, layer, comp)
        groups.setdefault(layer, {})[comp] = RoutedGroup(comp, "B", packed=packed)
        patterns_seen.add("B")
        layers.add(layer)

    for (layer, comp), experts in a_experts.items():
        idxs = sorted(experts)
        if idxs != list(range(n_experts)):
            raise FFSplitError(EXIT_SOURCE,
                               f"layer {layer} component {comp!r} ({role}): incomplete Pattern-A "
                               f"expert set {idxs}, expected 0..{n_experts - 1}",
                               branch="coverage")
        groups.setdefault(layer, {})[comp] = RoutedGroup(comp, "A", per_expert=experts)
        patterns_seen.add("A")
        layers.add(layer)

    return groups, patterns_seen, layers


def _check_slab_alignment(packed, n_experts: int, layer: int, comp: str) -> None:
    """Pattern B slab precondition (ff_split §7): per-expert byte slab must be a
    whole number of quant blocks. nbytes divisibility and block alignment are the
    exit-4 branch; ne_outer mismatch was already the exit-3 coverage branch."""
    nbytes = packed.n_bytes
    if nbytes % n_experts != 0:
        raise FFSplitError(EXIT_ALIGN,
                           f"layer {layer} component {comp!r}: packed tensor {nbytes} bytes not "
                           f"divisible by n_experts {n_experts} (quant block alignment)",
                           branch="alignment")
    slab = nbytes // n_experts
    _block, type_size = GGML_QUANT_SIZES[packed.tensor_type]
    if slab % type_size != 0:
        raise FFSplitError(EXIT_ALIGN,
                           f"layer {layer} component {comp!r}: per-expert slab {slab} not a whole "
                           f"number of {packed.tensor_type.name} blocks ({type_size} bytes)",
                           branch="alignment")
