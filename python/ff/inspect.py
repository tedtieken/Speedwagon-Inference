"""``ff model inspect`` — the size-S on-ramp: print the source metadata an operator needs
to author a swarm.yaml, by EXPOSING the existing pure split-time reads.

The stranger's very first move with a GGUF has been an undocumented guessing game
against the fatal §9 cross-check (author a whole ``model.metadata`` block, run
``ff split``, read ONE named mismatch, fix, repeat ×9 — and ``--dry-run`` is circular
because it loads+validates the swarm BEFORE opening the source). ``ff model inspect``
dissolves that: it reads the source header exactly as ``ff split`` does and prints

  1. the NINE cross-checked fields, in swarm.yaml KEY SPELLING, as a paste-ready
     ``model.metadata`` block (run ff model inspect, paste, done);
  2. the classification line (arch, layout family, activation, and the honest
     VERIFIED / expected-supported status — this model in/out of the proven set);
  3. the layer map (moe_layers, n_layers, tensor pattern) so the operator can
     choose an intercept set.

EXPOSE-DON'T-BUILD. Every read here is an existing pure function —
``classify_source`` (ff.split.classify), ``read_source_facts`` +
``check_seam_width_contract`` + ``check_activation_layout`` + ``support_status``
(ff.split.source_check), and the MTP detector (ff.split.run) — so the values ff
inspect prints are BY CONSTRUCTION the values the §9 cross-check expects. Metadata-only:
the source is read through the memmap ``GGUFReader`` (no tensor materialization, no
model load), so this runs in <2 s on a multi-GB file. Fail-loud in the house style: a
non-MoE / unreadable source exits nonzero with a diagnostic that says WHY, never a
stack trace.
"""

from __future__ import annotations

import json as _json
import sys
from dataclasses import dataclass, field

from gguf.constants import Keys

from .split.classify import classify_source
from .split.errors import EXIT_SOURCE, FFSplitError
from .split.gguf_io import read_source_metadata
from .split.canonical import _detect_mtp_layers
from .split.source_check import (
    check_activation_layout,
    check_seam_width_contract,
    read_source_facts,
    support_status,
)

# activation_dtype is NOT a source fact — it is the REOP wire/compute dtype, an
# operational choice enum-validated by ff_swarm (bf16|fp16|fp32). ff-head hardcodes the
# fp32 wire (D-060 (fp32 wire)), so fp32 is the paste-ready default; it is emitted with a marker so
# the operator knows this one line is theirs to set, not read from the model.
_ACTIVATION_DTYPE_DEFAULT = "fp32"

# swarm.yaml model.metadata key order (matches ff_swarm.validate._META_FIELDS and the
# shipped templates). The nine cross-checked fields + activation_dtype.
_META_ORDER = (
    "hidden_size",
    "ffn_intermediate_size",
    "activation_fn",
    "activation_dtype",
    "weight_dtype_or_quant",
    "n_layers",
    "n_routed_experts_per_layer",
    "n_shared_experts_per_layer",
    "router_top_k",
    "moe_layers",
)


@dataclass
class InspectResult:
    path: str
    arch: str
    pattern: str                 # "A" | "B"
    layout_family: str           # the FFN layout(s) across moe_layers (e.g. "gated_separate")
    support: str                 # "verified" | "expected-supported"
    n_layers: int
    moe_layers: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)   # the paste-ready block (10 keys)


class _FieldShim:
    """Minimal ``reader.get_field(...)`` return: exposes ``.contents()`` like a gguf-py
    ``ReaderField`` so ``read_source_facts`` / ``check_seam_width_contract`` are unchanged."""
    __slots__ = ("_value",)

    def __init__(self, value):
        self._value = value

    def contents(self):
        return self._value


class _TensorShim:
    """A ``ReaderTensor``-shaped view over a metadata-only ``TensorInfoView`` — enough of
    the interface ``classify_source`` touches: ``.name``, ``.tensor_type``, ``.n_bytes``,
    ``.shape``, and a ``.data`` whose ``.shape[0]`` is the numpy-outer (expert) dim.
    The bytes stay a memmap view (never materialized); the reshape only re-views the flat
    buffer so the packed-expert outer-dim check reads the true expert count."""
    __slots__ = ("name", "tensor_type", "n_bytes", "shape", "data")

    def __init__(self, info):
        self.name = info.name
        self.tensor_type = info.ggml_type
        self.n_bytes = info.n_bytes
        self.shape = info.shape
        # ggml dims are innermost-first; the LAST dim is the numpy-outer dim (== n_experts
        # for a packed routed tensor). Re-view the flat uint8 buffer as (outer, -1).
        outer = info.shape[-1] if info.shape else 1
        if info.data is None or outer <= 0 or info.n_bytes % outer:
            self.data = info.data
        else:
            self.data = info.data.reshape(outer, -1)


class _MetadataReader:
    """A ``GGUFReader``-shaped adapter backed by the one-pass metadata-only read. It
    exposes exactly the surface ``classify_source`` / ``read_source_facts`` /
    ``check_seam_width_contract`` / ``_detect_mtp_layers`` use — ``.tensors`` and
    ``.get_field(key)`` — so those authoritative functions run verbatim on a fast read."""

    def __init__(self, scalar_kvs: dict, infos: dict):
        self._kvs = scalar_kvs
        # Review-1 F2: read_source_metadata deliberately returns data=None for a tensor
        # whose declared payload runs past the end of the file (the F5 ghost-tolerant
        # convention). For ff model inspect the input is a SOURCE gguf, never a ghost head, so
        # a None payload means the file is truncated/corrupt — refuse HERE with a named
        # diagnostic; letting it through would crash classification with an operator-facing
        # AttributeError traceback (packed.data.shape on None).
        for i in infos.values():
            if i.data is None:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"tensor payload truncated/out-of-file: {i.name!r} declares a "
                    f"{i.n_bytes}-byte payload that runs past the end of the file — the "
                    f"GGUF is truncated or corrupt",
                    branch="truncated")
        self.tensors = [_TensorShim(i) for i in infos.values()]

    def get_field(self, key):
        return _FieldShim(self._kvs[key]) if key in self._kvs else None


def _kv(reader, key):
    f = reader.get_field(key)
    return f.contents() if f is not None else None


def _require_kvs(path, arch, triples) -> None:
    """Review-1 F1 (fail-loud contract): a valid MoE *container* can still be missing a
    required hparam KV (e.g. ``embedding_length``); copying the resulting ``None`` into
    the paste-ready block would print ``hidden_size: None`` and exit 0 — a non-pasteable
    block sold as done. Refuse instead: EVERY absent fact is named WITH its source KV so
    the operator knows exactly what the file lacks, and NO block is emitted.
    ``triples`` = (swarm field, ``Keys.LLM`` attr name, the value read)."""
    missing = [(fld, getattr(Keys.LLM, kv_attr).format(arch=arch))
               for fld, kv_attr, val in triples if val is None]
    if missing:
        detail = "; ".join(f"{fld} (missing KV {kv!r})" for fld, kv in missing)
        raise FFSplitError(
            EXIT_SOURCE,
            f"{path}: cannot author the metadata block — source GGUF carries no evidence "
            f"for {detail}. All nine cross-checked fields must be readable from the "
            f"source header, so no block is emitted.",
            branch="missing-kv")


def inspect_source(path) -> InspectResult:
    """Read a source GGUF's swarm-authoring facts by exposing the split-time reads.

    Raises ``FFSplitError`` (exit 3, the house source branch) on an unreadable file, a
    non-MoE source (no routed experts), or a MoE source whose arch/shape ff-split does
    not admit (unadmitted arch, latent width, malformed layout) — each with a named,
    WHY diagnostic. Returns an ``InspectResult`` on a readable, admitted MoE source.
    """
    path = str(path)

    # 1. one metadata-only memmap pass (no tensor materialization, no vocab decode) — the
    #    reason ff model inspect stays sub-2 s on a multi-GB file where a full GGUFReader is ~4 s.
    #    D-254 (multi-part source ingestion): a llama-gguf-split part name unions the
    #    tensor-info tables of ALL parts (KVs from part 1, split.* stripped) — without
    #    this, inspect on part 1 silently reports a truncated layer map (SI-038).
    try:
        from ff.split.multipart import SPLIT_KEYS, find_parts
        _parts = find_parts(path)
        if _parts is not None:
            scalar_kvs, infos = read_source_metadata(_parts[0])
            for _p in _parts[1:]:
                _, _more = read_source_metadata(_p)
                infos.update(_more)
            for _k in SPLIT_KEYS:
                scalar_kvs.pop(_k, None)
        else:
            scalar_kvs, infos = read_source_metadata(path)
    except FFSplitError:
        raise   # already a named diagnostic (e.g. the BE fallback's truncation refusal)
    except Exception as exc:  # noqa: BLE001 - any parse failure is one honest diagnostic
        raise FFSplitError(EXIT_SOURCE, f"cannot read GGUF {path}: {exc}",
                           branch="source-parse") from exc
    reader = _MetadataReader(scalar_kvs, infos)

    arch = scalar_kvs.get(Keys.General.ARCHITECTURE)
    if arch is None:
        raise FFSplitError(EXIT_SOURCE, f"{path}: no general.architecture KV — not a GGUF "
                           f"this tool can read", branch="source-parse")

    # 2. MoE-ness FIRST (confirm-loop fix 1, ordering): a normal dense GGUF legitimately
    #    omits the MoE-only KVs (expert_count etc.), so requiring them before knowing the
    #    source is MoE at all would mislabel every dense model `missing-kv` instead of the
    #    correct `not-moe`. The header's routed-expert declaration decides: expert_count
    #    present-and->0 => MoE (the remaining KVs are then REQUIRED, F1); absent-or-0 =>
    #    the not-moe refusal.
    mtp_layers = _detect_mtp_layers(reader)
    n_experts = _kv(reader, Keys.LLM.EXPERT_COUNT.format(arch=arch))
    if not n_experts:
        raise FFSplitError(
            EXIT_SOURCE,
            f"{path}: not a MoE source — no routed-expert declaration in the header "
            f"({arch}.expert_count absent or 0). ff model inspect only describes MoE models "
            f"that ff split can shard; a dense model has no experts to dispatch.",
            branch="not-moe")

    # 2b. the remaining classification INPUT (F1, MoE sources only): feeding a None (as 0)
    #     into classify_source would surface as a misleading stale-mapping/coverage fatal
    #     instead of naming the actually-missing KV. block_count - MTP block(s) == trunk.
    block_count = _kv(reader, Keys.LLM.BLOCK_COUNT.format(arch=arch))
    _require_kvs(path, arch, (("n_layers", "BLOCK_COUNT", block_count),))
    n_layers = block_count - len(mtp_layers)
    shared_kv = _kv(reader, Keys.LLM.EXPERT_SHARED_COUNT.format(arch=arch))

    # 3. classify (the same authority ff split uses). Fused/unsupported-arch/stale/
    #    coverage/alignment all propagate as FFSplitError diagnostics.
    classification = classify_source(reader, arch, n_layers, n_experts, shared_kv,
                                     mtp_layers=mtp_layers)
    if not classification.moe_layers:
        raise FFSplitError(
            EXIT_SOURCE,
            f"{path}: not a MoE source — no routed-expert tensors found (arch={arch!r}). "
            f"ff model inspect only describes MoE models that ff split can shard; a dense model "
            f"has no experts to dispatch.",
            branch="not-moe")

    # 4. seam-width fail-closed + read facts + activation↔layout legality (as in split).
    check_seam_width_contract(reader, arch)
    facts = read_source_facts(reader, arch, classification, mtp_count=len(mtp_layers))
    check_activation_layout(facts, classification)

    # 4b. F1: the remaining KV-sourced facts of the nine must all be present before a
    #     block is emitted (the other four cannot be None here: activation_fn and
    #     weight_dtype_or_quant raise inside read_source_facts when underivable,
    #     n_shared falls back to the classifier count, moe_layers is non-empty above).
    _require_kvs(path, arch, (
        ("hidden_size", "EMBEDDING_LENGTH", facts.hidden_size),
        ("ffn_intermediate_size", "EXPERT_FEED_FORWARD_LENGTH", facts.ffn_intermediate_size),
        ("router_top_k", "EXPERT_USED_COUNT", facts.router_top_k),
    ))

    # 5. derive the n_shared to report (the exact value the §9 cross-check compares):
    #    prefer the source KV, else the classifier count (mirrors source_check.cross_check).
    n_shared = shared_kv if shared_kv is not None else classification.n_shared

    metadata = {
        "hidden_size": facts.hidden_size,
        "ffn_intermediate_size": facts.ffn_intermediate_size,
        "activation_fn": facts.activation_fn,
        "activation_dtype": _ACTIVATION_DTYPE_DEFAULT,
        "weight_dtype_or_quant": facts.weight_dtype_or_quant,
        "n_layers": facts.n_layers,
        "n_routed_experts_per_layer": facts.n_routed_experts_per_layer,
        "n_shared_experts_per_layer": n_shared,
        "router_top_k": facts.router_top_k,
        "moe_layers": sorted(classification.moe_layers),
    }
    # Present in the canonical swarm key order (defensive: dict above is already ordered).
    metadata = {k: metadata[k] for k in _META_ORDER}

    layouts = sorted({classification.layer_layout(L) for L in classification.moe_layers})
    layout_family = layouts[0] if len(layouts) == 1 else ", ".join(layouts)

    return InspectResult(
        path=path, arch=arch, pattern=classification.pattern,
        layout_family=layout_family, support=support_status(arch),
        n_layers=facts.n_layers, moe_layers=sorted(classification.moe_layers),
        metadata=metadata)


# -- rendering -----------------------------------------------------------------


def _scalar(v) -> str:
    """Render a metadata scalar as it appears in swarm.yaml (bare token / int)."""
    return str(v)


def render_yaml_block(result: InspectResult) -> str:
    """The paste-ready ``model.metadata`` block: paste directly under ``model:`` in a
    swarm.yaml (2-space indent for ``metadata:``, 4-space keys, matching the templates)."""
    lines = ["  metadata:"]
    for k in _META_ORDER:
        v = result.metadata[k]
        if k == "moe_layers":
            lines.append(f"    {k}: [{', '.join(str(x) for x in v)}]")
        else:
            lines.append(f"    {k}: {_scalar(v)}")
    return "\n".join(lines) + "\n"


def _support_label(support: str) -> str:
    if support == "verified":
        return "VERIFIED (executed end-to-end in this project — in the proven set)"
    return ("EXPECTED-SUPPORTED (admitted on a source cite, not yet run end-to-end here "
            "— outside the proven set)")


def render_report(result: InspectResult) -> str:
    """The human-readable stdout report: paste-ready block, classification line, layer map."""
    n_moe = len(result.moe_layers)
    pattern_desc = ("B (one packed 3D tensor per component, expert dim outermost)"
                    if result.pattern == "B"
                    else "A (one 2D tensor per expert)")
    parts = [
        f"# ff model inspect: {result.path}",
        "",
        "## Paste this under `model:` in your swarm.yaml",
        "#  (the nine fields below are cross-checked against this source at split time;",
        "#   activation_dtype is your operational choice — fp32 is the ff-head default.)",
        render_yaml_block(result).rstrip("\n"),
        "",
        "## Classification",
        f"  arch={result.arch}  layout={result.layout_family}  "
        f"activation={result.metadata['activation_fn']}",
        f"  support: {_support_label(result.support)}",
        "",
        "## Layer map",
        f"  n_layers={result.n_layers}",
        f"  moe_layers ({n_moe} of {result.n_layers} carry routed experts): {result.moe_layers}",
        f"  tensor pattern: {pattern_desc}",
    ]
    return "\n".join(parts) + "\n"


def to_json_obj(result: InspectResult) -> dict:
    """The --json schema: a stable, scripting-friendly object."""
    return {
        "path": result.path,
        "arch": result.arch,
        "pattern": result.pattern,
        "layout_family": result.layout_family,
        "support": result.support,
        "n_layers": result.n_layers,
        "moe_layers": result.moe_layers,
        "metadata": result.metadata,
    }


def run_inspect(path, *, as_json: bool = False, out=None) -> int:
    """CLI body: inspect ``path`` and print. Returns the process exit code (0 on a
    readable MoE source; the FFSplitError exit code otherwise). Diagnostics go to stderr
    (or a ``{"error": ...}`` JSON object on stdout under --json, for scripting)."""
    out = out if out is not None else sys.stdout
    try:
        result = inspect_source(path)
    except FFSplitError as exc:
        if as_json:
            _json.dump({"error": exc.message, "branch": exc.branch}, out)
            out.write("\n")
        else:
            print(f"ff model inspect: {exc.message}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001 — review-1 F2 backstop: an operator NEVER
        # sees a traceback. Anything inspect_source failed to translate itself becomes
        # one honest line + exit 3 (the source branch); the class name is kept so a bug
        # report still identifies the failure.
        msg = f"internal error inspecting {path}: {type(exc).__name__}: {exc}"
        if as_json:
            _json.dump({"error": msg, "branch": "internal"}, out)
            out.write("\n")
        else:
            print(f"ff model inspect: {msg}", file=sys.stderr)
        return EXIT_SOURCE
    if as_json:
        _json.dump(to_json_obj(result), out, indent=2)
        out.write("\n")
    else:
        out.write(render_report(result))
    return 0
