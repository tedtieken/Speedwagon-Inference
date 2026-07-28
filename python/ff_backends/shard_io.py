"""Read ff-split expert shards (ff_split_v0_v8 §3.2 / §3.2.2), consumed here.

Built on the fork-tree gguf-py (``GGUFReader`` + ``gguf.quants.dequantize``) so
byte interpretation matches b9867 exactly — D-022 (read_shard shard_io). Never imports todo-5 code:
the only shared truth is the ff_split §-spec'd format (hld §7).

Round-trip fact (verified against the fork-tree gguf-py at implementation time,
lesson-10): ``ReaderTensor.data`` is the array in the ORIGINAL numpy shape the
writer passed (``ReaderTensor.shape`` is the reversed ne-order). ``dequantize``
returns float32 in that same numpy shape. So orientation (D6) is decided on the
numpy shape, and ``read_shard`` returns float32 tensors ready for the backend to
cast to activation dtype (dequantize-at-load, reo-p §4).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import gguf
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize

from .base import BackendLoadError

# Metadata namespace — dual-read window (SI-056). WRITERS emit only the new
# namespace; this READER accepts both, preferring speedwagon.* and falling back to
# legacy frankenfence.*. A shard mixing the two is fatal (one-namespace-per-artifact).
# The K_* constants below are the canonical (new-namespace) key spellings; a shard's
# actual keys are looked up through _nk() with the file's detected prefix.
# The worker never imports ff.split (worker->head coupling ban, D-022 (read_shard shard_io)), so this small
# detector is duplicated here rather than shared.
# TODO(v0.2): retire the legacy (frankenfence.*) namespace reader once every in-use
# artifact set has been re-cut on speedwagon.* keys (SI-056; D-337 (metadata namespace dual-read window)).
NS_NEW = "speedwagon."
NS_OLD = "frankenfence."

# speedwagon.* KV key list — VERBATIM ff_split §3.2.2 (hld §7). 14 keys.
K_SCHEMA = "speedwagon.shard_schema_version"     # u32, v0 == 1
K_FILE_KIND = "speedwagon.file_kind"             # string, "expert_shard"
K_ARTIFACT_CONTRACT = "speedwagon.artifact_contract"
K_DENSE_HEAD_ID = "speedwagon.dense_head_id"
K_EXPERT_BANK_ID = "speedwagon.expert_bank_id"
K_FF_SPLIT_VERSION = "speedwagon.ff_split_version"
K_SPLIT_ID = "speedwagon.split_id"
K_GGUF_PY_VERSION = "speedwagon.gguf_py_version"
K_SOURCE_IDENTITY = "speedwagon.source_model_identity"    # HARD
K_SOURCE_SHA256 = "speedwagon.source_sha256"             # HARD
K_SWARM_SHA256 = "speedwagon.swarm_yaml_sha256"
K_LAYER_IDX = "speedwagon.layer_idx"             # u32
K_EXPERT_ID = "speedwagon.expert_id"             # u32
K_WEIGHT_QUANT = "speedwagon.weight_dtype_or_quant"      # HARD
K_HIDDEN = "speedwagon.hidden_size"              # u32, HARD
K_FFN_INTER = "speedwagon.ffn_intermediate_size"        # u32, HARD
K_ACTIVATION_FN = "speedwagon.activation_fn"     # string
K_FFN_LAYOUT = "speedwagon.ffn_layout"           # string, v2 REQUIRED (absent in v1)
# Reserved clamp axis (ff-split v0v9 §3.2.2, SI-028): compute-affecting keys whose
# execution is NOT wired in 2-20-core. A shard carrying either is rejected LOUDLY
# rather than loaded with the key silently ignored (F2(d)).
K_SWIGLU_CLAMP = "speedwagon.swiglu_clamp"            # f32
K_SWIGLU_CLAMP_MODE = "speedwagon.swiglu_clamp_mode"  # string


def _detect_namespace(reader, path) -> str:
    """Return the shard's single metadata namespace (SI-056 dual-read). Prefers
    speedwagon.*, falls back to legacy frankenfence.*; a shard carrying BOTH is
    fatal (one-namespace-per-artifact)."""
    has_new = any(k.startswith(NS_NEW) for k in reader.fields)
    has_old = any(k.startswith(NS_OLD) for k in reader.fields)
    if has_new and has_old:
        raise BackendLoadError(
            f"shard {path}: carries BOTH {NS_NEW!r} and {NS_OLD!r} metadata namespaces; "
            f"a shard must use exactly one (one-namespace-per-artifact, SI-056)")
    return NS_OLD if has_old else NS_NEW


def _nk(canonical_key: str, prefix: str) -> str:
    """Translate a canonical (speedwagon.) key to the file's detected namespace."""
    if prefix != NS_NEW and canonical_key.startswith(NS_NEW):
        return prefix + canonical_key[len(NS_NEW):]
    return canonical_key

SHARD_SCHEMA_VERSION = 2                            # ff-split v0v9: v2 (was 1)
ACCEPTED_SHARD_SCHEMA_VERSIONS = (1, 2)            # readers accept EXACTLY {1, 2}
FILE_KIND_EXPERT_SHARD = "expert_shard"
TENSOR_NAMES = ("ffn_gate", "ffn_up", "ffn_down")
# The only FFN layout this reference (torch) backend computes today. Fused (2-20c)
# and ungated (2-20b) shards are representable on disk but their compute is not wired,
# so they fail-fast at validation (never silently read as a 3-plane gated set).
COMPUTED_FFN_LAYOUT = "gated_separate"

# HARD keys (§3.2.2): must agree across shards in one Lane AND (identity/hidden/
# intermediate/quant) match swarm.yaml. source_sha256 is cross-shard-only.
HARD_KEYS = (K_SOURCE_IDENTITY, K_SOURCE_SHA256, K_WEIGHT_QUANT, K_HIDDEN, K_FFN_INTER)

_FILENAME_RE = re.compile(r"^model-layer-(\d+)-expert-(\d+)\.(.+)\.gguf_ff$")
_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class ShardMeta:
    """The artifact-namespace header facts + the filename-parsed (layer, expert)."""
    path: str
    # SI-056 dual-read: the shard's ONE detected metadata namespace ("speedwagon." or
    # legacy "frankenfence."). Retained so validate_cross_shard can enforce that a Lane
    # Runner's shard bank is single-namespace (one-namespace-per-artifact-SET, D-337 (metadata namespace dual-read window)).
    namespace: str
    filename_layer_idx: int
    filename_expert_id: int
    filename_quant: str
    shard_schema_version: int
    file_kind: str
    artifact_contract: str | None
    dense_head_id: str | None
    expert_bank_id: str | None
    ff_split_version: str | None
    split_id: str | None
    gguf_py_version: str | None
    source_model_identity: str | None
    source_sha256: str
    swarm_yaml_sha256: str | None
    layer_idx: int
    expert_id: int
    weight_dtype_or_quant: str
    hidden_size: int
    ffn_intermediate_size: int
    activation_fn: str
    # v2 (ff-split v0v9): the routed-expert FFN layout; None for legacy v1 shards
    # (which are implicitly gated_separate).
    ffn_layout: str | None = None
    # Reserved clamp axis (SI-028): a v2 shard MAY carry these compute-affecting keys,
    # but their execution is unwired in 2-20-core, so a shard bearing either is fatal
    # (F2(d)). Recorded here so validate_shard_against_model can reject loudly.
    swiglu_clamp_present: bool = False
    swiglu_clamp_mode: str | None = None

    def hard_key_items(self):
        return (
            (K_SOURCE_IDENTITY, self.source_model_identity),
            (K_SOURCE_SHA256, self.source_sha256),
            (K_WEIGHT_QUANT, self.weight_dtype_or_quant),
            (K_HIDDEN, self.hidden_size),
            (K_FFN_INTER, self.ffn_intermediate_size),
        )


def parse_shard_filename(path) -> tuple[int, int, str]:
    """Return (layer_idx, expert_id, quant) from the ff_split §3.2 filename."""
    name = Path(path).name
    m = _FILENAME_RE.match(name)
    if not m:
        raise BackendLoadError(
            f"shard filename {name!r} does not match "
            f"model-layer-N-expert-M.<quant>.gguf_ff (ff_split §3.2)")
    return int(m.group(1)), int(m.group(2)), m.group(3)


def _field(reader, key, path, prefix=NS_NEW):
    key = _nk(key, prefix)
    f = reader.get_field(key)
    if f is None:
        raise BackendLoadError(f"shard {path}: missing required key {key!r} (ff_split §3.2.2)")
    return f.contents()


def _req_u32(reader, key, path, prefix=NS_NEW) -> int:
    """Read a REQUIRED uint32 KV. Missing OR wrong-typed is fatal — F2(a): the schema
    key is required at the reader level and must agree in verdict with the C++ mirror
    (which rejects a missing/non-u32 schema key rather than defaulting to v1)."""
    from gguf.constants import GGUFValueType
    key = _nk(key, prefix)
    f = reader.get_field(key)
    if f is None:
        raise BackendLoadError(f"shard {path}: missing required key {key!r} (ff_split §3.2.2)")
    if not f.types or f.types[0] != GGUFValueType.UINT32:
        raise BackendLoadError(
            f"shard {path}: key {key!r} must be a u32 (ff_split §3.2.2); got type "
            f"{[t.name for t in f.types]}")
    return int(f.contents())


def read_shard_metadata(path) -> ShardMeta:
    """Read the artifact-namespace keys via gguf-py directly (primary source)."""
    path = str(path)
    if not Path(path).exists():
        raise BackendLoadError(f"shard file not found: {path}")
    layer_f, expert_f, quant_f = parse_shard_filename(path)
    # D9 (todo-7): a Speedwagon HEAD fed here as a shard is a role error. A
    # head_ghost file crashes stock GGUFReader's eager reshape with a raw numpy
    # error (its ghost tensor-info points past EOF); wrap that into a usable
    # BackendLoadError naming the path (lesson-13: fail on a nameable branch, not
    # an opaque numpy exception). We do NOT import ff.split.gguf_io — that would
    # forge the worker→head import this module's docstring forbids (never import
    # todo-5 code). See D-042 (shard head-reject).
    try:
        reader = gguf.GGUFReader(path)
    except Exception as e:  # noqa: BLE001 — GGUFReader raises bare ValueError/numpy errors
        raise BackendLoadError(
            f"shard {path}: file is not readable as an expert shard "
            f"(a Speedwagon head/ghost artifact is the likely cause): "
            f"{type(e).__name__}: {e}") from e
    # Dual-read (SI-056): detect this shard's ONE namespace once, then look up every
    # key through the detected prefix (mixing the two namespaces is fatal above).
    pfx = _detect_namespace(reader, path)
    contract = _opt_field(reader, K_ARTIFACT_CONTRACT, pfx)
    dense_id = _opt_field(reader, K_DENSE_HEAD_ID, pfx)
    bank_id = _opt_field(reader, K_EXPERT_BANK_ID, pfx)
    canonical = contract == "ff-canonical-cut-v1"
    if contract is not None and not canonical:
        raise BackendLoadError(
            f"shard {path}: unknown {K_ARTIFACT_CONTRACT}={contract!r}")
    if not canonical and (dense_id is not None or bank_id is not None):
        raise BackendLoadError(
            f"shard {path}: canonical role IDs are present without {K_ARTIFACT_CONTRACT}")
    schema = _req_u32(reader, K_SCHEMA, path, pfx)
    file_kind = _field(reader, K_FILE_KIND, path, pfx)
    if canonical:
        if schema != 2:
            raise BackendLoadError(f"shard {path}: canonical contract requires schema 2")
        if file_kind != FILE_KIND_EXPERT_SHARD:
            raise BackendLoadError(
                f"shard {path}: canonical artifact role must be {FILE_KIND_EXPERT_SHARD!r}")
        for key, value in ((K_DENSE_HEAD_ID, dense_id), (K_EXPERT_BANK_ID, bank_id)):
            if not isinstance(value, str) or not _ID_RE.fullmatch(value):
                raise BackendLoadError(f"shard {path}: missing/malformed canonical ID {key}")
    return ShardMeta(
        path=path,
        namespace=pfx,
        filename_layer_idx=layer_f, filename_expert_id=expert_f, filename_quant=quant_f,
        shard_schema_version=schema,
        file_kind=str(file_kind),
        artifact_contract=str(contract) if contract is not None else None,
        dense_head_id=dense_id if canonical else None,
        expert_bank_id=bank_id if canonical else None,
        ff_split_version=(None if canonical else str(_field(reader, K_FF_SPLIT_VERSION, path, pfx))),
        split_id=(None if canonical else str(_field(reader, K_SPLIT_ID, path, pfx))),
        gguf_py_version=(None if canonical else str(_field(reader, K_GGUF_PY_VERSION, path, pfx))),
        source_model_identity=(None if canonical else str(_field(reader, K_SOURCE_IDENTITY, path, pfx))),
        source_sha256=str(_field(reader, K_SOURCE_SHA256, path, pfx)),
        swarm_yaml_sha256=(None if canonical else str(_field(reader, K_SWARM_SHA256, path, pfx))),
        layer_idx=int(_field(reader, K_LAYER_IDX, path, pfx)),
        expert_id=int(_field(reader, K_EXPERT_ID, path, pfx)),
        weight_dtype_or_quant=str(_field(reader, K_WEIGHT_QUANT, path, pfx)),
        hidden_size=int(_field(reader, K_HIDDEN, path, pfx)),
        ffn_intermediate_size=int(_field(reader, K_FFN_INTER, path, pfx)),
        activation_fn=str(_field(reader, K_ACTIVATION_FN, path, pfx)),
        ffn_layout=(_opt_field(reader, K_FFN_LAYOUT, pfx)),   # None for legacy v1 shards
        # Reserved clamp axis (SI-028): presence-only; the compute is unwired in core.
        swiglu_clamp_present=(reader.get_field(_nk(K_SWIGLU_CLAMP, pfx)) is not None),
        swiglu_clamp_mode=(_opt_field(reader, K_SWIGLU_CLAMP_MODE, pfx)),
    )


def _opt_field(reader, key, prefix=NS_NEW):
    f = reader.get_field(_nk(key, prefix))
    return None if f is None else f.contents()


def _tensor_to_float32(t) -> np.ndarray:
    """Dequantize/upcast one ReaderTensor to a float32 numpy array in its
    original (writer) numpy shape."""
    tt = t.tensor_type
    if tt == GGMLQuantizationType.F32:
        return np.asarray(t.data, dtype=np.float32)
    if tt == GGMLQuantizationType.F16:
        return np.asarray(t.data, dtype=np.float32)
    return np.asarray(dequantize(t.data, tt), dtype=np.float32)


def validate_shard_against_model(meta: ShardMeta, *, hidden_size: int,
                                 ffn_intermediate_size: int, quant_scheme: str,
                                 expected_identity=None, expected_bank_id=None) -> None:
    """Per-shard hard-compat validation (ff_split §3.2.2, hld §7).

    Each negative raises BackendLoadError naming the offending key + shard path
    (lesson-13: distinct branch per failure). Order: schema → file_kind →
    filename/metadata → hidden → intermediate → quant → identity.
    """
    p = meta.path
    if meta.shard_schema_version not in ACCEPTED_SHARD_SCHEMA_VERSIONS:
        raise BackendLoadError(
            f"shard {p}: {K_SCHEMA}={meta.shard_schema_version} is an unknown schema "
            f"(accepted: {ACCEPTED_SHARD_SCHEMA_VERSIONS})")
    # F2(b): ffn_layout is REQUIRED at schema v2 (ff-split v0v9 §3.2.2 — "REQUIRED in
    # every v2 expert shard"). A v2 shard with NO ffn_layout is fatal here (it must not
    # be read as legacy implicit-gated_separate); the implicit-separate v1 legacy path
    # stays ONLY for schema-1 shards (ffn_layout absent => gated_separate).
    if meta.shard_schema_version == 2 and meta.ffn_layout is None:
        raise BackendLoadError(
            f"shard {p}: schema v2 shard is missing required {K_FFN_LAYOUT} "
            f"(ff-split v0v9 §3.2.2; required at v2, not defaulted to legacy)")
    # v2 ffn_layout (absent => legacy gated_separate, schema-1 only). This reference
    # backend computes only gated_separate today; fused/ungated are representable-but-
    # not-wired and must fail-fast here rather than be read as a fixed 3-plane set
    # (ff-split v0v9 / the combination matrix).
    if meta.ffn_layout is not None and meta.ffn_layout != COMPUTED_FFN_LAYOUT:
        raise BackendLoadError(
            f"shard {p}: {K_FFN_LAYOUT}={meta.ffn_layout!r} is representable but its compute "
            f"path is not wired in this backend (only {COMPUTED_FFN_LAYOUT!r}); "
            f"fused=2-20c, ungated=2-20b")
    # F2(d): reject compute-affecting KVs the reference backend cannot honor yet. The
    # reserved clamp axis (SI-028) changes the SwiGLU numerics; loading a clamp-bearing
    # shard and IGNORING the key would compute wrong. Fail loudly (clamp exec = deferred).
    if meta.swiglu_clamp_present or meta.swiglu_clamp_mode is not None:
        raise BackendLoadError(
            f"shard {p}: carries the reserved clamp axis "
            f"({K_SWIGLU_CLAMP}/{K_SWIGLU_CLAMP_MODE}) whose compute is not wired in this "
            f"backend (SI-028 deferred) — refusing rather than silently ignoring it")
    if meta.file_kind != FILE_KIND_EXPERT_SHARD:
        raise BackendLoadError(
            f"shard {p}: {K_FILE_KIND}={meta.file_kind!r}, expected "
            f"{FILE_KIND_EXPERT_SHARD!r} (loading a non-shard as a shard is rejected)")
    if meta.layer_idx != meta.filename_layer_idx:
        raise BackendLoadError(
            f"shard {p}: {K_LAYER_IDX}={meta.layer_idx} does not match filename "
            f"layer {meta.filename_layer_idx}")
    if meta.expert_id != meta.filename_expert_id:
        raise BackendLoadError(
            f"shard {p}: {K_EXPERT_ID}={meta.expert_id} does not match filename "
            f"expert {meta.filename_expert_id}")
    if meta.hidden_size != hidden_size:
        raise BackendLoadError(
            f"shard {p}: hard key {K_HIDDEN}={meta.hidden_size} disagrees with the "
            f"swarm's hidden_size={hidden_size}")
    if meta.ffn_intermediate_size != ffn_intermediate_size:
        raise BackendLoadError(
            f"shard {p}: hard key {K_FFN_INTER}={meta.ffn_intermediate_size} disagrees "
            f"with the swarm's ffn_intermediate_size={ffn_intermediate_size}")
    if meta.weight_dtype_or_quant != quant_scheme:
        raise BackendLoadError(
            f"shard {p}: hard key {K_WEIGHT_QUANT}={meta.weight_dtype_or_quant!r} disagrees "
            f"with the swarm's weight_dtype_or_quant={quant_scheme!r}")
    if meta.artifact_contract == "ff-canonical-cut-v1":
        if expected_bank_id is None:
            raise BackendLoadError(
                f"shard {p}: canonical bank cannot load without an expected expert_bank_id binding")
        if meta.expert_bank_id != expected_bank_id:
            raise BackendLoadError(
                f"shard {p}: {K_EXPERT_BANK_ID}={meta.expert_bank_id!r} disagrees "
                f"with the meta-package expert_bank_id={expected_bank_id!r}")
    elif expected_identity is not None and meta.source_model_identity != expected_identity:
        raise BackendLoadError(
            f"shard {p}: hard key {K_SOURCE_IDENTITY}={meta.source_model_identity!r} disagrees "
            f"with the swarm's model.identity={expected_identity!r}")


def validate_cross_shard(metas) -> None:
    """Cross-shard agreement across one Lane Runner (ff_split §3.2.2, hld §7).

    ``split_id`` must match; every HARD key (incl. source_sha256, which has no
    swarm field) must agree. Raises BackendLoadError naming the disagreeing key
    and the two shard paths.
    """
    if not metas:
        return
    ref = metas[0]
    for m in metas[1:]:
        # One-namespace-per-artifact-SET (SI-056 / D-337 (metadata namespace dual-read window)): each shard is already single-
        # namespace (mixing within a file is fatal in _detect_namespace), but a Lane Runner
        # must ALSO be uniform ACROSS shards — a legacy-expert-0 + new-expert-1 bank is a
        # smuggled mixed set and must fail loud rather than load silently.
        if m.namespace != ref.namespace:
            raise BackendLoadError(
                f"metadata namespace mismatch across a Lane Runner: {ref.path} uses "
                f"{ref.namespace!r} but {m.path} uses {m.namespace!r} — a shard bank must be "
                f"single-namespace (one-namespace-per-artifact-set, SI-056/D-337 (metadata namespace dual-read window))")
        if m.artifact_contract != ref.artifact_contract:
            raise BackendLoadError(
                f"{K_ARTIFACT_CONTRACT} mismatch across a Lane Runner: "
                f"{ref.path} vs {m.path} (canonical/legacy mixing is fatal)")
        if ref.artifact_contract == "ff-canonical-cut-v1":
            if m.dense_head_id != ref.dense_head_id:
                raise BackendLoadError(
                    f"{K_DENSE_HEAD_ID} mismatch across a Lane Runner: "
                    f"{ref.path} has {ref.dense_head_id!r} but {m.path} has "
                    f"{m.dense_head_id!r}")
            if m.expert_bank_id != ref.expert_bank_id:
                raise BackendLoadError(
                    f"{K_EXPERT_BANK_ID} mismatch across a Lane Runner: "
                    f"{ref.path} has {ref.expert_bank_id!r} but {m.path} has "
                    f"{m.expert_bank_id!r}")
        elif m.split_id != ref.split_id:
            raise BackendLoadError(
                f"{K_SPLIT_ID} mismatch across a Lane Runner: {ref.path} has "
                f"{ref.split_id!r} but {m.path} has {m.split_id!r} (mixed split is fatal)")
        for (key, ref_val), (_, m_val) in zip(ref.hard_key_items(), m.hard_key_items()):
            if ref_val != m_val:
                raise BackendLoadError(
                    f"hard key {key} disagrees across a Lane Runner: {ref.path} has "
                    f"{ref_val!r} but {m.path} has {m_val!r}")


def layout_by_layer_from_metas(pairs, metas) -> dict:
    """gap-fix-1 G1 (describe v0v6 §258): derive the SHARD-DERIVED ``{layer: ffn_layout}``
    inventory from the loaded shard metadata (``pairs`` and ``metas`` are parallel — one per
    loaded expert). A v1 shard omits the key (``meta.ffn_layout is None``) → the legacy
    ``gated_separate`` default (mirrors the kggml.cpp:224 / read_shard v1 rule). All experts of
    a layer must agree on the layout; a per-layer disagreement is a structural error (a layer is
    one layout). This is what describe emits as the per-lane EFFECTIVE layout — not the config."""
    out: dict[int, str] = {}
    for (layer, _e), meta in zip(pairs, metas):
        lay = meta.ffn_layout or "gated_separate"
        prev = out.get(int(layer))
        if prev is not None and prev != lay:
            raise BackendLoadError(
                f"shard-derived ffn_layout disagrees within layer {layer}: {prev!r} vs {lay!r} "
                f"({meta.path}) — a layer is a single FFN layout (ff-split v0v9 §3.2.2)")
        out[int(layer)] = lay
    return out


def read_shard(path) -> dict:
    """Return {"ffn_gate","ffn_up","ffn_down"}: float32 ``torch.Tensor``.

    Dequantized-at-load; the caller casts to activation dtype. Raises
    BackendLoadError if a required tensor is absent.
    """
    path = str(path)
    if not Path(path).exists():
        raise BackendLoadError(f"shard file not found: {path}")
    reader = gguf.GGUFReader(path)
    by_name = {t.name: t for t in reader.tensors}
    # Bias/scale sidecars are representable (ff-split v0v9) but their compute is not
    # wired in this reference backend (bias=2-20a, scale=2-20d); refuse a sidecar-
    # bearing shard loudly rather than reading only the 3 weights and computing wrong.
    sidecar = next((n for n in by_name
                    if n.endswith("_bias") or n.endswith("_scale")), None)
    if sidecar is not None:
        raise BackendLoadError(
            f"shard {path}: carries sidecar tensor {sidecar!r} whose compute is not wired "
            f"in this backend (bias=2-20a, scale=2-20d)")
    # F2(c): exact-inventory at the reader level (ff-split v0v9 — the ffn_layout key MUST
    # match the shard's exact routed-weight inventory). The only layout this backend
    # computes is gated_separate, whose WEIGHT set is exactly TENSOR_NAMES. A shard that
    # ALSO carries an unexpected weight tensor (e.g. a fused ffn_gate_up smuggled beside
    # the 3 planes) is fatal — reading only the 3 and dropping the extra would compute a
    # different model than the artifact describes.
    weights = {n for n in by_name if not (n.endswith("_bias") or n.endswith("_scale"))}
    unexpected = sorted(weights - set(TENSOR_NAMES))
    if unexpected:
        raise BackendLoadError(
            f"shard {path}: unexpected weight tensor(s) {unexpected} for a gated_separate "
            f"shard (exact inventory is {list(TENSOR_NAMES)}); the ffn_layout key must match "
            f"the exact routed-weight set (ff-split v0v9)")
    out = {}
    for name in TENSOR_NAMES:
        if name not in by_name:
            raise BackendLoadError(
                f"shard {path}: missing tensor {name!r} (expected {list(TENSOR_NAMES)})")
        arr = _tensor_to_float32(by_name[name])
        out[name] = torch.from_numpy(np.ascontiguousarray(arr))
    return out
