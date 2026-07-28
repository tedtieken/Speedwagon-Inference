"""Builder validation matrix + placement-plan construction (todo-11 / T9 half).

Implements the describe_v0_v5 §9 Builder validation summary (steps 3-11) over parsed
describe bodies, WIRES todo-2's runtime predicates (4.6.6 file_kind, 4.6.x batch coherence)
and the 4.6.y describe-sourced-mtp re-validation (never re-deriving the schema logic —
BINDING 4.6 boundary), and builds the ``BuiltPlan`` that is plan_push's payload (1:1 with
``ff.seam_wire.PlanWire``).

SI-003 binding (Ruling 2): the Builder consumes NO ``content_id`` semantics. Its only
inputs are swarm.yaml (via ff_swarm), describe responses, and the head file's
``speedwagon.*`` (or legacy ``frankenfence.*``) KVs; ``manifest.content_id`` is never read. The only wire hash is
``swarm_yaml_sha256``, recomputed over the exact bytes of the given swarm.yaml file.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import ff_swarm
from ff_swarm import SwarmValidationError, checks
from ff_swarm.ffn_layout import FFN_LAYOUTS

from ff.seam_wire import (
    DTYPE_BF16, DTYPE_FP16, DTYPE_FP32, MODE_DECLINE, MODE_DENSE, MODE_INTERCEPT,
)

_DTYPE_INT = {"bf16": DTYPE_BF16, "fp16": DTYPE_FP16, "fp32": DTYPE_FP32}
_MODE_INT = {"dense": MODE_DENSE, "decline": MODE_DECLINE, "intercept": MODE_INTERCEPT}
_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF   # memory_footprint_bytes ceiling (u64, matches wire numeric width)

# Required metadata fields that MUST match swarm.yaml (describe §3).
_META_MATCH = ("hidden_size", "ffn_intermediate_size", "activation_fn", "activation_dtype",
               "n_routed_experts_per_layer", "router_top_k", "n_layers")
# Fields that must agree ACROSS all Receivers (describe §3 cross-Receiver consistency).
_META_CROSS = _META_MATCH + ("moe_layers",)


class BuilderValidationError(Exception):
    """A fatal Builder-side validation failure. ``check_id`` names the describe §9 step (or
    4.6.x row); ``receiver`` names the offending Receiver; the message carries both values."""

    def __init__(self, check_id: str, receiver: str, message: str):
        self.check_id = check_id
        self.receiver = receiver
        super().__init__(f"[{check_id}] {receiver}: {message}")


@dataclass(frozen=True)
class HeadMeta:
    """The head file's ff-split-normalized metadata the Builder cross-checks against (read
    via ff.split.gguf_io.read_kvs — NEVER manifest.content_id; Ruling 2)."""

    file_kind: str
    artifact_contract: Optional[str] = None
    dense_head_id: Optional[str] = None
    expert_bank_id: Optional[str] = None
    swarm_yaml_sha256_hex: Optional[str] = None
    n_layers: Optional[int] = None
    mtp_layers: tuple = ()


@dataclass(frozen=True)
class ReceiverEntry:
    receiver_id: int
    node_name: str
    box_name: str
    management: str   # connect form
    reop: str
    preload: str


@dataclass
class BuiltPlan:
    receivers: list          # list[ReceiverEntry], declaration order == recombine order
    modes: list              # list[(block_idx, mode_int)]
    assignments: list        # list[(layer, expert, receiver_id)], sorted (layer, expert)
    n_layers: int
    n_routed_experts: int
    router_top_k: int
    hidden_size: int
    activation_dtype: int
    mtp_block_idx: tuple
    swarm_yaml_sha256: bytes
    warnings: list = field(default_factory=list)
    footprint_summary: list = field(default_factory=list)   # list[BoxFootprint] (describe §200-209)


@dataclass(frozen=True)
class BoxFootprint:
    """Per-Box roll-up of the describe-reported ``memory_footprint_bytes`` (describe v0v5
    §200-209 sanctions this in-spec summary — no schema change).

    ``total_footprint_bytes`` sums the resident bytes of every lane runner on the Box across
    ALL its Receivers (distinct processes -> distinct resident memory -> they genuinely add).
    ``host_memory_total_bytes`` / ``host_memory_available_bytes`` are the SI-030 slot: a host
    figure is a property of the BOX, taken ONCE (never summed across co-resident Receivers,
    which would double-count the same RAM). Absent today (SI-030 AWAITING DOC-OWNER) -> None
    -> the RAM-fit warning simply does not fire."""

    box_name: str
    total_footprint_bytes: int
    lane_count: int
    receiver_count: int
    host_memory_total_bytes: Optional[int] = None
    host_memory_available_bytes: Optional[int] = None
    # gap-fix-1 C-F4: the total split by memory DOMAIN. ``host_footprint_bytes`` is the only figure
    # compared against host RAM (a device lane's VRAM must not count against it); ``device_footprint_bytes``
    # stays in the display total, labeled. Default 0 keeps positional construction back-compatible.
    host_footprint_bytes: int = 0
    device_footprint_bytes: int = 0

    def summary_line(self) -> str:
        line = (f"box {self.box_name!r}: Σ memory_footprint_bytes = {self.total_footprint_bytes} "
                f"across {self.lane_count} lane(s) on {self.receiver_count} Receiver(s)")
        if self.device_footprint_bytes:
            line += (f" (host-domain {self.host_footprint_bytes} + device-domain "
                     f"{self.device_footprint_bytes})")
        if self.host_memory_total_bytes is not None:
            line += f"; host RAM total = {self.host_memory_total_bytes} bytes"
        return line


# --- small typed getters (missing/wrong-type required field is fatal, §unknown-field) ---


def _req(body, key, typ, rid, check="9.7"):
    if key not in body:
        raise BuilderValidationError(check, rid, f"required field {key!r} missing")
    v = body[key]
    if typ is int and isinstance(v, bool):
        raise BuilderValidationError(check, rid, f"field {key!r} must be {typ.__name__}, got bool")
    if not isinstance(v, typ):
        raise BuilderValidationError(check, rid, f"field {key!r} must be {typ.__name__}, got {type(v).__name__}")
    return v


def compute_swarm_sha256(swarm_path) -> bytes:
    """sha256 over the EXACT bytes of the swarm.yaml file (matches ff-split's basis —
    run.py:132 hexdigest; a post-split edit therefore rejects the plan via C8)."""
    with open(swarm_path, "rb") as f:
        return hashlib.sha256(f.read()).digest()


# --- per-response metadata validation (§9 steps 3-8) ------------------------


def _validate_response_meta(body, rid, expected_box, swarm_meta, head_meta):
    """Steps 3-7 for one response. Returns the response's model_metadata mapping."""
    # step 3 schema_version (describe v0v6: accept {1, 2}; v1 legacy accepted indefinitely).
    sv = _req(body, "schema_version", int, rid, "9.3")
    if sv not in (1, 2):
        raise BuilderValidationError("9.3", rid, f"schema_version {sv} unsupported (Builder supports {{1, 2}})")
    # step 4 reop_version overlap (pick highest common; must resolve to 1 in v0)
    rv = _req(body, "reop_version", int, rid, "9.4")
    srv = _req(body, "supported_reop_versions", list, rid, "9.4")
    overlap = {1} & set(srv)
    if not overlap:
        raise BuilderValidationError("9.4", rid,
                                     f"no overlapping reop_version (Receiver {srv}, Builder [1])")
    if max(overlap) != 1 or rv != 1:
        raise BuilderValidationError("9.4", rid, f"v0 reop_version must resolve to 1 (got body {rv}, supported {srv})")
    # step 5 box endpoint identity
    wbn = _req(body, "worker_box_name", str, rid, "9.5")
    if wbn != expected_box:
        raise BuilderValidationError("9.5", rid,
                                     f"worker_box_name {wbn!r} != contacted box {expected_box!r} "
                                     f"(stale worker / swapped port / copied config)")
    # step 6 swarm identity
    mid = _req(body, "model_identity", str, rid, "9.6")
    if mid != swarm_meta["identity"]:
        raise BuilderValidationError("9.6", rid, f"model_identity {mid!r} != swarm {swarm_meta['identity']!r}")
    # step 7 model_metadata: required fields present + must-match swarm.yaml
    mm = _req(body, "model_metadata", Mapping, rid, "9.7")
    for f_ in _META_MATCH:
        if f_ not in mm:
            raise BuilderValidationError("9.7", rid, f"model_metadata.{f_} missing")
        want = getattr(swarm_meta["meta"], f_)
        got = mm[f_]
        if got != want:
            raise BuilderValidationError("9.7", rid,
                                         f"model_metadata.{f_}={got!r} != swarm.yaml {want!r}")
    if "moe_layers" not in mm:
        raise BuilderValidationError("9.7", rid, "model_metadata.moe_layers missing")
    if list(mm["moe_layers"]) != list(swarm_meta["meta"].moe_layers):
        raise BuilderValidationError("9.7", rid,
                                     f"model_metadata.moe_layers {mm['moe_layers']} != swarm {list(swarm_meta['meta'].moe_layers)}")
    # cross-field: router_top_k <= n_routed_experts_per_layer
    if mm["router_top_k"] > mm["n_routed_experts_per_layer"]:
        raise BuilderValidationError("9.7", rid, "router_top_k > n_routed_experts_per_layer")
    # mtp_layers cross-field (present -> sorted asc, no dup, disjoint from [0, n_layers))
    mtp = mm.get("mtp_layers")
    if mtp is not None:
        mtp = list(mtp)
        if mtp != sorted(mtp) or len(set(mtp)) != len(mtp):
            raise BuilderValidationError("9.7", rid, f"mtp_layers {mtp} not sorted/unique")
        nlay = mm["n_layers"]
        if any(0 <= x < nlay for x in mtp):
            raise BuilderValidationError("9.7", rid, f"mtp_layers {mtp} overlaps [0, {nlay})")
        # moe_layers may reference an mtp index; an out-of-range moe index NOT in mtp is fatal
    for x in mm["moe_layers"]:
        if not (0 <= x < mm["n_layers"] or (mtp and x in mtp)):
            raise BuilderValidationError("9.7", rid,
                                         f"moe_layers contains index {x} but n_layers is {mm['n_layers']} "
                                         f"and {x} is not in mtp_layers")
    # describe v0v6 (SI-029): ffn_layout_by_layer — REQUIRED at schema_version >= 2, one entry
    # for EVERY moe_layers index (exactly; missing/extra fatal), values a legal ff-split v0v9
    # layout token, and (triple-validation leg 1) MATCHES swarm.yaml's model.metadata map when
    # the swarm declares one. Absent legally at schema 1.
    if sv >= 2:
        _validate_ffn_layout_map(mm, rid, swarm_meta)
    return mm


def _validate_ffn_layout_map(mm, rid, swarm_meta):
    """describe v0v6 model-wide ffn_layout_by_layer validation (schema 2)."""
    lay = mm.get("ffn_layout_by_layer")
    if not isinstance(lay, Mapping):
        raise BuilderValidationError("9.7", rid,
                                     "model_metadata.ffn_layout_by_layer missing/not-a-map "
                                     "(required at schema_version >= 2)")
    lay = {int(k): v for k, v in lay.items()}
    moe = set(int(x) for x in mm["moe_layers"])
    if set(lay) != moe:
        raise BuilderValidationError("9.7", rid,
                                     f"ffn_layout_by_layer keys {sorted(lay)} != moe_layers "
                                     f"{sorted(moe)} (one entry per moe layer, exactly)")
    for L, v in lay.items():
        if v not in FFN_LAYOUTS:
            raise BuilderValidationError("9.7", rid,
                                         f"ffn_layout_by_layer[{L}]={v!r} is not a legal layout "
                                         f"{FFN_LAYOUTS}")
    # triple-validation leg 1: describe model map == swarm.yaml map (when swarm declares one).
    swarm_lay = getattr(swarm_meta["meta"], "ffn_layout_by_layer", None)
    if swarm_lay:
        swarm_lay = {int(k): v for k, v in swarm_lay.items()}
        for L in sorted(moe):
            if L in swarm_lay and lay[L] != swarm_lay[L]:
                raise BuilderValidationError("9.7", rid,
                                             f"ffn_layout_by_layer[{L}]={lay[L]!r} != swarm.yaml "
                                             f"{swarm_lay[L]!r} (artifacts are not the model the "
                                             f"session claims)")


def _validate_lane_runners(body, rid, box_lanes, n_experts, moe_layers, mm, lane_backends,
                           box_claimed_lanes):
    """Step 8 (lane runners structural) + gather (layer,expert)->(box,lane) observations.

    ``box_claimed_lanes`` (box_name -> {lane_name: owning_rid}) is shared ACROSS Receivers and
    persists between calls: a Lane Runner is resolved by (worker_box_name, lane_name) and, in v0,
    owned by exactly ONE Receiver — a lane_name claimed by two Receivers on the same Box is fatal
    replication (describe v0v5 §252), not two lanes to sum (gap-fix-1 C-F3)."""
    lrs = _req(body, "lane_runners", list, rid, "9.8")
    if len(lrs) == 0:
        raise BuilderValidationError("9.8", rid, "lane_runners is empty (required non-empty)")
    box = body["worker_box_name"]
    seen_lane_names = set()
    observed = {}   # (layer, expert) -> (box, lane) for THIS response
    footprints = []   # list[(box, rid, lane, memory_footprint_bytes, backend_kind)] for the §200-209 roll-up
    for lr in lrs:
        if not isinstance(lr, Mapping):
            raise BuilderValidationError("9.8", rid, "lane_runner entry is not a mapping")
        lane = _req(lr, "lane_name", str, rid, "9.8")
        if lane in seen_lane_names:
            raise BuilderValidationError("9.8", rid, f"duplicate lane_name {lane!r} in one Receiver")
        seen_lane_names.add(lane)
        if lane not in box_lanes.get(box, set()):
            raise BuilderValidationError("9.8", rid,
                                         f"lane_name {lane!r} does not resolve under box {box!r} in swarm.yaml")
        # gap-fix-1 C-F3: a Lane Runner is (worker_box_name, lane_name) and owned by exactly ONE
        # Receiver in v0. A lane claimed by two Receivers on the same Box is FATAL replication
        # (describe v0v5 §252 "exact ownership; duplicate ownership ... is fatal") — it also
        # double-counts the lane's footprint. seen_lane_names catches within-Receiver dups; this
        # per-BOX set (shared across Receivers) catches the cross-Receiver case the union test missed.
        claimed = box_claimed_lanes.setdefault(box, {})
        if lane in claimed:
            raise BuilderValidationError("9.9", rid,
                                         f"lane_name {lane!r} on box {box!r} is also claimed by "
                                         f"Receiver {claimed[lane]!r} — a Lane Runner is owned by "
                                         f"exactly one Receiver (describe v0v5 §252 non-replication; "
                                         f"duplicate cross-Receiver Lane Runner ownership is fatal)")
        claimed[lane] = rid
        bk = _req(lr, "backend_kind", str, rid, "9.8")
        # OQ-2 recommended form (hld D3, D-123 (Builder backend_kind cross-check)): cross-check the described backend_kind
        # against the swarm lane's DECLARED backend — strictly stronger than a static
        # allowlist (a describe/swarm mismatch is now caught), and it is the T20 lift that
        # accepts pytorch_cuda without widening a hardcoded set. describe §205: the v0
        # "reject unsupported" was a policy, not an invariant.
        declared = lane_backends.get(lane)
        if declared is not None and bk != declared:
            raise BuilderValidationError("9.8", rid,
                                         f"backend_kind {bk!r} != swarm-declared backend {declared!r} "
                                         f"for lane {lane!r}")
        adt = _req(lr, "activation_dtype", str, rid, "9.8")
        if adt != mm["activation_dtype"]:
            raise BuilderValidationError("9.8", rid,
                                         f"lane activation_dtype {adt!r} != model_metadata.activation_dtype {mm['activation_dtype']!r}")
        sq = _req(lr, "supported_wire_quant_schemes", list, rid, "9.8")
        if "none" not in sq:
            raise BuilderValidationError("9.8", rid, f"supported_wire_quant_schemes {sq} lacks 'none'")
        # memory_footprint_bytes: fail-fast structural validation (house style — strict
        # everywhere except telemetry). _req rejects missing / wrong-type / bool-as-int; a
        # negative or u64-overflow value is fatal too. A suspicious-0 is NOT fatal here — it
        # becomes a WARNING in aggregate_footprints (a footprint summary must never block a
        # valid plan; the backend under-report fix is the parallel todo-2-3a).
        fp = _req(lr, "memory_footprint_bytes", int, rid, "9.8")
        if fp < 0:
            raise BuilderValidationError("9.8", rid, f"memory_footprint_bytes {fp} is negative")
        if fp > _U64_MAX:
            raise BuilderValidationError("9.8", rid, f"memory_footprint_bytes {fp} exceeds u64 ceiling")
        # gap-fix-1 C-F4: carry backend_kind so the RAM-fit warning can be DOMAIN-AWARE (a device
        # lane's VRAM footprint must not count against host RAM). Kept in the display total, labeled.
        footprints.append((box, rid, lane, fp, bk))
        # describe v0v6: at schema 2 each loaded_experts entry carries the EFFECTIVE (shard-
        # derived) ffn_layout; triple-validation leg 2 checks it against the model-wide map.
        sv = body.get("schema_version", 1)
        model_layout = mm.get("ffn_layout_by_layer") or {}
        model_layout = {int(k): v for k, v in model_layout.items()}
        le = _req(lr, "loaded_experts", list, rid, "9.8")
        for entry in le:
            layer = _req(entry, "layer", int, rid, "9.8")
            if layer not in moe_layers:
                raise BuilderValidationError("9.8", rid, f"loaded_experts layer {layer} not in moe_layers")
            if sv >= 2:
                eff = _req(entry, "ffn_layout", str, rid, "9.8")
                if eff not in FFN_LAYOUTS:
                    raise BuilderValidationError("9.8", rid,
                                                 f"loaded_experts[layer {layer}].ffn_layout {eff!r} "
                                                 f"is not a legal layout {FFN_LAYOUTS}")
                want = model_layout.get(layer)
                if want is not None and eff != want:
                    raise BuilderValidationError("9.8", rid,
                                                 f"lane {lane!r} layer {layer}: effective ffn_layout "
                                                 f"{eff!r} contradicts model_metadata.ffn_layout_by_layer "
                                                 f"{want!r} (the shards on disk are not the declared model)")
            eids = _req(entry, "expert_ids", list, rid, "9.8")
            if list(eids) != sorted(eids) or len(set(eids)) != len(eids):
                raise BuilderValidationError("9.8", rid, f"expert_ids {eids} not sorted/unique")
            for e in eids:
                if not (0 <= e < n_experts):
                    raise BuilderValidationError("9.8", rid, f"expert_id {e} outside [0, {n_experts})")
                key = (layer, e)
                if key in observed:
                    raise BuilderValidationError("9.9", rid,
                                                 f"(layer {layer}, expert {e}) reported twice within Receiver")
                observed[key] = (box, lane)
    return observed, footprints


# --- footprint aggregation (describe v0v5 §200-209 Builder summary) ----------


def _read_host_memory(body):
    """SI-030 slot (AWAITING DOC-OWNER): read the OPTIONAL describe diagnostic host-RAM
    figures. Returns ``(total, available)`` — both ``None`` today (the field does not exist).
    Defensive: a present-but-malformed value is ignored, not fatal (advisory diagnostic; not
    yet a spec'd required field, so no fail-fast obligation until the doc-owner merges it)."""
    diag = body.get("diagnostic")
    if not isinstance(diag, Mapping):
        return (None, None)

    def _u64_or_none(v):
        return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _U64_MAX else None

    return (_u64_or_none(diag.get("host_memory_total_bytes")),
            _u64_or_none(diag.get("host_memory_available_bytes")))


# gap-fix-1 C-F4: which backend_kinds place their footprint in HOST RAM vs on a device (VRAM).
# Only host-domain footprints count against a Box's host-RAM denominator. An UNKNOWN/None kind is
# treated as host-domain (conservative: an unclassifiable footprint counts against RAM rather than
# silently vanishing from the fit check). This is the honest v0 form of the SI-030 domain split.
_DEVICE_BACKEND_KINDS = frozenset({"ggml_cuda", "pytorch_cuda", "ggml_vulkan"})


def _is_host_domain(backend_kind) -> bool:
    return backend_kind not in _DEVICE_BACKEND_KINDS


def aggregate_footprints(footprints, box_host_memory, *, box_order):
    """Roll ``footprints`` (list[(box, rid, lane, bytes[, backend_kind])]) up per Box, in ``box_order``.

    Returns ``(summary, warnings)``:
      * ``summary`` — list[BoxFootprint], one per Box that reported lanes, in swarm
        declaration order. Per-Box footprint SUMS across every Receiver on the Box (distinct
        processes -> resident bytes genuinely add); the host figure (SI-030) is taken ONCE per
        Box (never summed across co-resident Receivers — that would double-count the host RAM).
        The total is split by memory DOMAIN (host vs device) so the RAM-fit check stays honest.
      * ``warnings`` — advisory ONLY (a footprint summary must never BLOCK a valid plan):
          - a lane reporting a suspicious ``memory_footprint_bytes == 0`` (a resident backend
            should report nonzero; the under-report fix is the parallel todo-2-3a);
          - the SI-030 RAM-fit warning: Σ per-Box HOST-DOMAIN footprint > reported host RAM
            (gap-fix-1 C-F4: device/VRAM footprints are EXCLUDED from this comparison). GATED on
            the optional ``diagnostic.host_memory_total_bytes`` (absent today -> never fires).
    """
    totals: dict = {}
    host_totals: dict = {}     # C-F4: host-domain (CPU) bytes only — the RAM-fit numerator
    device_totals: dict = {}   # C-F4: device-domain (VRAM) bytes — displayed, never vs host RAM
    lane_counts: dict = {}
    receivers: dict = {}
    warnings: list = []
    for t in footprints:
        box, rid, lane, fp = t[0], t[1], t[2], t[3]
        bk = t[4] if len(t) > 4 else None   # backend_kind optional (older 4-tuple callers -> host)
        totals[box] = totals.get(box, 0) + fp
        if _is_host_domain(bk):
            host_totals[box] = host_totals.get(box, 0) + fp
        else:
            device_totals[box] = device_totals.get(box, 0) + fp
        lane_counts[box] = lane_counts.get(box, 0) + 1
        receivers.setdefault(box, set()).add(rid)
        if fp == 0:
            warnings.append(
                f"lane {lane!r} on Receiver {rid!r} (box {box!r}) reports "
                f"memory_footprint_bytes=0 — suspicious under-report (a resident backend should "
                f"report nonzero; see todo-2-3a). Summary continues; plan not blocked.")
    summary = []
    for box in box_order:
        if box not in totals:
            continue
        host = box_host_memory.get(box)   # (total, available) or None (SI-030 slot; None today)
        ht = host[0] if host else None
        ha = host[1] if host else None
        bf = BoxFootprint(box_name=box, total_footprint_bytes=totals[box],
                          lane_count=lane_counts[box], receiver_count=len(receivers[box]),
                          host_memory_total_bytes=ht, host_memory_available_bytes=ha,
                          host_footprint_bytes=host_totals.get(box, 0),
                          device_footprint_bytes=device_totals.get(box, 0))
        summary.append(bf)
        # SI-030 RAM-fit warning — fires ONLY when the host denominator is present, and compares
        # ONLY the host-domain footprint (C-F4: a device lane's VRAM must not count against host RAM).
        if ht is not None and bf.host_footprint_bytes > ht:
            warnings.append(
                f"box {box!r}: Σ host-domain memory_footprint_bytes {bf.host_footprint_bytes} "
                f"exceeds reported host RAM {ht} bytes (RAM-fit WARNING, SI-030; advisory only).")
    return summary, warnings


# --- the full session validation --------------------------------------------


def validate_session(swarm, head_meta: HeadMeta, responses: dict, *,
                     n_ubatch: int, prefill_local: bool = False,
                     swarm_path=None, swarm_data=None) -> BuiltPlan:
    """Run the describe §9 matrix + the 4.6 runtime predicates over ``responses`` (keyed by
    worker node name), then build the BuiltPlan. Raises BuilderValidationError on any fatal.

    ``swarm`` is a ff_swarm.LoadResult (schema already valid). ``responses`` maps worker
    node name -> parsed describe body (Mapping). ``swarm_path`` (if given) is the basis for
    the recomputed swarm_yaml_sha256. ``swarm_data`` (if given) enables the 4.6.y
    describe-sourced-mtp re-validation.
    """
    L = swarm
    meta = L.swarm.model.metadata
    model = L.swarm.model
    n_layers = meta.n_layers
    n_experts = meta.n_routed_experts_per_layer
    moe_layers = set(meta.moe_layers)

    canonical = head_meta.artifact_contract == "ff-canonical-cut-v1"
    if head_meta.artifact_contract is not None and not canonical:
        raise BuilderValidationError(
            "4.6.canonical", "head",
            f"unknown artifact_contract={head_meta.artifact_contract!r}")
    if canonical:
        if not head_meta.dense_head_id or not head_meta.expert_bank_id:
            raise BuilderValidationError(
                "4.6.canonical", "head",
                "canonical head is missing dense_head_id/expert_bank_id")
        if prefill_local:
            raise BuilderValidationError(
                "4.6.canonical", "placement",
                "canonical sessions have no prefill/full-head mode")
        non_intercept = sorted(
            layer for layer in moe_layers
            if L.placement.layer_modes.get(layer) != "intercept")
        if non_intercept:
            raise BuilderValidationError(
                "4.6.canonical", "placement",
                f"canonical sessions require every main-stack MoE layer to intercept; "
                f"non-intercept={non_intercept}")
        expected_coordinates = {
            (layer, expert) for layer in moe_layers for expert in range(n_experts)
        }
        if set(L.placement.assignments) != expected_coordinates:
            missing = sorted(expected_coordinates - set(L.placement.assignments))
            extra = sorted(set(L.placement.assignments) - expected_coordinates)
            raise BuilderValidationError(
                "4.6.canonical", "placement",
                f"canonical assignment roster is incomplete or extra; "
                f"missing={missing} extra={extra}")

    swarm_meta = {"identity": model.identity, "meta": meta}

    # worker nodes in DECLARATION order (== recombine order, PINNED, D9).
    workers = []
    box_lanes: dict = {}
    lane_backends: dict = {}   # lane name -> swarm-declared backend (OQ-2 cross-check, D-123 (Builder backend_kind cross-check))
    for box in L.swarm.boxes:
        for node in box.nodes:
            if node.role == "worker":
                workers.append((node, box.name))
                box_lanes.setdefault(box.name, set()).update(lane.name for lane in node.lanes)
                for lane in node.lanes:
                    lane_backends[lane.name] = lane.backend

    # §9.11 coverage completeness: every declared worker node produced a response.
    for node, box in workers:
        if node.name not in responses:
            raise BuilderValidationError("9.11", node.name,
                                         f"declared worker node {node.name!r} produced no describe response")

    # per-response validation + observation gathering + cross-Receiver consistency.
    observed: dict = {}
    cross_ref = None
    mtp_reports = {}   # rid -> tuple(mtp) or None
    warnings: list = []
    footprints: list = []          # (box, rid, lane, bytes, backend_kind) across all Receivers (§200-209)
    box_host_memory: dict = {}     # box -> (total, available); SI-030 slot, EMPTY today
    box_order: list = []           # Box names in swarm declaration order (roll-up ordering)
    box_claimed_lanes: dict = {}   # box -> {lane_name: owning_rid}; per-Box non-replication (C-F3)
    for node, box in workers:
        rid = node.name
        body = responses[node.name]
        if box not in box_order:
            box_order.append(box)
        mm = _validate_response_meta(body, rid, box, swarm_meta, head_meta)
        # §10 cross-Receiver consistency
        cur = {k: (list(mm[k]) if k == "moe_layers" else mm[k]) for k in _META_CROSS}
        # describe v0v6 (triple-validation leg 3): ffn_layout_by_layer agrees across Receivers.
        # Absent-everywhere and present-identical are both consistent; present-on-some is fatal
        # (mirrors mtp_layers cross-consistency, describe §178). Normalize keys to int.
        _lay = mm.get("ffn_layout_by_layer")
        cur["ffn_layout_by_layer"] = ({int(k): v for k, v in _lay.items()}
                                      if isinstance(_lay, Mapping) else None)
        if cross_ref is None:
            cross_ref = (rid, cur)
        else:
            ref_rid, ref = cross_ref
            for k in _META_CROSS:
                if cur[k] != ref[k]:
                    raise BuilderValidationError("9.10", rid,
                                                 f"model_metadata.{k}={cur[k]!r} differs from {ref_rid} ({ref[k]!r})")
            if cur["ffn_layout_by_layer"] != ref["ffn_layout_by_layer"]:
                raise BuilderValidationError("9.10", rid,
                                             f"model_metadata.ffn_layout_by_layer="
                                             f"{cur['ffn_layout_by_layer']!r} differs from {ref_rid} "
                                             f"({ref['ffn_layout_by_layer']!r})")
        # weight_dtype_or_quant: cross-Receiver mismatch is a WARNING (§3 carve-out), gathered
        # from ``responses`` below (into ``wdqs``); no per-response local needed here.
        mtp_reports[rid] = tuple(mm["mtp_layers"]) if mm.get("mtp_layers") else None
        # per-response lane runners + observations + footprint roll-up input
        obs, fps = _validate_lane_runners(body, rid, box_lanes, n_experts, moe_layers, mm,
                                          lane_backends, box_claimed_lanes)
        footprints.extend(fps)
        # SI-030 slot: an OPTIONAL describe diagnostic host-RAM denominator (AWAITING
        # DOC-OWNER). Absent today -> box_host_memory stays empty -> the RAM-fit warning never
        # fires. A host figure is a property of the BOX, recorded ONCE (first Receiver that
        # reports it) — NEVER summed across co-resident Receivers (that double-counts the RAM).
        if box not in box_host_memory:
            ht, ha = _read_host_memory(body)
            if ht is not None:
                box_host_memory[box] = (ht, ha)
        for key, val in obs.items():
            if key in observed and observed[key] != val:
                raise BuilderValidationError("9.9", rid,
                                             f"(layer {key[0]}, expert {key[1]}) owned by {observed[key]} AND {val} (v0 forbids replication)")
            observed[key] = val

    # weight_dtype_or_quant cross-Receiver warning
    wdqs = {responses[n.name].get("model_metadata", {}).get("weight_dtype_or_quant") for n, _ in workers}
    if len(wdqs) > 1:
        warnings.append(f"weight_dtype_or_quant varies across Receivers {sorted(str(x) for x in wdqs)} (warning only)")

    # §10 cross-Receiver mtp: absent-everywhere OR present-identical OK; present-on-some fatal.
    reported = set(mtp_reports.values())
    present = {v for v in reported if v is not None}
    absent = None in reported
    if present and absent:
        raise BuilderValidationError("9.10", workers[0][0].name,
                                     "mtp_layers present on some Receivers but absent on others")
    if len(present) > 1:
        raise BuilderValidationError("9.10", workers[0][0].name,
                                     f"Receivers report differing mtp_layers {sorted(present)}")

    # §9.9 exact coverage: observed == expected (from swarm placement.assignments).
    expected = {}
    for (l, e), lane in L.placement.assignments.items():
        node = L.placement.lane_to_node[lane]
        bx = L.placement.node_to_box[node]
        expected[(l, e)] = (bx, lane)
    for key, val in expected.items():
        if key not in observed:
            raise BuilderValidationError("9.9", "coverage",
                                         f"expected (layer {key[0]}, expert {key[1]}) -> {val} missing from all Receivers")
        if observed[key] != val:
            raise BuilderValidationError("9.9", "coverage",
                                         f"(layer {key[0]}, expert {key[1]}) reported by {observed[key]} but assigned to {val}")
    for key, val in observed.items():
        if key not in expected:
            raise BuilderValidationError("9.9", "coverage",
                                         f"(layer {key[0]}, expert {key[1]}) reported by {val} but assigned to nobody in swarm.yaml")

    # --- 4.6 runtime predicates (WIRED from todo-2 checks; never re-derived) ---
    # 4.6.6 prefill_local vs head file kind
    checks.check_prefill_local_file_kind(prefill_local, head_meta.file_kind)
    # 4.6.x batch-size coherence (u32 ceiling on the engine input, rider E-u32)
    if not (0 <= n_ubatch <= _U32_MAX):
        raise BuilderValidationError("4.6.x", "engine", f"n_ubatch {n_ubatch} exceeds u32")
    checks.check_batch_size_coherence(
        n_ubatch, L.swarm.operational.max_tokens_per_request,
        n_ubatch_source="engine n_ubatch", max_tokens_source="swarm.operational.max_tokens_per_request")

    # 4.6.y describe-sourced mtp re-validation (H6 hook). Only when describe reports mtp AND
    # we have the raw swarm data (the CLI passes it). Maps SwarmValidationError -> Builder.
    describe_mtp = next(iter(present)) if present else ()
    if describe_mtp and swarm_data is not None:
        try:
            ff_swarm.validate(swarm_data, mtp_layers=list(describe_mtp))
        except SwarmValidationError as e:
            raise BuilderValidationError("4.6.y", "placement", str(e)) from e

    # --- MTP head cross-check + plan construction ---
    plan_mtp = tuple(head_meta.mtp_layers or ())
    if describe_mtp and tuple(describe_mtp) != plan_mtp:
        raise BuilderValidationError("9.7", "coverage",
                                     f"describe mtp_layers {describe_mtp} != head file mtp_layers {plan_mtp}")

    # receivers table (declaration order); endpoints are the CONNECT forms (Dispatcher dials).
    receivers = []
    node_to_rid = {}
    for i, (node, box) in enumerate(workers):
        t = node.transport
        receivers.append(ReceiverEntry(
            receiver_id=i, node_name=node.name, box_name=box,
            management=t.management.connect, reop=t.reop.connect, preload=t.preload.connect))
        node_to_rid[node.name] = i

    # modes table over the block namespace [0, n_layers) U mtp.
    modes = []
    for L_idx in range(n_layers):
        mode_name = L.placement.layer_modes.get(L_idx, "decline")
        modes.append((L_idx, _MODE_INT[mode_name]))
    for m in plan_mtp:
        modes.append((int(m), MODE_DECLINE))   # v0 MTP blocks are declined (no execution)

    # assignment table: (layer, expert, receiver_id) sorted by (layer, expert).
    assignments = []
    for (l, e), lane in L.placement.assignments.items():
        node = L.placement.lane_to_node[lane]
        assignments.append((l, e, node_to_rid[node]))
    assignments.sort(key=lambda t: (t[0], t[1]))

    sha = compute_swarm_sha256(swarm_path) if swarm_path is not None else b"\x00" * 32

    # describe v0v5 §200-209 Builder footprint summary — validated per-lane bytes rolled up
    # per Box. Advisory ONLY (never blocks a valid plan): the suspicious-0 warning and the
    # SI-030-gated RAM-fit warning ride BuiltPlan.warnings, which `ff verify`/`ff run` PRINT.
    footprint_summary, fp_warnings = aggregate_footprints(
        footprints, box_host_memory, box_order=box_order)
    warnings = warnings + fp_warnings

    return BuiltPlan(
        receivers=receivers, modes=modes, assignments=assignments,
        n_layers=n_layers, n_routed_experts=n_experts, router_top_k=meta.router_top_k,
        hidden_size=meta.hidden_size, activation_dtype=_DTYPE_INT[meta.activation_dtype],
        mtp_block_idx=plan_mtp, swarm_yaml_sha256=sha, warnings=warnings + list(L.warnings),
        footprint_summary=footprint_summary)
