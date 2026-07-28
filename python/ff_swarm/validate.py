"""Phased schema-level validation for swarm.yaml (swarm_yaml_v0_v3 §10).

Three phases, collect-then-raise within each (hld H5):

  1. structure — top-level keys, versions, reserved fields, model.metadata,
     operational (§3, §10 "Schema-level", §5/§7 reserved).
  2. topology  — boxes/nodes/lanes, name uniqueness, one head, transport,
     endpoints (§5, §10 "Boxes and Nodes"/"Lanes").
  3. placement — selector expansion, layer coverage, moe cross-check, expert
     coverage, lane FKs, MTP scoping (§6, §10 "Placement").

The library does NO I/O beyond reading the YAML file itself in ``load_swarm``;
it never opens ``head_path``/``shard_root`` (that is T9's runtime cross-check).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import yaml

from .activation import ACTIVATION_REGISTRY, activation_layout_compatible, is_registry_token
from .ffn_layout import FFN_LAYOUTS, is_ffn_layout
from .errors import (
    MTP_SCOPE_PHRASE,
    E_BACKEND_UNKNOWN,
    E_CONNECT_WILDCARD,
    E_DYNAMIC_RESERVED,
    E_ENDPOINT,
    E_EXPERT_COVERAGE,
    E_EXPERTS_BLOCK,
    E_HEAD_COUNT,
    E_LANE_UNKNOWN,
    E_LAYER_COVERAGE,
    E_LAYER_UNKNOWN,
    E_METADATA,
    E_MOE_CROSSCHECK,
    E_MTP_PLACEMENT,
    E_NAME_DUP,
    E_OPERATIONAL,
    E_RESERVED,
    E_REQUIRED,
    E_SCHEMA_VERSION,
    E_SELECTOR,
    E_TYPE,
    E_WORKER_SHAPE,
    E_YAML,
    W_SCALAR_TCP,
    W_UNKNOWN_KEY,
    SwarmIssue,
    SwarmValidationError,
)
from .model import (
    Box,
    EndpointPair,
    ExpertAssignment,
    Lane,
    ModelMetadata,
    ModelSection,
    Node,
    Operational,
    PlacementRule,
    Swarm,
    Transport,
)

# ggml_cpu: the head's OWN ggml-Q4 mul_mat_id routed-expert kernel (ff::kggml). Registered
# name-level here in T23 (a D-121 (swarm registration lift) analog); PRODUCTIZED in todo-2-15 —
# ff_backends.BACKENDS now has a ggml_cpu entry (GgmlCpuBackend, the libffkggml ctypes facade),
# so the Python ff-worker HOSTS it in-process (the D-122 (startup BACKENDS-registry dispatch) point is CLOSED, no
# longer N/A). The T23 "the Python ff-worker cannot host it" declaration is retired. Builder 9.8
# D-123 (backend_kind cross-check) accepts a ggml_cpu lane whose describe echoes
# backend_kind: ggml_cpu (GgmlCpuBackend.describe emits exactly that).
_KNOWN_BACKENDS = frozenset({"pytorch_cpu", "pytorch_cuda", "ggml_cpu", "ggml_cuda", "ggml_vulkan"})
# GPU-kind backends: the ONLY lanes on which the (otherwise reserved) device_id
# field is accepted — swarm_yaml_v0_v3 §"Reserved fields" (the T20 lift, D-121 (device_id un-reserved lift)).
_GPU_BACKENDS = frozenset({"pytorch_cuda", "ggml_cuda", "ggml_vulkan"})   # todo-2-6: device kinds take device_id (D-121 (device_id un-reserved lift))
# device_id LEFT the reserved set (lifted, GPU-kind lanes only — handled explicitly
# in _check_lane). tier/vram_budget_mb/priority stay reserved for a future schema.
_RESERVED_LANE_FIELDS = ("tier", "vram_budget_mb", "priority")
_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0"})
_U32_MAX = 0xFFFFFFFF
_TOP_REQUIRED = ("swarm_version", "schema_version", "model", "boxes", "placement")
_TOP_KNOWN = frozenset(_TOP_REQUIRED) | {"operational"}
_META_FIELDS = (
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
# All-numeric metadata that must be strictly positive. n_shared_experts_per_layer
# is deliberately excluded — §4 and every §8 example set it to 0 (non-negative),
# which the §10 "all numeric are positive" wording does not intend to forbid.
_META_POSITIVE = (
    "hidden_size",
    "ffn_intermediate_size",
    "n_layers",
    "n_routed_experts_per_layer",
    "router_top_k",
)
_OP_INT_FIELDS = (
    "reop_timeout_ms",
    "max_tokens_per_request",
    "max_assignments_per_request",
    "max_preload_experts",
)


# --- public result types -----------------------------------------------------


@dataclass(frozen=True)
class PlacementView:
    layer_modes: dict  # int -> str, every layer in [0, n_layers)
    assignments: dict  # (layer, expert_id) -> lane name
    lane_to_node: dict  # lane name -> node name
    node_to_box: dict  # node name -> box name


@dataclass(frozen=True)
class LoadResult:
    swarm: Swarm
    placement: PlacementView
    warnings: list = field(default_factory=list)


# --- small helpers -----------------------------------------------------------


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _issue(code, path, message):
    return SwarmIssue(code, path, message)


def _parse_uri(uri, path):
    """Return (scheme, host, port, issue_or_None). host/port are None for ipc."""
    if not isinstance(uri, str) or "://" not in uri:
        return None, None, None, _issue(
            E_ENDPOINT, path, f"endpoint is not a valid ipc:// or tcp:// URI: {uri!r}"
        )
    scheme, rest = uri.split("://", 1)
    if scheme not in ("ipc", "tcp"):
        return None, None, None, _issue(
            E_ENDPOINT, path, f"unknown endpoint scheme {scheme!r} (only ipc:// and tcp://)"
        )
    if scheme == "ipc":
        if not rest:
            return None, None, None, _issue(E_ENDPOINT, path, f"empty ipc:// path: {uri!r}")
        return "ipc", rest, None, None
    # tcp
    if ":" not in rest:
        return None, None, None, _issue(
            E_ENDPOINT, path, f"tcp:// endpoint needs host:port: {uri!r}"
        )
    host, port_s = rest.rsplit(":", 1)
    if not host:
        return None, None, None, _issue(E_ENDPOINT, path, f"tcp:// endpoint missing host: {uri!r}")
    if not port_s.isdigit():
        return None, None, None, _issue(
            E_ENDPOINT, path, f"tcp:// port is not numeric: {uri!r}"
        )
    port = int(port_s)
    if not (1 <= port <= 65535):
        return None, None, None, _issue(
            E_ENDPOINT, path, f"tcp:// port out of range 1..65535: {uri!r}"
        )
    return "tcp", host, port, None


class _Validator:
    def __init__(self, mtp_layers: Optional[Sequence[int]]):
        self.mtp = set(int(x) for x in (mtp_layers or []))
        self.warnings: list[SwarmIssue] = []
        # topology registries (built in phase 2, consumed in phase 3 + build)
        self.node_to_box: dict[str, str] = {}
        self.lane_to_node: dict[str, str] = {}
        self.worker_lanes: set[str] = set()

    # ---- phase 1: structure -------------------------------------------------

    def phase_structure(self, data) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        for k in data:
            if k not in _TOP_KNOWN:
                self.warnings.append(
                    _issue(W_UNKNOWN_KEY, str(k), f"unknown top-level key {k!r} (ignored)")
                )
        for k in _TOP_REQUIRED:
            if k not in data:
                issues.append(_issue(E_REQUIRED, k, f"required top-level key {k!r} is missing"))

        if "swarm_version" in data:
            sv = data["swarm_version"]
            if not _is_int(sv) or sv <= 0:
                issues.append(
                    _issue(E_TYPE, "swarm_version", f"swarm_version must be a positive integer, got {sv!r}")
                )
        if "schema_version" in data and data["schema_version"] != 0:
            issues.append(
                _issue(E_SCHEMA_VERSION, "schema_version",
                       f"schema_version must be 0, got {data['schema_version']!r}")
            )
        if "model" in data:
            issues.extend(self._check_model(data["model"]))
        if "operational" in data:
            issues.extend(self._check_operational(data["operational"]))
        return issues

    def _check_model(self, model) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        if not isinstance(model, Mapping):
            return [_issue(E_TYPE, "model", "model must be a mapping")]
        # todo-2-5 (SI-018): explicit load_mode, default "split" (never suffix-inferred —
        # a typo must not silently select weaker validation).
        # split (prior behavior, byte-preserving): head_path + shard_root required.
        # live: full_model_path required (the stock source the head live-loads);
        #       head_path / shard_root not required (no offline artifacts head-side).
        load_mode = model.get("load_mode", "split")
        if load_mode not in ("split", "live"):
            issues.append(_issue(E_TYPE, "model.load_mode",
                                 f"model.load_mode must be 'split' or 'live', got {load_mode!r}"))
            load_mode = "split"   # fail-closed: report the rest under the stricter mode
        required = ["identity", "metadata"]
        required += ["head_path", "shard_root"] if load_mode == "split" else ["full_model_path"]
        for k in required:
            if k not in model:
                issues.append(_issue(E_REQUIRED, f"model.{k}", f"model.{k} is required"))
        for k in ("identity", "head_path", "shard_root"):
            if k in model and not isinstance(model[k], str):
                issues.append(_issue(E_TYPE, f"model.{k}", f"model.{k} must be a string"))
        if "full_model_path" in model and not isinstance(model["full_model_path"], str):
            issues.append(_issue(E_TYPE, "model.full_model_path", "must be a string"))
        if "metadata" in model:
            issues.extend(self._check_metadata(model["metadata"]))
        return issues

    def _check_metadata(self, meta) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        if not isinstance(meta, Mapping):
            return [_issue(E_TYPE, "model.metadata", "metadata must be a mapping")]
        for f in _META_FIELDS:
            if f not in meta:
                issues.append(_issue(E_REQUIRED, f"model.metadata.{f}", f"metadata.{f} is required"))
        # activation_fn: closed enum CITING the expert_backend v0v5 activation registry
        # (SI-024, single-authority vocabulary) — never an independent list here.
        if meta.get("activation_fn") is not None and not is_registry_token(meta.get("activation_fn")):
            issues.append(_issue(E_METADATA, "model.metadata.activation_fn",
                                 f"activation_fn must be a token of the expert_backend v0v5 registry "
                                 f"{ACTIVATION_REGISTRY}, got {meta.get('activation_fn')!r}"))
        if meta.get("activation_dtype") is not None and meta.get("activation_dtype") not in ("bf16", "fp16", "fp32"):
            issues.append(_issue(E_METADATA, "model.metadata.activation_dtype",
                                 f"activation_dtype must be bf16|fp16|fp32, got {meta.get('activation_dtype')!r}"))
        for f in _META_POSITIVE:
            if f in meta and (not _is_int(meta[f]) or meta[f] <= 0):
                issues.append(_issue(E_METADATA, f"model.metadata.{f}",
                                     f"metadata.{f} must be a positive integer, got {meta[f]!r}"))
        if "n_shared_experts_per_layer" in meta:
            v = meta["n_shared_experts_per_layer"]
            if not _is_int(v) or v < 0:
                issues.append(_issue(E_METADATA, "model.metadata.n_shared_experts_per_layer",
                                     f"must be a non-negative integer, got {v!r}"))
        if "weight_dtype_or_quant" in meta and not isinstance(meta["weight_dtype_or_quant"], str):
            issues.append(_issue(E_METADATA, "model.metadata.weight_dtype_or_quant", "must be a string"))
        # moe_layers: non-empty list of ints in [0, n_layers), no dupes
        n_layers = meta.get("n_layers")
        moe = meta.get("moe_layers")
        if moe is not None:
            if not isinstance(moe, list) or len(moe) == 0 or not all(_is_int(x) for x in moe):
                issues.append(_issue(E_METADATA, "model.metadata.moe_layers",
                                     "moe_layers must be a non-empty list of integers"))
            else:
                if len(set(moe)) != len(moe):
                    issues.append(_issue(E_METADATA, "model.metadata.moe_layers",
                                         "moe_layers contains duplicate indices"))
                if _is_int(n_layers) and n_layers > 0:
                    bad = [x for x in moe if x < 0 or x >= n_layers]
                    if bad:
                        issues.append(_issue(E_METADATA, "model.metadata.moe_layers",
                                             f"moe_layers indices outside [0, {n_layers}): {bad}"))
        # ffn_layout_by_layer (swarm v0v4 / SI-029): per-layer FFN-layout map keyed by
        # exactly the moe_layers set, values from ff-split v0v9's vocabulary, each
        # compatible with activation_fn (expert_backend combination matrix). Optional in
        # this schema (schema_version 0 accepted without it; see SPEC_ISSUES SI-032 for the
        # v4 schema_version 0->1 internal conflict) — validated only when present.
        issues.extend(self._check_ffn_layout_by_layer(meta, moe))
        return issues

    def _check_ffn_layout_by_layer(self, meta, moe) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        flbl = meta.get("ffn_layout_by_layer")
        if flbl is None:
            return issues
        field = "model.metadata.ffn_layout_by_layer"
        if not isinstance(flbl, Mapping):
            return [_issue(E_METADATA, field, "ffn_layout_by_layer must be a mapping u32->string")]
        # keys must be exactly the moe_layers set (missing or extra keys fatal).
        if isinstance(moe, list) and all(_is_int(x) for x in moe):
            want = {int(x) for x in moe}
            got = {int(k) for k in flbl.keys() if _is_int(k)}
            if got != want:
                issues.append(_issue(E_METADATA, field,
                                     f"ffn_layout_by_layer keys must be exactly moe_layers "
                                     f"{sorted(want)}, got {sorted(got)}"))
        act = meta.get("activation_fn")
        for k, v in flbl.items():
            if not is_ffn_layout(v):
                issues.append(_issue(E_METADATA, field,
                                     f"layer {k}: ffn_layout {v!r} must be one of {FFN_LAYOUTS}"))
            elif is_registry_token(act) and not activation_layout_compatible(act, v):
                issues.append(_issue(E_METADATA, field,
                                     f"layer {k}: ffn_layout {v!r} is incompatible with "
                                     f"activation_fn {act!r} (expert_backend v0v5 combination matrix)"))
        return issues

    def _check_operational(self, op) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        if not isinstance(op, Mapping):
            return [_issue(E_TYPE, "operational", "operational must be a mapping")]
        if "planner_hints" in op:
            issues.append(_issue(E_RESERVED, "operational.planner_hints",
                                 "field 'planner_hints' is reserved for a future schema_version"))
        for f in _OP_INT_FIELDS:
            if f in op:
                v = op[f]
                if not _is_int(v) or v < 0 or v > _U32_MAX:
                    issues.append(_issue(E_OPERATIONAL, f"operational.{f}",
                                         f"operational.{f} must be a non-negative integer <= u32 max, got {v!r}"))
        if "prefill_local" in op and not isinstance(op["prefill_local"], bool):
            issues.append(_issue(E_OPERATIONAL, "operational.prefill_local",
                                 f"prefill_local must be a boolean, got {op['prefill_local']!r}"))
        return issues

    # ---- phase 2: topology --------------------------------------------------

    def phase_topology(self, data) -> list[SwarmIssue]:
        issues: list[SwarmIssue] = []
        boxes = data.get("boxes")
        if not isinstance(boxes, list) or len(boxes) == 0:
            return [_issue(E_REQUIRED, "boxes", "boxes must be a non-empty list")]
        box_names: set[str] = set()
        head_count = 0
        for bi, box in enumerate(boxes):
            bpath = f"boxes[{bi}]"
            if not isinstance(box, Mapping):
                issues.append(_issue(E_TYPE, bpath, "box must be a mapping"))
                continue
            name = box.get("name")
            if not isinstance(name, str):
                issues.append(_issue(E_REQUIRED, f"{bpath}.name", "box name is required (string)"))
            elif name in box_names:
                issues.append(_issue(E_NAME_DUP, f"{bpath}.name", f"duplicate box name {name!r}"))
            else:
                box_names.add(name)
            nodes = box.get("nodes")
            if not isinstance(nodes, list) or len(nodes) == 0:
                issues.append(_issue(E_REQUIRED, f"{bpath}.nodes", "each box needs at least one node"))
                continue
            for ni, node in enumerate(nodes):
                npath = f"{bpath}.nodes[{ni}]"
                head_count += self._check_node(node, npath, name if isinstance(name, str) else "?", issues)
        if head_count != 1:
            issues.append(_issue(E_HEAD_COUNT, "boxes",
                                 f"exactly one node must have role: head, found {head_count}"))
        return issues

    def _check_node(self, node, npath, box_name, issues) -> int:
        """Validate one node; return 1 if it is a head node, else 0."""
        if not isinstance(node, Mapping):
            issues.append(_issue(E_TYPE, npath, "node must be a mapping"))
            return 0
        name = node.get("name")
        if not isinstance(name, str):
            issues.append(_issue(E_REQUIRED, f"{npath}.name", "node name is required (string)"))
        elif name in self.node_to_box:
            issues.append(_issue(E_NAME_DUP, f"{npath}.name", f"duplicate node name {name!r} (global)"))
        else:
            self.node_to_box[name] = box_name

        role = node.get("role")
        is_head = role == "head"
        if role is None:
            issues.append(_issue(E_REQUIRED, f"{npath}.role", "node role is required"))
        elif role not in ("head", "worker"):
            issues.append(_issue(E_TYPE, f"{npath}.role", f"role must be head|worker, got {role!r}"))

        has_lanes = isinstance(node.get("lanes"), list) and len(node.get("lanes")) > 0

        if is_head:
            if has_lanes:
                issues.append(_issue(E_WORKER_SHAPE, f"{npath}.lanes",
                                     "head nodes must not declare lanes"))
            # transport optional on head; validate it if present
            if node.get("transport") is not None:
                self._check_transport(node["transport"], f"{npath}.transport", issues, require_all=False)
            return 1

        if role == "worker":
            self._check_transport(node.get("transport"), f"{npath}.transport", issues, require_all=True)
            lanes = node.get("lanes")
            if not isinstance(lanes, list) or len(lanes) != 1:
                n = len(lanes) if isinstance(lanes, list) else 0
                issues.append(_issue(E_WORKER_SHAPE, f"{npath}.lanes",
                                     f"a worker node must have exactly one lane in v0, found {n}"))
                lanes = lanes if isinstance(lanes, list) else []
            for li, lane in enumerate(lanes):
                self._check_lane(lane, f"{npath}.lanes[{li}]", name, issues)
        return 0

    def _check_transport(self, transport, tpath, issues, *, require_all):
        if transport is None:
            if require_all:
                issues.append(_issue(E_WORKER_SHAPE, tpath, "worker node requires a transport block"))
            return
        if not isinstance(transport, Mapping):
            issues.append(_issue(E_WORKER_SHAPE, tpath, "transport must be a mapping"))
            return
        for endpoint in ("management", "reop", "preload"):
            if endpoint not in transport:
                if require_all:
                    issues.append(_issue(E_WORKER_SHAPE, f"{tpath}.{endpoint}",
                                         f"worker transport requires the {endpoint!r} endpoint"))
                continue
            self._check_endpoint(transport[endpoint], f"{tpath}.{endpoint}", issues)

    def _check_endpoint(self, raw, path, issues):
        if isinstance(raw, str):
            scheme, host, _port, iss = _parse_uri(raw, path)
            if iss:
                issues.append(iss)
                return
            if scheme == "tcp":
                self.warnings.append(_issue(W_SCALAR_TCP, path,
                                            "scalar tcp:// endpoint used for both bind and connect; "
                                            "prefer object form with separate bind/connect"))
                if host in _WILDCARD_HOSTS:
                    issues.append(_issue(E_CONNECT_WILDCARD, path,
                                         "scalar tcp:// endpoint uses a wildcard host, which cannot be a connect target"))
            return
        if isinstance(raw, Mapping):
            if "bind" not in raw or "connect" not in raw:
                issues.append(_issue(E_ENDPOINT, path, "object endpoint requires both 'bind' and 'connect'"))
                return
            _bscheme, _bhost, _bport, biss = _parse_uri(raw["bind"], f"{path}.bind")
            if biss:
                issues.append(biss)
            cscheme, chost, _cport, ciss = _parse_uri(raw["connect"], f"{path}.connect")
            if ciss:
                issues.append(ciss)
            elif cscheme == "tcp" and chost in _WILDCARD_HOSTS:
                issues.append(_issue(E_CONNECT_WILDCARD, f"{path}.connect",
                                     "connect address must not use the tcp wildcard host (* / 0.0.0.0)"))
            return
        issues.append(_issue(E_ENDPOINT, path, "endpoint must be a scalar URI or a {bind, connect} object"))

    def _check_lane(self, lane, lpath, node_name, issues):
        if not isinstance(lane, Mapping):
            issues.append(_issue(E_TYPE, lpath, "lane must be a mapping"))
            return
        name = lane.get("name")
        if not isinstance(name, str):
            issues.append(_issue(E_REQUIRED, f"{lpath}.name", "lane name is required (string)"))
        elif name in self.lane_to_node:
            issues.append(_issue(E_NAME_DUP, f"{lpath}.name", f"duplicate lane name {name!r} (global)"))
        else:
            self.lane_to_node[name] = node_name
            self.worker_lanes.add(name)
        backend = lane.get("backend")
        if backend is None:
            issues.append(_issue(E_REQUIRED, f"{lpath}.backend", "lane backend is required"))
        elif backend not in _KNOWN_BACKENDS:
            issues.append(_issue(E_BACKEND_UNKNOWN, f"{lpath}.backend",
                                 f"unknown backend {backend!r} (known: {sorted(_KNOWN_BACKENDS)})"))
        for rf in _RESERVED_LANE_FIELDS:
            if rf in lane:
                issues.append(_issue(E_RESERVED, f"{lpath}.{rf}",
                                     f"field {rf!r} is reserved for a future schema_version"))
        # device_id: lifted (T20 D-121 (device_id un-reserved lift)) but ONLY on a GPU-kind lane. On a pytorch_cpu
        # (or unknown) lane it STAYS a reserved-field rejection. On a GPU lane it must
        # be a non-negative integer. swarm_yaml_v0_v3 §"Reserved fields".
        if "device_id" in lane:
            if backend not in _GPU_BACKENDS:
                issues.append(_issue(E_RESERVED, f"{lpath}.device_id",
                                     f"field 'device_id' is reserved except on a GPU-kind backend lane "
                                     f"(got backend {backend!r}); reserved for a future schema_version"))
            else:
                v = lane["device_id"]
                if not _is_int(v) or v < 0:
                    issues.append(_issue(E_TYPE, f"{lpath}.device_id",
                                         f"device_id must be a non-negative integer, got {v!r}"))
        if "num_threads" in lane and lane["num_threads"] is not None and not _is_int(lane["num_threads"]):
            issues.append(_issue(E_TYPE, f"{lpath}.num_threads", "num_threads must be an integer"))

    # ---- phase 3: placement -------------------------------------------------

    def phase_placement(self, data):
        """Return (issues, layer_modes, assignments)."""
        issues: list[SwarmIssue] = []
        meta = data["model"]["metadata"]
        n_layers = meta["n_layers"]
        n_experts = meta["n_routed_experts_per_layer"]
        moe = set(meta["moe_layers"])

        placement = data.get("placement")
        if not isinstance(placement, Mapping) or "rules" not in placement:
            return [_issue(E_REQUIRED, "placement.rules", "placement.rules is required")], {}, {}
        rules = placement["rules"]
        if not isinstance(rules, list) or len(rules) == 0:
            return [_issue(E_REQUIRED, "placement.rules", "placement.rules must be a non-empty list")], {}, {}

        layer_cover: dict[int, int] = {}
        layer_modes: dict[int, str] = {}
        assignments: dict[tuple, str] = {}

        for ri, rule in enumerate(rules):
            rpath = f"placement.rules[{ri}]"
            if not isinstance(rule, Mapping):
                issues.append(_issue(E_TYPE, rpath, "placement rule must be a mapping"))
                continue
            sel_keys = [k for k in ("layer", "layer_range", "layer_ids") if k in rule]
            if len(sel_keys) != 1:
                issues.append(_issue(E_SELECTOR, rpath,
                                     f"a rule needs exactly one of layer/layer_range/layer_ids, found {sel_keys}"))
                continue
            layers, sel_iss = _expand_layer_selector(rule, sel_keys[0], rpath)
            if sel_iss:
                issues.append(sel_iss)
                continue

            mode = rule.get("mode")
            if mode not in ("dense", "decline", "intercept", "dynamic"):
                issues.append(_issue(E_TYPE, f"{rpath}.mode",
                                     f"mode must be dense|decline|intercept, got {mode!r}"))
                continue
            # dynamic is rejected BEFORE any MTP/coverage concern (check-order pin).
            if mode == "dynamic":
                issues.append(_issue(E_DYNAMIC_RESERVED, f"{rpath}.mode",
                                     "mode 'dynamic' is reserved for a future schema_version"))
                continue

            has_experts = rule.get("experts") is not None
            if mode in ("dense", "decline") and has_experts:
                issues.append(_issue(E_EXPERTS_BLOCK, f"{rpath}.experts",
                                     f"mode {mode!r} must not carry an experts block"))
            if mode == "intercept" and not has_experts:
                issues.append(_issue(E_EXPERTS_BLOCK, f"{rpath}.experts",
                                     "intercept rule requires an experts block"))

            rule_expert_map = {}
            if mode == "intercept" and has_experts:
                rule_expert_map, exp_iss = _expand_experts(
                    rule["experts"], n_experts, rpath, self.worker_lanes)
                issues.extend(exp_iss)

            for L in layers:
                if L < 0 or L >= n_layers:
                    # Outside the layer domain — MTP-declared or genuinely unknown.
                    if L in self.mtp:
                        if mode in ("intercept", "decline"):
                            issues.append(_issue(E_MTP_PLACEMENT, rpath,
                                                 f"layer {L}: {MTP_SCOPE_PHRASE} "
                                                 f"(mode {mode!r} on a declared MTP block index)"))
                        else:  # dense on an MTP index — edge E2, no scope phrase
                            issues.append(_issue(E_LAYER_UNKNOWN, rpath,
                                                 f"MTP block index {L} cannot be placed as dense in schema_version 0"))
                    else:
                        issues.append(_issue(E_LAYER_UNKNOWN, rpath,
                                             f"layer {L} is outside [0, {n_layers}) and not a declared MTP block index"))
                    continue
                # in-domain layer
                layer_cover[L] = layer_cover.get(L, 0) + 1
                layer_modes[L] = mode
                if mode == "dense" and L in moe:
                    issues.append(_issue(E_MOE_CROSSCHECK, rpath,
                                         f"layer {L} is in moe_layers but placed as dense"))
                if mode in ("decline", "intercept") and L not in moe:
                    issues.append(_issue(E_MOE_CROSSCHECK, rpath,
                                         f"layer {L} is not in moe_layers but placed as {mode}"))
                if mode == "intercept":
                    for eid, lane in rule_expert_map.items():
                        assignments[(L, eid)] = lane

        # whole-model layer coverage over [0, n_layers)
        for L in range(n_layers):
            c = layer_cover.get(L, 0)
            if c == 0:
                issues.append(_issue(E_LAYER_COVERAGE, "placement",
                                     f"layer {L} is not covered by any rule (gap)"))
            elif c > 1:
                issues.append(_issue(E_LAYER_COVERAGE, "placement",
                                     f"layer {L} is covered by {c} rules (overlap)"))
        return issues, layer_modes, assignments


def _expand_layer_selector(rule, key, rpath):
    if key == "layer":
        v = rule["layer"]
        if not _is_int(v):
            return None, _issue(E_SELECTOR, rpath, f"layer must be an integer, got {v!r}")
        return [v], None
    if key == "layer_range":
        r = rule["layer_range"]
        if not (isinstance(r, list) and len(r) == 2 and all(_is_int(x) for x in r)):
            return None, _issue(E_SELECTOR, rpath, f"layer_range must be [start, end] integers, got {r!r}")
        s, e = r
        if s > e:
            return None, _issue(E_SELECTOR, rpath, f"layer_range start must be <= end, got {r!r}")
        return list(range(s, e + 1)), None
    # layer_ids
    ids = rule["layer_ids"]
    if not (isinstance(ids, list) and len(ids) > 0 and all(_is_int(x) for x in ids)):
        return None, _issue(E_SELECTOR, rpath, f"layer_ids must be a non-empty list of integers, got {ids!r}")
    if len(set(ids)) != len(ids):
        return None, _issue(E_SELECTOR, rpath, f"layer_ids contains duplicates: {ids!r}")
    return list(ids), None


def _expand_expert_selector(entry, key, epath):
    if key == "expert_range":
        r = entry["expert_range"]
        if not (isinstance(r, list) and len(r) == 2 and all(_is_int(x) for x in r)):
            return None, _issue(E_SELECTOR, epath, f"expert_range must be [start, end] integers, got {r!r}")
        s, e = r
        if s > e:
            return None, _issue(E_SELECTOR, epath, f"expert_range start must be <= end, got {r!r}")
        return list(range(s, e + 1)), None
    ids = entry["expert_ids"]
    if not (isinstance(ids, list) and len(ids) > 0 and all(_is_int(x) for x in ids)):
        return None, _issue(E_SELECTOR, epath, f"expert_ids must be a non-empty list of integers, got {ids!r}")
    if len(set(ids)) != len(ids):
        return None, _issue(E_SELECTOR, epath, f"expert_ids contains duplicates: {ids!r}")
    return list(ids), None


def _expand_experts(experts, n_experts, rpath, worker_lanes):
    """Expand an intercept rule's experts block; validate per-rule coverage of
    [0, n_experts) exactly once, and that each lane FK resolves to a worker lane."""
    issues: list[SwarmIssue] = []
    mapping: dict[int, str] = {}
    counts: dict[int, int] = {}
    if not isinstance(experts, list) or len(experts) == 0:
        return {}, [_issue(E_EXPERTS_BLOCK, f"{rpath}.experts",
                           "intercept experts must be a non-empty list")]
    for ei, entry in enumerate(experts):
        epath = f"{rpath}.experts[{ei}]"
        if not isinstance(entry, Mapping):
            issues.append(_issue(E_TYPE, epath, "expert assignment must be a mapping"))
            continue
        sel = [k for k in ("expert_range", "expert_ids") if k in entry]
        if len(sel) != 1:
            issues.append(_issue(E_SELECTOR, epath,
                                 f"an assignment needs exactly one of expert_range/expert_ids, found {sel}"))
            continue
        ids, iss = _expand_expert_selector(entry, sel[0], epath)
        if iss:
            issues.append(iss)
            continue
        lane = entry.get("lane")
        if not isinstance(lane, str):
            issues.append(_issue(E_LANE_UNKNOWN, f"{epath}.lane", "expert assignment requires a lane name"))
            lane = None
        elif lane not in worker_lanes:
            issues.append(_issue(E_LANE_UNKNOWN, f"{epath}.lane",
                                 f"lane {lane!r} does not resolve to any worker-node lane"))
        for eid in ids:
            if eid < 0 or eid >= n_experts:
                issues.append(_issue(E_EXPERT_COVERAGE, epath,
                                     f"expert {eid} is outside [0, {n_experts})"))
                continue
            counts[eid] = counts.get(eid, 0) + 1
            if lane is not None:
                mapping[eid] = lane
    for e in range(n_experts):
        c = counts.get(e, 0)
        if c == 0:
            issues.append(_issue(E_EXPERT_COVERAGE, rpath,
                                 f"expert {e} is not assigned to any lane (gap)"))
        elif c > 1:
            issues.append(_issue(E_EXPERT_COVERAGE, rpath,
                                 f"expert {e} is assigned to multiple lanes (overlap)"))
    return mapping, issues


# --- model construction (from an already-validated dict) ---------------------


def _endpoint_pair(raw) -> EndpointPair:
    if isinstance(raw, str):
        return EndpointPair(raw, raw)
    return EndpointPair(raw["bind"], raw["connect"])


def _build_model(data) -> ModelSection:
    m = data["model"]
    meta = m["metadata"]
    metadata = ModelMetadata(
        hidden_size=meta["hidden_size"],
        ffn_intermediate_size=meta["ffn_intermediate_size"],
        activation_fn=meta["activation_fn"],
        activation_dtype=meta["activation_dtype"],
        weight_dtype_or_quant=meta["weight_dtype_or_quant"],
        n_layers=meta["n_layers"],
        n_routed_experts_per_layer=meta["n_routed_experts_per_layer"],
        n_shared_experts_per_layer=meta["n_shared_experts_per_layer"],
        router_top_k=meta["router_top_k"],
        moe_layers=tuple(meta["moe_layers"]),
        # F4/SI-029: normalize the declared layout map to int keys (YAML may parse the
        # layer keys as int already; be defensive). None when the swarm omits it.
        ffn_layout_by_layer=(
            {int(k): str(v) for k, v in meta["ffn_layout_by_layer"].items()}
            if meta.get("ffn_layout_by_layer") is not None else None),
    )
    return ModelSection(
        identity=m["identity"],
        # SI-018: optional in load_mode=live ("" when omitted; split mode required them
        # at _check_model so an empty value can only reach a live consumer).
        head_path=m.get("head_path", ""),
        shard_root=m.get("shard_root", ""),
        metadata=metadata,
        full_model_path=m.get("full_model_path"),
        load_mode=m.get("load_mode", "split"),
    )


def _build_boxes(data) -> tuple:
    boxes = []
    for box in data["boxes"]:
        nodes = []
        for node in box["nodes"]:
            transport = None
            t = node.get("transport")
            if isinstance(t, Mapping) and all(k in t for k in ("management", "reop", "preload")):
                transport = Transport(
                    management=_endpoint_pair(t["management"]),
                    reop=_endpoint_pair(t["reop"]),
                    preload=_endpoint_pair(t["preload"]),
                )
            lanes = tuple(
                Lane(name=l["name"], backend=l["backend"], num_threads=l.get("num_threads"),
                     device_id=l.get("device_id"))
                for l in (node.get("lanes") or [])
            )
            nodes.append(Node(name=node["name"], role=node["role"], transport=transport,
                              lanes=lanes, shard_root=node.get("shard_root")))
        boxes.append(Box(name=box["name"], nodes=tuple(nodes), notes=box.get("notes")))
    return tuple(boxes)


def _build_placement(data) -> tuple:
    rules = []
    for rule in data["placement"]["rules"]:
        sel_key = next(k for k in ("layer", "layer_range", "layer_ids") if k in rule)
        layers, _ = _expand_layer_selector(rule, sel_key, "")
        experts = []
        if rule.get("experts"):
            for entry in rule["experts"]:
                esel = next(k for k in ("expert_range", "expert_ids") if k in entry)
                ids, _ = _expand_expert_selector(entry, esel, "")
                experts.append(ExpertAssignment(lane=entry.get("lane"), expert_ids=tuple(ids or [])))
        rules.append(PlacementRule(mode=rule["mode"], layers=tuple(layers or []),
                                   experts=tuple(experts)))
    return tuple(rules)


def _build_operational(data) -> Operational:
    op = data.get("operational") or {}
    return Operational(
        reop_timeout_ms=op.get("reop_timeout_ms", 1000),
        max_tokens_per_request=op.get("max_tokens_per_request", 8192),
        max_assignments_per_request=op.get("max_assignments_per_request", 65536),
        max_preload_experts=op.get("max_preload_experts", 1024),
        prefill_local=op.get("prefill_local", False),
    )


def _build_swarm(data) -> Swarm:
    return Swarm(
        swarm_version=data["swarm_version"],
        schema_version=data["schema_version"],
        model=_build_model(data),
        boxes=_build_boxes(data),
        placement=_build_placement(data),
        operational=_build_operational(data),
    )


# --- public entry points -----------------------------------------------------


def validate(data, *, mtp_layers: Optional[Sequence[int]] = None) -> LoadResult:
    """Validate an already-parsed mapping. Raises SwarmValidationError.

    ``mtp_layers`` is the injected MTP-declaration channel (hld H6): the schema
    file does not carry it (it is describe-sourced runtime data). Defaults to
    "none declared".
    """
    if not isinstance(data, Mapping):
        raise SwarmValidationError([_issue(E_YAML, "<root>", "swarm.yaml must be a mapping at the top level")])

    v = _Validator(mtp_layers)

    issues = v.phase_structure(data)
    if issues:
        raise SwarmValidationError(issues)

    issues = v.phase_topology(data)
    if issues:
        raise SwarmValidationError(issues)

    issues, layer_modes, assignments = v.phase_placement(data)
    if issues:
        raise SwarmValidationError(issues)

    swarm = _build_swarm(data)
    view = PlacementView(
        layer_modes=layer_modes,
        assignments=assignments,
        lane_to_node=dict(v.lane_to_node),
        node_to_box=dict(v.node_to_box),
    )
    return LoadResult(swarm=swarm, placement=view, warnings=list(v.warnings))


def load_swarm(source, *, mtp_layers: Optional[Sequence[int]] = None) -> LoadResult:
    """Read a file → yaml.safe_load → validate. Raises SwarmValidationError.

    Safe-YAML only (product law): a hostile ``!!python/...`` tag surfaces as an
    ``E_YAML`` issue, never executes.
    """
    path = Path(source)
    try:
        text = path.read_text()
    except OSError as exc:
        raise SwarmValidationError([_issue(E_YAML, str(source), f"cannot read swarm.yaml: {exc}")]) from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SwarmValidationError([_issue(E_YAML, str(source), f"unsafe or unparseable YAML: {exc}")]) from exc
    if not isinstance(data, Mapping):
        raise SwarmValidationError([_issue(E_YAML, str(source),
                                           "swarm.yaml did not parse to a mapping")])
    return validate(data, mtp_layers=mtp_layers)
