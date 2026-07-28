"""`ff-worker --from-swarm --as <node>` startup (swarm_yaml §9, hld §3).

Resolves a worker Node from a swarm.yaml into a ``ReceiverConfig`` with loaded
Lane Runners. Maps ``ff_swarm``'s ``E_LANE_UNKNOWN`` (raised for BOTH unknown
node and head node — todo-2 hld-patch H3) onto a fatal ``WorkerStartupError``
whose message names the requested ``--as`` value, distinguishes the two
branches, and lists the valid worker node names (§5.1.4-shaped diagnosability,
transposed to Node per SPEC_ISSUES SI-001).

``--as`` names a Node (swarm_yaml §9 owns invocation); the enclosing Box name
surfaces separately in describe's ``worker_box_name`` (SI-001).
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import yaml

from ff_swarm import (
    E_LANE_UNKNOWN,
    SwarmValidationError,
    assignments_for_node,
    coresidency,
    load_swarm,
)

from ff_backends import BACKENDS, BackendConfig
from ff_backends import ModelMetadata as BackendModelMetadata
from ff_backends.shard_io import read_shard_metadata
from ff_backends.base import TORCH_DTYPE_FROM_NAME

from .lanes import LaneRunner
from .receiver import ReceiverConfig
from .wire import DTYPE_FROM_NAME


class WorkerStartupError(Exception):
    """Fatal startup failure. ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


def _find_node(result, name):
    for box in result.swarm.boxes:
        for n in box.nodes:
            if n.name == name:
                return n
    return None


def _worker_node_names(result) -> list:
    names = []
    for box in result.swarm.boxes:
        for n in box.nodes:
            if n.role == "worker":
                names.append(n.name)
    return sorted(names)


def _canonical_bank_binding(shard_root: str, pairs, quant: str, *, config_path: str) -> str | None:
    """Validate assigned canonical objects against manifest/package, or select legacy.

    Selection is based on reopened object metadata plus an explicit manifest contract;
    a canonical shard can never fall through to the unbound legacy sentinel.
    """
    root = Path(shard_root)
    manifest_path = root / "manifest.yaml"
    id_re = re.compile(r"^sha256:[0-9a-f]{64}$")

    # Inspect actual assigned objects before manifest-version dispatch.  This defeats
    # a stale v1 manifest placed beside canonical bank bytes.
    conventional = {
        tuple(coordinate): root / (
            f"model-layer-{coordinate[0]}-expert-{coordinate[1]}.{quant}.gguf_ff")
        for coordinate in pairs
    }
    preopened = {}
    for coordinate, artifact in conventional.items():
        if not artifact.is_file():
            continue
        try:
            preopened[coordinate] = read_shard_metadata(artifact)
        except Exception as exc:
            raise WorkerStartupError(f"cannot validate assigned shard {artifact}: {exc}") from exc
    has_canonical_object = any(
        meta.artifact_contract == "ff-canonical-cut-v1" for meta in preopened.values())

    if not manifest_path.is_file():
        if has_canonical_object:
            raise WorkerStartupError(
                f"canonical shard root {root} has no manifest.yaml/meta-package binding; "
                "refusing filename-only inference")
        return None
    try:
        raw = manifest_path.read_bytes()
        manifest = yaml.safe_load(raw)
    except Exception as exc:
        raise WorkerStartupError(f"cannot read canonical manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise WorkerStartupError(f"{manifest_path} is not a manifest mapping")
    if manifest.get("manifest_version") in (1, 2) and "artifact_contract" not in manifest:
        if has_canonical_object:
            raise WorkerStartupError(
                f"canonical shards cannot be loaded through legacy manifest {manifest_path}")
        return None
    if manifest.get("manifest_version") != 3 or \
            manifest.get("artifact_contract") != "ff-canonical-cut-v1":
        raise WorkerStartupError(
            f"{manifest_path} is not an explicit ff-canonical-cut-v1 manifest v3")
    bank_id = manifest.get("expert_bank_id")
    head_id = manifest.get("dense_head_id")
    if not isinstance(bank_id, str) or not id_re.fullmatch(bank_id):
        raise WorkerStartupError(f"{manifest_path} has missing/malformed expert_bank_id")
    if not isinstance(head_id, str) or not id_re.fullmatch(head_id):
        raise WorkerStartupError(f"{manifest_path} has missing/malformed dense_head_id")
    entries = {(entry.get("layer"), entry.get("expert_id")): entry
               for entry in manifest.get("shards", ()) if isinstance(entry, dict)}
    for coordinate in pairs:
        coordinate = tuple(coordinate)
        entry = entries.get(coordinate)
        if entry is None:
            raise WorkerStartupError(
                f"canonical manifest lacks assigned coordinate {coordinate}")
        filename = entry.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise WorkerStartupError(
                f"canonical manifest has unsafe file binding for {coordinate}")
        artifact = root / filename
        try:
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            meta = read_shard_metadata(artifact)
        except Exception as exc:
            raise WorkerStartupError(f"cannot read assigned canonical shard {artifact}: {exc}") from exc
        if digest != entry.get("sha256"):
            raise WorkerStartupError(
                f"assigned canonical shard hash mismatch for {coordinate}: {artifact}")
        if (meta.artifact_contract != "ff-canonical-cut-v1" or
                meta.dense_head_id != head_id or meta.expert_bank_id != bank_id or
                (meta.layer_idx, meta.expert_id) != coordinate):
            raise WorkerStartupError(
                f"assigned shard metadata/role IDs do not match manifest at {coordinate}: {artifact}")

    package_path = os.environ.get("FF_META_PACKAGE")
    if not package_path:
        raise WorkerStartupError(
            "canonical session requires FF_META_PACKAGE environment variable")
    from ff.meta_package import validate_meta_package
    try:
        validate_meta_package(
            package_path=package_path, manifest_path=manifest_path,
            config_path=config_path)
    except Exception as exc:
        raise WorkerStartupError(
            f"canonical meta-package/manifest binding failed: {exc}") from exc
    return bank_id


def worker_config_from_swarm(path: str, node_name: str) -> ReceiverConfig:
    """Build a ReceiverConfig (with loaded lanes) for ``node_name`` in ``path``.

    Steps 1-6 of swarm_yaml §9 (arch §1 runs load before serve). Raises
    WorkerStartupError on any fatal condition.
    """
    try:
        result = load_swarm(path)
    except SwarmValidationError as e:
        raise WorkerStartupError(
            f"swarm.yaml at {path} failed validation: {e}", exit_code=1) from e

    # Step 5 assignment derivation via the canonical API; map E_LANE_UNKNOWN.
    try:
        node_pairs = assignments_for_node(result, node_name)
    except SwarmValidationError as e:
        if any(iss.code == E_LANE_UNKNOWN for iss in e.issues):
            workers = _worker_node_names(result)
            node = _find_node(result, node_name)
            if node is not None and node.role == "head":
                msg = (f"--as {node_name!r} is a head node and hosts no Receiver; "
                       f"worker nodes: {workers}")
            else:
                msg = (f"--as {node_name!r}: no node named {node_name!r} in {path}; "
                       f"worker nodes: {workers}")
            raise WorkerStartupError(msg, exit_code=1) from e
        raise WorkerStartupError(f"swarm.yaml error resolving {node_name!r}: {e}",
                                 exit_code=1) from e

    node = _find_node(result, node_name)
    swarm = result.swarm
    model = swarm.model
    meta = model.metadata
    op = swarm.operational

    if node.transport is None:  # worker validation guarantees a transport; defensive
        raise WorkerStartupError(f"--as {node_name!r}: worker node has no transport block")

    shard_root = node.effective_shard_root(model.shard_root)
    box_name = result.placement.node_to_box[node_name]
    expected_bank_id = _canonical_bank_binding(
        shard_root, node_pairs, meta.weight_dtype_or_quant, config_path=path)

    # todo-2-11 (D-a/D-d/D-g): cooperative co-residency SELF-pin. The worker is launched by a
    # separate command than `ff run`, so it pins itself from the SAME deterministic partition
    # (swarm bytes + machine sysfs physical-core topology) — no wire message. Applied HERE,
    # BEFORE backend construction below, so torch/ggml thread pools latch the pinned affinity
    # and thread budget. Remote / non-co-resident / guard-failed / policy=off ⇒ no-op (fact-3
    # behavior byte-preserved). policy from env FF_CO_RESIDENCY_POLICY (default auto).
    policy = os.environ.get("FF_CO_RESIDENCY_POLICY", "auto")
    pin = coresidency.pin_worker_process(result, node_name, policy)
    print(f"ff-worker: {pin.transcript}", file=sys.stderr)
    if pin.should_pin and pin.threads is not None:
        # own process, before backend ctor — reflect the clamp in the OMP env too.
        os.environ["OMP_NUM_THREADS"] = str(pin.threads)
        wait = os.environ.get("FF_OMP_WAIT_POLICY")
        if wait:
            os.environ["OMP_WAIT_POLICY"] = wait

    if meta.activation_dtype not in DTYPE_FROM_NAME:
        raise WorkerStartupError(
            f"activation_dtype {meta.activation_dtype!r} unsupported on the wire "
            f"(bf16|fp16|fp32)")
    dtype_code = DTYPE_FROM_NAME[meta.activation_dtype]
    torch_dtype = TORCH_DTYPE_FROM_NAME[meta.activation_dtype]

    backend_meta = BackendModelMetadata(
        hidden_size=meta.hidden_size,
        ffn_intermediate_size=meta.ffn_intermediate_size,
        activation_fn=meta.activation_fn,
        activation_dtype=torch_dtype,
        quant_scheme=meta.weight_dtype_or_quant,
        n_experts_per_layer=meta.n_routed_experts_per_layer,
    )

    lanes = []
    for lane in node.lanes:
        # Per-lane (layer, expert) filter over the canonical map — never
        # re-derived: D-011 (ff_swarm shared package). Cross-checks node_pairs
        # by construction (union of lanes).
        pairs = sorted(k for k, ln in result.placement.assignments.items() if ln == lane.name)
        num_threads = lane.num_threads if lane.num_threads is not None else os.cpu_count()
        # D-179 (refined by the §B measurement): a co-resident pin confines this worker to
        # |workerset| PHYSICAL cores, and running MORE threads than pinned cores never helps —
        # it MEASURABLY regresses (todo-2-11 §B: 16 threads pinned to 5 cores = 4.1x SLOWER than
        # unpinned, 410 vs 107 ms/tok). So the pin CAPS the effective thread count at its core
        # budget: an explicit count AT OR BELOW the cap is preserved (operator budget honored,
        # A.6.3), only the incoherent excess is cut. This is what makes the tier-1 floor's
        # "never slower than naive" contract actually hold.
        if pin.should_pin and pin.threads is not None:
            num_threads = min(num_threads, pin.threads)
        # resource_hints: num_threads (CPU knob) + device_id passthrough for GPU-kind
        # lanes (expert_backend §2 "For future CUDA: {'device_id': int}"). device_id is
        # None on CPU lanes (swarm validate rejects it there — D-121 (device_id un-reserved lift)).
        resource_hints = {"num_threads": num_threads}
        if lane.device_id is not None:
            resource_hints["device_id"] = lane.device_id
        cfg = BackendConfig(
            expert_shard_root=shard_root,
            expert_assignment=pairs,
            model_metadata=backend_meta,
            resource_hints=resource_hints,
            expected_identity=model.identity,
            expected_expert_bank_id=expected_bank_id,
        )
        # Registry dispatch (D-122 (startup BACKENDS-registry dispatch)) — resolves PytorchCpuBackend / PytorchCudaBackend by
        # the lane's declared backend. swarm validation already constrained it to a known
        # backend; defensive lookup keeps startup honest if that ever changes.
        backend_cls = BACKENDS.get(lane.backend)
        if backend_cls is None:
            raise WorkerStartupError(
                f"--as {node_name!r}: lane {lane.name!r} declares unknown backend "
                f"{lane.backend!r} (known: {sorted(BACKENDS)})")
        backend = backend_cls(cfg)
        lanes.append(LaneRunner(lane.name, backend))

    return ReceiverConfig(
        management_endpoint=node.transport.management.bind,
        reop_endpoint=node.transport.reop.bind,
        preload_endpoint=node.transport.preload.bind,
        worker_box_name=box_name,
        model_identity=model.identity,
        hidden_size=meta.hidden_size,
        ffn_intermediate_size=meta.ffn_intermediate_size,
        activation_fn=meta.activation_fn,
        activation_dtype_name=meta.activation_dtype,
        activation_dtype_code=dtype_code,
        weight_dtype_or_quant=meta.weight_dtype_or_quant,
        n_routed_experts_per_layer=meta.n_routed_experts_per_layer,
        n_shared_experts_per_layer=meta.n_shared_experts_per_layer,
        router_top_k=meta.router_top_k,
        n_layers=meta.n_layers,
        moe_layers=tuple(meta.moe_layers),
        ffn_layout_by_layer=(dict(meta.ffn_layout_by_layer)
                             if getattr(meta, "ffn_layout_by_layer", None) else None),
        max_tokens_per_request=op.max_tokens_per_request,
        max_assignments_per_request=op.max_assignments_per_request,
        max_preload_experts=op.max_preload_experts,
        reop_timeout_ms=op.reop_timeout_ms,
        lanes=lanes,
    )
