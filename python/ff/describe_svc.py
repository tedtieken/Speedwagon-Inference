"""`ff describe` service (todo-2-35) — standalone per-box REOP capability self-check.

A thin, command-neutral service over the existing Builder describe client
(`ff.builder.describe.describe_receiver` + the hardened `validate_describe_response`, todo-2-35
L5). It runs the SAME describe handshake the Builder runs at session start, without spinning up a
full session or launching any binary — so an operator (or `ff doctor`) can ask each worker Box
"what did you load, and are you ready?" in isolation.

Reuse only: the REQ framing, readiness retry, safe-YAML parse, and header validation all live in
`ff.builder.describe`. This module resolves configured Boxes and renders results; it re-implements
no wire logic. `ff model inspect` is OFFLINE source-GGUF inspection and is NOT a substitute for this
live capability probe.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import zmq

from ff.builder import BuilderConfig, DescribeError, describe_receiver


class DescribeSvcError(Exception):
    """Fatal `ff describe` failure; ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        self.exit_code = exit_code
        super().__init__(message)


@dataclass
class BoxDescribe:
    box: str
    node: str
    endpoint: str
    ok: bool
    body: dict | None = None
    error: str | None = None


@dataclass
class DescribeReport:
    boxes: list[BoxDescribe] = field(default_factory=list)
    selected: bool = False   # True when a --box filter was applied (coverage NOT global)

    @property
    def ok(self) -> bool:
        return bool(self.boxes) and all(b.ok for b in self.boxes)


def _validate_describe_body(body: dict, *, expected_box: str, identity: str) -> None:
    """Standalone body health check (M5): reject an empty/garbage describe body. Verifies the
    supported schema_version, a resolvable reop_version, and the box-name identity — the subset of
    the Builder's response-meta validation that needs only the body + the contacted box name (no
    head/swarm cross-check). Raises DescribeError on any violation."""
    if not isinstance(body, dict) or not body:
        raise DescribeError("describe body is empty — worker reported no capabilities",
                            identity=identity)
    sv = body.get("schema_version")
    if not isinstance(sv, int) or isinstance(sv, bool) or sv not in (1, 2):
        raise DescribeError(f"describe body schema_version {sv!r} unsupported "
                            f"(supported: 1, 2)", identity=identity)
    rv = body.get("reop_version")
    srv = body.get("supported_reop_versions")
    if not isinstance(rv, int) or isinstance(rv, bool):
        raise DescribeError(f"describe body reop_version {rv!r} is not an integer",
                            identity=identity)
    if not isinstance(srv, list) or 1 not in srv or rv != 1:
        raise DescribeError(f"describe body reop_version must resolve to 1 in v0 "
                            f"(got {rv!r}, supported {srv!r})", identity=identity)
    wbn = body.get("worker_box_name")
    if wbn != expected_box:
        raise DescribeError(f"describe body worker_box_name {wbn!r} != contacted box "
                            f"{expected_box!r} (stale worker / swapped port / copied config)",
                            identity=identity)


def _worker_targets(loaded, box_filter: set[str] | None, node_filter: set[str] | None):
    """Yield (box_name, node_name, management_connect_endpoint) for every worker node, in
    declaration order. ``--box`` selects every worker role on the named physical box; ``--node``
    selects the exact worker process/role instance (Decision 6). When both are given a node
    matching EITHER selector is included."""
    for box in loaded.swarm.boxes:
        for node in box.nodes:
            if node.role != "worker":
                continue
            if node.transport is None:
                continue
            if box_filter is not None or node_filter is not None:
                by_box = box_filter is not None and box.name in box_filter
                by_node = node_filter is not None and node.name in node_filter
                if not (by_box or by_node):
                    continue
            yield box.name, node.name, node.transport.management.connect


def describe_boxes(config: str, *, boxes: list[str] | None = None, nodes: list[str] | None = None,
                   describe_timeout_ms: int = 2000, ready_wait_ms: int = 120000) -> DescribeReport:
    """Describe worker nodes in ``config``: every worker (no filter), or those on the named
    ``boxes`` (--box) and/or the exact ``nodes`` (--node). Raises DescribeSvcError(exit_code=3)
    on an invalid swarm.yaml or an unknown box/node name."""
    import ff_swarm
    try:
        loaded = ff_swarm.load_swarm(str(config))
    except Exception as e:  # noqa: BLE001 — SwarmValidationError / missing / broken file
        raise DescribeSvcError(f"swarm.yaml {config!r} is invalid: {e}", exit_code=3) from e

    box_filter = set(boxes) if boxes else None
    node_filter = set(nodes) if nodes else None
    if box_filter is not None:
        known = {b.name for b in loaded.swarm.boxes}
        missing = sorted(box_filter - known)
        if missing:
            raise DescribeSvcError(
                f"no such box(es) in {config}: {', '.join(missing)} "
                f"(known: {', '.join(sorted(known))})", exit_code=3)
    if node_filter is not None:
        known_nodes = {n.name for b in loaded.swarm.boxes for n in b.nodes if n.role == "worker"}
        missing = sorted(node_filter - known_nodes)
        if missing:
            raise DescribeSvcError(
                f"no such worker node(s) in {config}: {', '.join(missing)} "
                f"(known: {', '.join(sorted(known_nodes))})", exit_code=3)

    targets = list(_worker_targets(loaded, box_filter, node_filter))
    if not targets:
        sel = box_filter or node_filter
        raise DescribeSvcError(
            "no worker nodes to describe" + (f" for selector {sorted(sel)}" if sel
                                             else " in this swarm"), exit_code=3)

    cfg = BuilderConfig(describe_timeout_ms=describe_timeout_ms, ready_wait_ms=ready_wait_ms)
    report = DescribeReport(selected=(box_filter is not None or node_filter is not None))
    ctx = zmq.Context()
    try:
        for box_name, node_name, ep in targets:
            try:
                res = describe_receiver(ep, cfg, identity=node_name, ctx=ctx)
                # M5: a describe response is not "healthy" just because the transport succeeded — an
                # empty/garbage body ({}) must NOT read as green. Assert the body carries a supported
                # schema_version, a resolvable reop_version, and names the box we contacted (the same
                # standalone checks the Builder's steps 3-5 make; the full session cross-check
                # against head/swarm metadata stays in `ff wip doctor` plan.preflight).
                _validate_describe_body(dict(res.body), expected_box=box_name, identity=node_name)
                report.boxes.append(BoxDescribe(box=box_name, node=node_name, endpoint=ep,
                                                ok=True, body=dict(res.body)))
            except DescribeError as e:
                report.boxes.append(BoxDescribe(box=box_name, node=node_name, endpoint=ep,
                                                ok=False, error=str(e)))
    finally:
        ctx.term()
    return report


def render_report(report: DescribeReport, *, as_json: bool, stream=None) -> None:
    stream = stream if stream is not None else sys.stderr
    if as_json:
        import json
        out = {
            "describe_cli_schema_version": 1,
            "overall": "pass" if report.ok else "fail",
            "coverage": "not-evaluated (box selection)" if report.selected else "all-boxes",
            "boxes": [
                {"box": b.box, "node": b.node, "endpoint": b.endpoint,
                 "status": "pass" if b.ok else "fail",
                 "error": b.error, "raw": b.body}
                for b in report.boxes
            ],
        }
        json.dump(out, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    for b in report.boxes:
        if b.ok and b.body:
            mm = b.body.get("model_metadata", {}) or {}
            lanes = b.body.get("lane_runners", []) or []
            n_experts = sum(len(e.get("expert_ids", []))
                            for lane in lanes for e in lane.get("loaded_experts", []) or [])
            print(f"ff describe: {b.box}/{b.node} OK  schema={b.body.get('schema_version')} "
                  f"reop={b.body.get('reop_version')} identity={b.body.get('model_identity')!r} "
                  f"lanes={len(lanes)} loaded-experts={n_experts} "
                  f"layers={mm.get('n_layers')}", file=stream)
        else:
            print(f"ff describe: {b.box}/{b.node} FAIL ({b.endpoint}): {b.error}", file=stream)
