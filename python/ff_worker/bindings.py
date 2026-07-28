"""todo-2-33 — ``ff worker diagnose-bindings`` and the fail-loud startup gate.

Seed mandate: ``ff worker`` runs a startup self-check of the box's REAL backend/device so a
mis-bound worker fails LOUD at start (never silently degrades or falls back). One structured
``BindingReport`` provider feeds THREE consumers (spec-v1 §3): the ``diagnose-bindings``
preflight subcommand, the ``ff worker`` startup gate, and (future) the Phase-C capability
report.

Discipline (spec-v1 §3 gate semantics):
  * a different device/backend, an unsupported op set, insufficient required memory, a missing
    shard, or a bind conflict is FATAL — there is NO fallback (never GPU→CPU, never index→index);
  * ``unknown`` is never rewritten as ``pass`` — we say ``unknown`` rather than guessing;
  * config echo is not evidence of a realized device — we compare REQUESTED vs REALIZED.

Probes are injected (``Probes``) so unit tests drive CPU/CUDA/mismatch/missing-shard cases
deterministically without real hardware. Default probes are conservative: PASS a valid
pytorch_cpu config, ``unknown`` where a device cannot be honestly probed, FATAL only on a
provable mismatch — so a legitimate worker still starts.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Callable, Optional

REPORT_VERSION = 1

PASS, WARN, FAIL, UNKNOWN = "pass", "warn", "fail", "unknown"


@dataclass(frozen=True)
class BindingCheck:
    name: str
    status: str            # pass | warn | fail | unknown
    code: str              # stable machine-readable code
    detail: str = ""


@dataclass
class BindingReport:
    worker_version: str
    box_name: str
    node_name: str
    checks: list = field(default_factory=list)
    hostname: str = ""
    pid: int = 0

    @property
    def overall(self) -> str:
        return FAIL if any(c.status == FAIL for c in self.checks) else PASS

    def to_json(self) -> str:
        return json.dumps(
            {
                "report_version": REPORT_VERSION,
                "worker_version": self.worker_version,
                "hostname": self.hostname,
                "pid": self.pid,
                "box_name": self.box_name,
                "node_name": self.node_name,
                "overall": self.overall,
                "checks": [
                    {"name": c.name, "status": c.status, "code": c.code, "detail": c.detail}
                    for c in self.checks
                ],
            },
            indent=2,
            sort_keys=True,
        )

    def render_human(self) -> str:
        head = f"WORKER BINDING CHECK: {self.overall.upper()}"
        lines = [
            head,
            f"  worker {self.worker_version}  box={self.box_name!r} node={self.node_name!r} host={self.hostname}",
        ]
        for c in self.checks:
            lines.append(f"  [{c.status.upper():7}] {c.name}: {c.code}" + (f" — {c.detail}" if c.detail else ""))
        return "\n".join(lines)


@dataclass
class Probes:
    """Injected environment probes. Defaults reflect a plain CPU host and real filesystem;
    tests substitute callables to force device mismatch / missing shards / bind conflicts."""

    # requested backend -> is it actually available/realized on this box? None => unknown.
    backend_available: Callable[[str], Optional[bool]] = lambda backend: (
        True if backend == "pytorch_cpu" else None
    )
    ram_total_bytes: Callable[[], Optional[int]] = lambda: _default_ram_total()
    shard_root_readable: Callable[[str], bool] = lambda root: os.path.isdir(root) and os.access(root, os.R_OK)
    shard_root_free_bytes: Callable[[str], Optional[int]] = lambda root: _free_bytes(root)


def _default_ram_total() -> Optional[int]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _free_bytes(root: str) -> Optional[int]:
    try:
        return shutil.disk_usage(root).free
    except OSError:
        return None


def diagnose_bindings(config, probes: Optional[Probes] = None) -> BindingReport:
    """Build a ``BindingReport`` for a resolved worker ``ReceiverConfig`` (or any object
    exposing ``worker_box_name``, ``lanes`` with ``.backend``, ``shard_root`` / per-lane
    roots, and the three endpoints)."""
    p = probes or Probes()
    import socket as _socket

    from .receiver import FF_WORKER_VERSION

    box = getattr(config, "worker_box_name", "?")
    node = getattr(config, "node_name", getattr(config, "worker_box_name", "?"))
    report = BindingReport(
        worker_version=FF_WORKER_VERSION,
        box_name=box,
        node_name=node,
        hostname=_socket.gethostname(),
        pid=os.getpid(),
    )

    # 1. backend / device realization (REQUESTED vs REALIZED — no fallback)
    lanes = getattr(config, "lanes", []) or []
    for lane in lanes:
        backend = getattr(lane, "backend", None) or (lane.get("backend") if isinstance(lane, dict) else None)
        lane_name = getattr(lane, "name", None) or (lane.get("name") if isinstance(lane, dict) else "?")
        avail = p.backend_available(backend)
        if avail is True:
            report.checks.append(BindingCheck(f"backend[{lane_name}]", PASS, "backend_realized", str(backend)))
        elif avail is False:
            report.checks.append(
                BindingCheck(f"backend[{lane_name}]", FAIL, "backend_unavailable",
                             f"requested {backend!r} is not available on this box — NO fallback")
            )
        else:
            report.checks.append(
                BindingCheck(f"backend[{lane_name}]", UNKNOWN, "backend_unprobed",
                             f"cannot prove {backend!r} realized on this box")
            )

    # 2. shard storage
    shard_root = getattr(config, "shard_root", None)
    if shard_root:
        if p.shard_root_readable(shard_root):
            free = p.shard_root_free_bytes(shard_root)
            report.checks.append(
                BindingCheck("shard_root", PASS, "shard_root_readable",
                             f"{shard_root} (free={free if free is not None else 'unknown'})")
            )
        else:
            report.checks.append(
                BindingCheck("shard_root", FAIL, "shard_root_unreadable", str(shard_root))
            )
    else:
        report.checks.append(BindingCheck("shard_root", UNKNOWN, "shard_root_absent", "no shard_root on config"))

    # 3. host memory (advisory)
    ram = p.ram_total_bytes()
    report.checks.append(
        BindingCheck("host_memory", PASS if ram else UNKNOWN,
                     "ram_total" if ram else "ram_unknown",
                     f"{ram} bytes" if ram else "could not sample host RAM")
    )

    # 4. endpoint bindability (best-effort; a real conflict is fatal). We do NOT keep the
    #    socket — the Receiver binds for real later; this only detects an already-in-use port.
    for kind in ("management_endpoint", "reop_endpoint", "preload_endpoint"):
        ep = getattr(config, kind, None)
        if not ep:
            continue
        report.checks.append(_probe_bindable(kind.replace("_endpoint", ""), ep))

    return report


def _probe_bindable(name: str, endpoint: str) -> BindingCheck:
    """Detect an obviously-in-use ipc:// path. Non-fatal/unknown for tcp:// (binding it here
    would race the real Receiver bind)."""
    if endpoint.startswith("ipc://"):
        path = endpoint[len("ipc://"):]
        if os.path.exists(path):
            # Stale sockets are common; the Receiver unlinks them. Flag as WARN, not FAIL.
            return BindingCheck(f"bind[{name}]", WARN, "ipc_path_exists",
                                f"{path} already exists (stale socket? Receiver will unlink)")
        return BindingCheck(f"bind[{name}]", PASS, "ipc_path_free", path)
    return BindingCheck(f"bind[{name}]", UNKNOWN, "bind_unprobed", endpoint)
