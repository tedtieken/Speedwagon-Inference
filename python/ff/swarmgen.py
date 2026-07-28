"""`ff swarm generate` (todo-2-35) — scaffold a swarm.yaml from a source model + worker endpoints.

REUSE, do not reinvent: model facts come from `ff.inspect.inspect_source` (the same offline
GGUF read `ff model inspect` surfaces); the draft SHAPE + contiguous expert partition come from the
already-present-but-unused `ff.discover.negotiate_draft_swarm`; and the result is round-tripped
through the REAL `ff_swarm` validator (`ff.discover.validate_draft`) before it is written — the
scaffold is never trusted more than a hand-authored swarm.yaml.

This module calls `ff.discover` functions READ-ONLY and edits nothing in `ff.discover` /
`ff_worker` (todo-2-33 owns that code). Worker endpoints are supplied explicitly here (NOT LAN-
discovered), so the discovery security posture does not apply; `safety_note` is off.

Naming ("generate" vs "scaffold" vs bare `swarm`) and whether a separate `from-discover` mode
exists are the human's call (call sheet CS-3); `generate` is the reversible default.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


class SwarmGenError(Exception):
    """Fatal `ff swarm generate` failure; ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        self.exit_code = exit_code
        super().__init__(message)


def _parse_worker(spec: str):
    """Parse a ``HOST:MGMT[:REOP:PRELOAD]`` worker endpoint spec into an Advert-shaped stand-in
    that `negotiate_draft_swarm` reads (attributes only — no discovery Advert is constructed, so
    this touches no todo-2-33 type). When only MGMT is given, REOP=MGMT+1, PRELOAD=MGMT+2."""
    parts = spec.split(":")
    if len(parts) not in (2, 4):
        raise SwarmGenError(
            f"bad --worker {spec!r}: expected HOST:MGMT or HOST:MGMT:REOP:PRELOAD", exit_code=1)
    host = parts[0]
    if not host:
        raise SwarmGenError(f"bad --worker {spec!r}: empty host", exit_code=1)
    try:
        ports = [int(p) for p in parts[1:]]
    except ValueError as e:
        raise SwarmGenError(f"bad --worker {spec!r}: non-integer port ({e})", exit_code=1) from e
    if len(ports) == 1:
        mgmt = ports[0]
        reop, preload = mgmt + 1, mgmt + 2
    else:
        mgmt, reop, preload = ports
    a = SimpleNamespace(
        source_ip=host,
        worker_instance_id=f"gen-{host}-{mgmt}",
        management_port=mgmt, reop_port=reop, preload_port=preload,
        management_endpoint=f"tcp://{host}:{mgmt}",
        reop_endpoint=f"tcp://{host}:{reop}",
        preload_endpoint=f"tcp://{host}:{preload}",
        state="generated",
    )
    return SimpleNamespace(advert=a)


def generate_swarm(*, source: str, workers: list[str], out: str, head_path: str,
                   shard_root: str, identity: str | None = None,
                   force: bool = False, dry_run: bool = False) -> dict:
    """Scaffold a swarm.yaml dict from ``source`` (a source MoE GGUF) and explicit worker
    endpoints. Validates via the real ff_swarm validator; writes ``out`` unless ``dry_run``.
    Raises SwarmGenError. Returns the (validated) draft dict."""
    from ff.discover import negotiate_draft_swarm, validate_draft
    from ff.inspect import inspect_source
    from ff.split import FFSplitError

    if not workers:
        raise SwarmGenError("no --worker endpoints given (need at least one)", exit_code=1)
    out_path = Path(out)
    if out_path.exists() and not force and not dry_run:
        raise SwarmGenError(f"refusing to overwrite existing {out} (pass --force)", exit_code=6)

    try:
        facts = inspect_source(source).metadata
    except FFSplitError as e:  # already a named source diagnostic (exit 3)
        raise SwarmGenError(f"cannot read source model {source!r}: {e.message}",
                            exit_code=getattr(e, "exit_code", 3)) from e

    candidates = [_parse_worker(w) for w in workers]
    ident = identity or Path(source).stem

    try:
        draft = negotiate_draft_swarm(
            candidates, model_facts=facts, identity=ident, head_path=head_path,
            shard_root=shard_root, safety_note=False)
    except Exception as e:  # noqa: BLE001 — NegotiationError etc. -> one clean diagnostic
        raise SwarmGenError(f"cannot place experts across {len(workers)} worker(s): {e}",
                            exit_code=1) from e

    # Round-trip through the REAL validator — the scaffold is never admitted unchecked.
    try:
        validate_draft(draft)
    except Exception as e:  # noqa: BLE001
        raise SwarmGenError(f"generated swarm.yaml failed validation: {e}", exit_code=1) from e

    if not dry_run:
        import yaml
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
    return draft
