"""`ff doctor` (todo-2-35) — the read-only "why won't this run" diagnostic aggregator.

doctor COMPOSES existing typed library operations (config load, head-KV read, C8 sha, the
describe service, Builder `validate_session`, split `verify_manifest`) into an ordered checklist
with fix-it prose. It is strictly read-only: it never launches inference, never writes files,
never mutates a swarm.yaml, and — per todo-2-35 L3 — it never subprocesses a sibling `ff` binary
or parses its text. Each check returns a typed record; the CLI renderer is the only formatter.

Ordering is dependency-driven (config → head/C8 → source → describe → plan preflight → shard
integrity): a failed prerequisite SKIPs the checks that depend on it rather than cascading raw
errors. Shard integrity is opt-in (SKIP by default — hashing a large shard set is expensive;
todo-2-35 L4 / call sheet CS-2).
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


@dataclass
class DoctorCheck:
    code: str          # stable dotted id, e.g. "config.schema"
    status: str        # PASS | WARN | FAIL | SKIP
    subject: str       # box / file / endpoint
    summary: str       # one-line result
    remediation: str | None = None   # concrete next action on WARN/FAIL/SKIP


@dataclass
class DoctorReport:
    config: str
    checks: list[DoctorCheck] = field(default_factory=list)

    def add(self, check: DoctorCheck) -> DoctorCheck:
        self.checks.append(check)
        return check

    @property
    def failed(self) -> bool:
        return any(c.status == FAIL for c in self.checks)

    def counts(self) -> dict:
        out = {PASS: 0, WARN: 0, FAIL: 0, SKIP: 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out


def run_checks(config: str, *, boxes: list[str] | None = None, manifest: str | None = None,
               deep: bool = False, describe_timeout_ms: int = 2000,
               ready_wait_ms: int = 120000, n_ubatch: int = 64) -> DoctorReport:
    """Run the doctor checklist against ``config`` and return a DoctorReport (never raises for a
    diagnosis-able condition — failures become FAIL records).

    ``n_ubatch`` is the micro-batch size the plan.preflight admissibility check validates against
    (M4: a real run uses a runtime-configurable ``--n-ubatch``; hard-coding 64 could false-green a
    config a ``--n-ubatch 512`` run would reject on batch-coherence)."""
    report = DoctorReport(config=str(config))

    # 1. config.schema -------------------------------------------------------
    import ff_swarm
    try:
        loaded = ff_swarm.load_swarm(str(config))
    except Exception as e:  # noqa: BLE001
        report.add(DoctorCheck("config.schema", FAIL, str(config),
                               f"swarm.yaml did not load: {e}",
                               "fix swarm.yaml, then rerun `ff doctor`"))
        # config is the root dependency: everything below is unrunnable.
        for code in ("model.head", "c8.sha", "model.source", "worker.describe",
                     "plan.preflight", "split.integrity"):
            report.add(DoctorCheck(code, SKIP, str(config), "skipped (swarm.yaml invalid)",
                                   "resolve config.schema first"))
        return report
    report.add(DoctorCheck("config.schema", PASS, str(config),
                           f"swarm.yaml v{loaded.swarm.schema_version} valid, "
                           f"{len(loaded.swarm.boxes)} box(es)"))

    live = loaded.swarm.model.load_mode == "live"
    head_path = (loaded.swarm.model.full_model_path if live
                 else loaded.swarm.model.head_path)

    # 2. model.head + 3. c8.sha ---------------------------------------------
    head_meta = None
    if live:
        report.add(DoctorCheck("model.head", PASS, str(head_path or "(live)"),
                               "live load — head synthesized at load time (no baked KVs)"))
        report.add(DoctorCheck("c8.sha", SKIP, str(config),
                               "live mode — swarm sha synthesized at load (no baked head hash)",
                               None))
    else:
        try:
            from ff.runner import _read_head_meta
            head_meta = _read_head_meta(str(head_path))
            report.add(DoctorCheck("model.head", PASS, str(head_path),
                                   f"split head, kind={head_meta.file_kind}, "
                                   f"n_layers={head_meta.n_layers}"))
        except Exception as e:  # noqa: BLE001
            report.add(DoctorCheck("model.head", FAIL, str(head_path),
                                   f"cannot read head KVs: {e}",
                                   "check model.head_path; re-run `ff split` if the head is stale"))
        if head_meta is not None:
            baked = head_meta.swarm_yaml_sha256_hex
            actual = hashlib.sha256(Path(str(config)).read_bytes()).hexdigest()
            if head_meta.artifact_contract == "ff-canonical-cut-v1":
                report.add(DoctorCheck(
                    "c8.sha", PASS, str(config),
                    "canonical head: baked swarm_yaml_sha256 is not applicable; "
                    "deployment binding is external"))
            elif baked is None:
                report.add(DoctorCheck("c8.sha", WARN, str(config),
                                       "head carries no baked swarm_yaml_sha256",
                                       "regenerate the head with `ff split` if a bind is expected"))
            elif baked == actual:
                report.add(DoctorCheck("c8.sha", PASS, str(config),
                                       f"head/swarm.yaml sha256 match ({actual[:12]})"))
            else:
                report.add(DoctorCheck(
                    "c8.sha", FAIL, str(config),
                    f"head sha256 {baked[:12]} != swarm.yaml sha256 {actual[:12]}",
                    "swarm.yaml changed since split; runtime plan validation WILL reject it — "
                    "rerun `ff split` (do not hand-edit the head)"))
        else:
            report.add(DoctorCheck("c8.sha", SKIP, str(config),
                                   "skipped (head KVs unreadable)", "resolve model.head first"))

    # 4. model.source --------------------------------------------------------
    if head_path and Path(str(head_path)).exists():
        report.add(DoctorCheck("model.source", PASS, str(head_path), "head/model artifact present"))
    else:
        report.add(DoctorCheck("model.source", FAIL, str(head_path),
                               f"model artifact missing: {head_path}",
                               "check model.head_path / model.full_model_path"))

    # 5. worker.describe -----------------------------------------------------
    responses: dict = {}
    describe_ok = True
    try:
        from ff.describe_svc import describe_boxes
        drep = describe_boxes(str(config), boxes=boxes,
                              describe_timeout_ms=describe_timeout_ms,
                              ready_wait_ms=ready_wait_ms)
        for b in drep.boxes:
            if b.ok:
                responses[b.node] = b.body
                report.add(DoctorCheck(f"worker.{b.box}", PASS, b.endpoint,
                                       f"described OK (node {b.node})"))
            else:
                describe_ok = False
                report.add(DoctorCheck(
                    f"worker.{b.box}", FAIL, b.endpoint,
                    f"describe failed: {b.error}",
                    f"start the receiver for node {b.node} "
                    f"(`ff worker --from-swarm {config} --as {b.node}`) and check the endpoint"))
    except Exception as e:  # noqa: BLE001
        describe_ok = False
        report.add(DoctorCheck("worker.describe", FAIL, str(config),
                               f"describe pass failed: {e}",
                               "verify worker endpoints in swarm.yaml"))

    # 6. plan.preflight (Builder validation — todo-2-35 L1: this is what old `ff verify` did) --
    if not describe_ok or not responses:
        report.add(DoctorCheck("plan.preflight", SKIP, str(config),
                               "skipped (not every worker described)",
                               "resolve the worker describe failures above"))
    else:
        try:
            from ff.builder import validate_session
            from ff.runner import _live_head_meta, _read_head_meta
            hm = (_live_head_meta(loaded, str(config), loaded.swarm.operational.prefill_local)
                  if live else _read_head_meta(str(head_path)))
            import yaml
            swarm_data = yaml.safe_load(Path(str(config)).read_text())
            validate_session(loaded, hm, responses, n_ubatch=n_ubatch,
                             prefill_local=loaded.swarm.operational.prefill_local,
                             swarm_path=str(config), swarm_data=swarm_data)
            report.add(DoctorCheck("plan.preflight", PASS, str(config),
                                   f"Builder validation passed — placement is admissible "
                                   f"(n_ubatch={n_ubatch})"))
        except Exception as e:  # noqa: BLE001
            report.add(DoctorCheck("plan.preflight", FAIL, str(config),
                                   f"Builder validation failed: {e}",
                                   "fix the placement/coverage/identity mismatch it names"))

    # 7. split.integrity (opt-in) -------------------------------------------
    if manifest or deep:
        man = manifest
        if man is None:
            report.add(DoctorCheck("split.integrity", SKIP, str(config),
                                   "--deep given but no --manifest PATH supplied",
                                   "pass `--manifest <manifest.yaml>` to hash the shard set"))
        else:
            try:
                from ff.split import verify_manifest
                res = verify_manifest(str(man))
                if res.ok:
                    report.add(DoctorCheck("split.integrity", PASS, str(man),
                                           f"{res.checked} shard file(s) match the manifest"))
                else:
                    report.add(DoctorCheck(
                        "split.integrity", FAIL, str(man),
                        f"{len(res.missing)} missing / {len(res.mismatches)} mismatched",
                        f"rerun `ff model verify-split --manifest {man}` for the per-file detail"))
            except Exception as e:  # noqa: BLE001
                report.add(DoctorCheck("split.integrity", FAIL, str(man),
                                       f"manifest check failed: {e}",
                                       "check the manifest path/format"))
    else:
        report.add(DoctorCheck("split.integrity", SKIP, str(config),
                               "not run (expensive; opt in with --manifest PATH or --deep)",
                               "run `ff model verify-split --manifest <manifest.yaml>` to verify shards"))

    return report


def render_report(report: DoctorReport, *, as_json: bool, stream=None) -> None:
    stream = stream if stream is not None else sys.stderr
    if as_json:
        import json
        counts = report.counts()
        out = {
            "doctor_schema_version": 1,
            "config": report.config,
            "overall": "fail" if report.failed else "pass",
            "counts": counts,
            "checks": [
                {"code": c.code, "status": c.status, "subject": c.subject,
                 "summary": c.summary, "remediation": c.remediation}
                for c in report.checks
            ],
        }
        json.dump(out, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    for c in report.checks:
        line = f"[{c.status:4s}] {c.code:20s} {c.summary}"
        print(line, file=stream)
        if c.status in (WARN, FAIL, SKIP) and c.remediation:
            print(f"       -> fix: {c.remediation}", file=stream)
    counts = report.counts()
    verdict = "FAIL" if report.failed else "OK"
    print(f"ff doctor: {verdict} — {counts[PASS]} pass, {counts[WARN]} warn, "
          f"{counts[FAIL]} fail, {counts[SKIP]} skip", file=stream)
