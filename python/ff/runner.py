"""`ff run` / `ff verify` composition (todo-11 / T10, hld D9).

`ff run`   : Builder validates -> launch ff-head -> MasterPlanner pushes plan + streams
             telemetry -> wait child, propagate exit. Every failure path terminates the
             child, closes sockets, and removes the session dir (run_session close-on-
             failure rider). `ff run` does NOT start workers (v0spec §4 manual bringup).
`ff verify`: the same Builder pipeline stopped after validate_session — no binary launch,
             no plan_push. Exit 0 / nonzero.

SI-003 (Ruling 2): the head KVs are read via ff.split.gguf_io.read_kvs (ghost-tolerant);
``manifest.content_id`` is NEVER opened or read.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml
import zmq

import ff_swarm
from ff_swarm import coresidency

from ff.builder import (
    BuilderConfig, BuilderValidationError, DescribeError, HeadMeta,
    describe_receiver, validate_session,
)
from ff.control_plane import MasterPlanner, MasterPlannerError
from ff.split.gguf_io import read_kvs
from ff.split.namespace import NamespaceError, detect_namespace


class RunError(Exception):
    """A fatal `ff run` / `ff verify` failure; ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        self.exit_code = exit_code
        super().__init__(message)


# todo-2-5 (SI-018/SI-019 head-half): live-load support. A live head has NO baked
# artifact-namespace KVs — the Builder's HeadMeta is SYNTHESIZED from the same normalization
# the head applies at load: file_kind from the effective prefill flag, swarm_yaml_sha256
# recomputed over the exact swarm file bytes (the same basis validate_session uses for the
# plan sha AND ff-head uses for its C8-side computation, so the F-a1 bind holds end-to-end,
# SI-017), n_layers from model.metadata. v0: mtp_layers=() — a live source carrying NextN
# blocks fails loudly at C7 (fail-closed; MTP live normalization is post-v0, SI-016).
_MODE_NAME = {0: "dense", 1: "decline", 2: "intercept"}   # ff.seam_wire MODE_* ints


def _swarm_sha256_hex(config: str) -> str:
    return hashlib.sha256(Path(config).read_bytes()).hexdigest()


def _live_head_meta(loaded, config: str, eff_prefill: bool) -> HeadMeta:
    return HeadMeta(
        file_kind="head_prefill_local" if eff_prefill else "head_ghost",
        swarm_yaml_sha256_hex=_swarm_sha256_hex(config),
        n_layers=loaded.swarm.model.metadata.n_layers,
        mtp_layers=())


def _live_placement_descriptor(modes) -> str:
    """BuiltPlan.modes [(block_idx, mode_int)] -> the ff-head --live-placement string
    "L:dense|decline|intercept,..." — derived from the SAME validated plan `ff run`
    pushes, so the head's live ghost synthesis and the plan cannot disagree."""
    return ",".join(f"{L}:{_MODE_NAME[mi]}" for L, mi in modes)


def _emit_plan_diagnostics(plan, *, prefix: str, stream=None) -> None:
    """SURFACE the Builder's footprint summary + EVERY BuiltPlan.warning (todo-2-3c load-
    bearing fix: BuiltPlan.warnings were populated but NEVER printed — a warning nobody sees
    is not a warning). Both `ff verify` and `ff run` call this. Advisory only: printing a
    warning never changes the exit code (a footprint summary must not block a valid plan).
    House style: diagnostics go to stderr (stdout carries TOK/FNV parity output)."""
    stream = stream if stream is not None else sys.stderr
    for bf in getattr(plan, "footprint_summary", ()):  # describe §200-209 per-Box summary line
        print(f"{prefix}: footprint summary — {bf.summary_line()}", file=stream, flush=True)
    for w in getattr(plan, "warnings", ()):
        print(f"{prefix}: WARNING — {w}", file=stream, flush=True)


def _read_head_meta(head_path: str) -> HeadMeta:
    try:
        kvs = read_kvs(head_path)
    except Exception as e:  # noqa: BLE001
        raise RunError(f"cannot read head file KVs from {head_path!r}: {e}") from e
    # Dual-read: prefer speedwagon.*, fall back to legacy frankenfence.*; a
    # mixed-namespace head is fatal (one-namespace-per-artifact, SI-056).
    # TODO(v0.2): retire the legacy frankenfence.* fallback read here once every
    # in-use head is re-cut on speedwagon.* keys (SI-056; D-337 (metadata namespace dual-read window)).
    try:
        FF = detect_namespace(kvs)
    except NamespaceError as e:
        raise RunError(f"head file {head_path!r}: {e}") from e
    file_kind = kvs.get(FF + "file_kind")
    if not file_kind:
        raise RunError(f"head file {head_path!r} has no {FF}file_kind (not an ff-split head?)")
    mtp = tuple(kvs.get(FF + "mtp_layers", ()) or ())
    return HeadMeta(
        file_kind=file_kind,
        artifact_contract=kvs.get(FF + "artifact_contract"),
        dense_head_id=kvs.get(FF + "dense_head_id"),
        expert_bank_id=kvs.get(FF + "expert_bank_id"),
        swarm_yaml_sha256_hex=kvs.get(FF + "swarm_yaml_sha256"),
        n_layers=kvs.get(FF + "n_layers"),
        mtp_layers=mtp)


def _canonical_mode_required(loaded, head_meta: HeadMeta) -> bool:
    """Select canonical mode from any canonical-side evidence, never one marker alone."""
    if any((head_meta.artifact_contract, head_meta.dense_head_id,
            head_meta.expert_bank_id)):
        return True
    if os.environ.get("FF_META_PACKAGE"):
        return True
    manifest_path = Path(loaded.swarm.model.shard_root) / "manifest.yaml"
    if not manifest_path.is_file():
        return False
    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        # A marker-free legacy head does not become canonical merely because an
        # unreadable file is named manifest.yaml. Canonical package/head evidence
        # above still forces the strict path and reports the malformed manifest.
        return False
    return isinstance(manifest, dict) and (
        manifest.get("manifest_version") == 3 or
        manifest.get("artifact_contract") == "ff-canonical-cut-v1" or
        "dense_head_id" in manifest or "expert_bank_id" in manifest)


def _validate_canonical_session_binding(loaded, head_meta: HeadMeta, config_path: str) -> None:
    """Bind a canonical head and resolved swarm paths to manifest-v3 objects."""
    if head_meta.artifact_contract != "ff-canonical-cut-v1":
        raise RunError(
            "canonical manifest/package requires head artifact_contract "
            "ff-canonical-cut-v1; head marker is missing or malformed")
    if not head_meta.dense_head_id or not head_meta.expert_bank_id:
        raise RunError(
            "canonical manifest/package requires dense_head_id and expert_bank_id "
            "on the deployed head")
    manifest_path = Path(loaded.swarm.model.shard_root) / "manifest.yaml"
    if os.environ.get("FF_LAB_SKIP_BANK_REHASH") == "1":
        # LAB-ONLY (H100 397B campaign; logged decision D-h100-1). Skip the redundant
        # per-invocation full-bank (~218 GB) re-hash. Correctness is preserved by:
        # (1) the worker prefaulted+validated the entire bank at startup; (2) the bank was
        # hashed once by `ff wip model create-meta-package`; (3) the cheap dense_head_id/
        # expert_bank_id + meta-package/head/swarm bindings below still run every call.
        # This removes a ~7 min/rep Python re-hash that thrashes disk against the resident
        # worker (234 GB prefault + 218 GB verify > 442 GB RAM). The ff-head C++ compute/
        # REOP wire that produces the measured tok/s is untouched; default behavior (env
        # unset) is unchanged.
        pass
    else:
        from ff.split import verify_manifest
        checked = verify_manifest(manifest_path)
        if not checked.ok or checked.artifact_class != "CANONICAL/INTEGRITY-ONLY":
            raise RunError(
                f"canonical session requires an integrity-verified manifest at {manifest_path}: "
                f"missing={checked.missing} mismatches={checked.mismatches}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dense_head_id") != head_meta.dense_head_id or \
            manifest.get("expert_bank_id") != head_meta.expert_bank_id:
        raise RunError("canonical head IDs do not match the resolved expert-bank manifest")
    package_path = os.environ.get("FF_META_PACKAGE")
    if not package_path:
        raise RunError("canonical session requires FF_META_PACKAGE environment variable")
    from ff.meta_package import validate_meta_package
    try:
        # The runner executes on the Head Box, where model.head_path is local, so
        # it owns the deployed-head byte check. Workers validate package/manifest/
        # shard bindings only and must not assume this remote path is accessible.
        validate_meta_package(
            package_path=package_path, manifest_path=manifest_path,
            config_path=config_path,
            head_path=loaded.swarm.model.head_path)
    except Exception as exc:
        raise RunError(f"canonical meta-package/head/manifest binding failed: {exc}") from exc


def build_plan(config: str, *, n_ubatch: int = 64, prefill_local: bool | None = None,
               ready_wait_ms: int = 120000, describe_timeout_ms: int = 2000,
               ctx: zmq.Context | None = None):
    """The full Builder pipeline: load swarm -> read head KVs -> describe every worker ->
    validate_session -> BuiltPlan. Raises RunError on any fatal (naming the check)."""
    config = str(config)
    try:
        loaded = ff_swarm.load_swarm(config)
    except ff_swarm.SwarmValidationError as e:
        raise RunError(f"swarm.yaml validation failed: {e}") from e
    swarm_data = yaml.safe_load(Path(config).read_text())

    eff_prefill = loaded.swarm.operational.prefill_local if prefill_local is None else prefill_local

    # todo-2-5 (SI-019 head-half): a live head has no baked KVs — synthesize HeadMeta from
    # the same normalization the head applies at load. Split mode is byte-for-byte prior.
    if loaded.swarm.model.load_mode == "live":
        head_meta = _live_head_meta(loaded, config, eff_prefill)
    else:
        head_meta = _read_head_meta(loaded.swarm.model.head_path)
    if _canonical_mode_required(loaded, head_meta):
        _validate_canonical_session_binding(loaded, head_meta, config)

    # describe every worker node (declaration order) at its management CONNECT endpoint.
    # Own a FRESH context (never the shared instance) so terminating it here does not
    # disturb the MasterPlanner's telemetry SUB context later in `ff run`.
    cfg = BuilderConfig(describe_timeout_ms=describe_timeout_ms, ready_wait_ms=ready_wait_ms)
    own_ctx = ctx is None
    ctx = ctx or zmq.Context()
    responses: dict = {}
    try:
        for box in loaded.swarm.boxes:
            for node in box.nodes:
                if node.role != "worker":
                    continue
                ep = node.transport.management.connect
                try:
                    res = describe_receiver(ep, cfg, identity=node.name, ctx=ctx)
                except DescribeError as e:
                    raise RunError(f"describe failed for worker {node.name!r} at {ep}: {e}") from e
                responses[node.name] = res.body
    finally:
        if own_ctx:
            ctx.term()

    try:
        return validate_session(
            loaded, head_meta, responses, n_ubatch=n_ubatch, prefill_local=eff_prefill,
            swarm_path=config, swarm_data=swarm_data)
    except (BuilderValidationError, ff_swarm.SwarmValidationError) as e:
        raise RunError(f"session validation failed: {e}") from e


def verify(config: str, *, n_ubatch: int = 64, prefill_local: bool | None = None,
           ready_wait_ms: int = 120000, **kw) -> int:
    """`ff verify`: Builder validation only. Never launches ff-head, never pushes."""
    plan = build_plan(config, n_ubatch=n_ubatch, prefill_local=prefill_local,
                      ready_wait_ms=ready_wait_ms, **kw)
    _emit_plan_diagnostics(plan, prefix="ff verify")
    return 0


def _load_swarm_or_raise(config: str):
    """load_swarm, but a SwarmValidationError becomes a clean RunError (todo-2-35: bad config
    must not escape `ff run`/`cli`/`chat`/`serve` as an uncaught traceback)."""
    try:
        return ff_swarm.load_swarm(config)
    except ff_swarm.SwarmValidationError as e:
        raise RunError(f"swarm.yaml validation failed: {e}") from e


def _find_ff_head(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("FF_HEAD_BIN")
    if env:
        return env
    repo = Path(__file__).resolve().parents[2]
    cand = repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "ff-head"
    if cand.exists():
        return str(cand)
    raise RunError("ff-head binary not found (pass --ff-head or set FF_HEAD_BIN)")


def _short_session_dir(explicit: str | None) -> Path:
    if explicit:
        d = Path(explicit)
        d.mkdir(parents=True, exist_ok=True)
        return d
    # SHORT path: ipc:// sun_path limit is ~107 bytes; keep the leaf tiny.
    return Path(tempfile.mkdtemp(prefix="ffh-", dir="/tmp"))


def run_one_shot(config: str, *, ff_head: str | None = None, n_ubatch: int = 64, steps: int = 4,
        prefill_local: bool | None = None, session_dir: str | None = None,
        ready_wait_ms: int = 120000, on_event=None, ack_timeout_ms: int = 10000,
        prompt_file: str | None = None, prompt_tokens: str | None = None,
        expect_prompt_tokens: int | None = None, n_predict: int | None = None,
        tokens_out: str | None = None, top5_out: str | None = None,
        ctx_size: int | None = None, n_batch: int | None = None,
        threads: int | None = None, threads_batch: int | None = None,
        events_out: str | None = None, intercept_timeout_ms: int | None = None,
        no_repack: bool = False, n_gpu_layers: int | None = None,
        n_cpu_moe: int | None = None,
        co_residency_policy: str = "auto",
        omp_wait_policy: str | None = None) -> int:
    """`ff run`: validate -> launch ff-head -> push plan + stream telemetry -> propagate
    exit. Cleans up the child + sockets + session dir on EVERY exit path.

    The T12 (D-H1) prompt/parity flags are ADDITIVE passthroughs to ff-head: when
    ``n_predict`` is set the head runs the real prompt-decode path (PREFILL prompt, then
    generate exactly ``n_predict`` tokens, writing D-014 (token-hash serialization) ``tokens_out``); otherwise the toy
    ``--steps`` path is untouched.

    T12 D-083 (events-out telemetry persistence): ``events_out`` appends every decoded FFSW
    ``telemetry_event`` as one JSON line (dataclass fields verbatim; ``expert_ids`` as a
    list) — the persistence the D-H4 fan-out join and the §2.2 per-intercept RTT evidence
    need. Additive: composes with (never replaces) ``on_event``; telemetry stays
    lossy-by-design (seq accounting is the completeness witness)."""
    head_bin = _find_ff_head(ff_head)
    loaded = _load_swarm_or_raise(config)
    # todo-2-5 (SI-018): in live mode the head input IS the stock source; the offline
    # head artifact is not consulted (and need not exist).
    live = loaded.swarm.model.load_mode == "live"
    head_path = loaded.swarm.model.full_model_path if live else loaded.swarm.model.head_path

    plan = build_plan(config, n_ubatch=n_ubatch, prefill_local=prefill_local,
                      ready_wait_ms=ready_wait_ms)
    # SURFACE the footprint summary + warnings BEFORE launch (todo-2-3c) — visible in the
    # run_gate transcript alongside the plan-accepted line; never blocks the launch.
    _emit_plan_diagnostics(plan, prefix="ff run")

    sess = _short_session_dir(session_dir)
    # todo-2-25 issue (2-22 review-2 flake): emit the session-dir path. Operator-useful (where the
    # ps/tel sockets live) AND it lets the shutdown-hygiene test scope its leak check to THIS run's
    # own dir instead of diffing global /tmp/ffh-* — which false-failed when a concurrent lane's
    # live session dir landed inside the before/after snapshot window. Stable "ff run: session dir"
    # prefix (parsed by test_5_1_2_clean_shutdown_hygiene); additive, never changes the exit code.
    print(f"ff run: session dir {sess}", flush=True)
    ps_ep = f"ipc://{sess}/ps.sock"
    tel_ep = f"ipc://{sess}/tel.sock"

    child = None
    mp = None
    ev_fh = None
    mp_ctx = zmq.Context()
    try:
        cmd = [head_bin, "--head", head_path, "--plan-sync-socket", ps_ep,
               "--telemetry-socket", tel_ep, "--n-ubatch", str(n_ubatch), "--steps", str(steps)]
        if prefill_local or (prefill_local is None and loaded.swarm.operational.prefill_local):
            cmd.append("--prefill-local")
        # todo-2-5 (D-165 (live-load override)/SI-017): live mode — arm the head's load-time ghost synthesis.
        # --source-swarm carries the swarm whose BYTES ff-head sha256's into ModelFacts
        # (the C8 bind vs the plan sha — same file, same basis, F-a1 preserved end-to-end).
        # --live-placement is derived from the SAME validated plan pushed below, so the
        # head's ghost set and the plan cannot disagree (OQ-2 descriptor pre-step).
        if live:
            cmd += ["--live", "--source-swarm", str(config),
                    "--live-placement", _live_placement_descriptor(plan.modes)]
        # T12 (D-H1) prompt/parity passthrough — append only what was supplied.
        for flag, val in (
            ("--prompt-file", prompt_file), ("--prompt-tokens", prompt_tokens),
            ("--expect-prompt-tokens", expect_prompt_tokens), ("--n-predict", n_predict),
            ("--tokens-out", tokens_out), ("--top5-out", top5_out),
            ("--ctx-size", ctx_size), ("--n-batch", n_batch),
            ("--threads", threads), ("--threads-batch", threads_batch),
            ("--intercept-timeout-ms", intercept_timeout_ms),
            # qwen397b-campaign (D-253 (head dense GPU offload)): additive — appended only
            # when supplied, so an unset run's ff-head argv is byte-identical.
            ("--n-gpu-layers", n_gpu_layers),
            # 2-31 matching-smoke (D-263 (declined-experts CPU override)): additive — appended only when supplied (declined
            # layers' experts native-on-CPU); an unset run's ff-head argv is byte-identical.
            ("--n-cpu-moe", n_cpu_moe),
        ):
            if val is not None:
                cmd += [flag, str(val)]
        # todo-2-21 (H-1, D-153 (ff run passthrough)): additive boolean passthrough — repack-parity load. Appended
        # ONLY when set, so an unset run's ff-head cmd is byte-identical to the prior binary
        # (deployed repack-ON default preserved, D-103 (byte-exact finding)). Mirrors ff-head's own D-149 (repack toggle) default.
        if no_repack:
            cmd.append("--no-repack")

        # todo-2-11 (D-a/D-c/D-f): cooperative co-residency pinning of the HEAD CHILD only.
        # The `ff run` control-plane process (plan-sync + telemetry threads) stays UNPINNED;
        # we wrap the ff-head argv with a `taskset -c` prefix (the T21-stamped mechanism,
        # inspectable in ps) and inject --threads/--threads-batch ONLY when the caller did not.
        # off / remote / guard-failed ⇒ byte-identical legacy argv (never-constrain-remote).
        child_env = None
        try:
            head_pin = coresidency.plan_pin(
                loaded, coresidency.detect_coresidency(loaded).head_node, co_residency_policy)
        except Exception as e:  # noqa: BLE001 — a pinning hiccup must never fail the launch
            head_pin = coresidency._no_pin("head", co_residency_policy, f"pin error: {e}")
        if head_pin.should_pin:
            # Asymmetry note (vs the worker D-179 (worker thread count) cap): the head child has NO baked thread count
            # to cap — ff-head defaults to all cores. We only INJECT --threads=|headset| when the
            # caller passed none, so the head is never over-subscribed on the default path; an
            # explicit --threads the operator passed is honored verbatim (never silently reduced).
            if threads is None:
                cmd += ["--threads", str(head_pin.threads)]
            if threads_batch is None:
                cmd += ["--threads-batch", str(head_pin.threads)]
            cmd = ["taskset", "-c", coresidency.format_core_list(head_pin.cores)] + cmd
            child_env = dict(os.environ)
            child_env["OMP_NUM_THREADS"] = str(head_pin.threads)     # child-only (no os.environ mutation)
            if omp_wait_policy:
                child_env["OMP_WAIT_POLICY"] = omp_wait_policy
        print(f"ff run: {head_pin.transcript}", flush=True)

        child = subprocess.Popen(cmd, env=child_env)  # inherits stdout (TOK/FNV) + stderr (diagnostics)

        # A dedicated context (build_plan may have term()'d the shared instance). A 600 ms
        # settle guarantees the SUB subscription propagates to ff-head's PUB before the plan
        # round-trip (which, with warm workers, is too fast to be the settling window wire §4
        # assumes model-load-in-progress provides).
        mp = MasterPlanner(plan, ps_ep, tel_ep, ack_timeout_ms=ack_timeout_ms, ctx=mp_ctx)
        base_on_event = on_event or (lambda ev: None)
        if events_out is not None:
            ev_fh = open(events_out, "w", encoding="utf-8")  # noqa: SIM115 — closed in finally

            def _on_event(ev, _base=base_on_event, _fh=ev_fh):
                d = dataclasses.asdict(ev)
                d["expert_ids"] = list(d.get("expert_ids") or ())
                _fh.write(json.dumps(d, sort_keys=True) + "\n")
                _fh.flush()
                _base(ev)
        else:
            _on_event = base_on_event

        # T13 rider 1 (G2/G5 persisted clean-start transcript): print the plan
        # ACCEPTED/PROVISIONED line the instant the ack lands (control-phase handshake made
        # visible on stdout, captured by run_gate into logs/<prompt>.out; lesson-24).
        def _on_plan_ack(ack):
            print(f"ff run: plan ACCEPTED (ack_status={ack.status} "
                  f"plan_epoch={ack.plan_epoch}) — PROVISIONED", flush=True)

        report = mp.run_session(
            on_event=_on_event,
            stop_when=lambda: child.poll() is not None,
            settle_ms=600,
            on_plan_ack=_on_plan_ack)

        rc = child.wait(timeout=120)
        if rc != 0:
            raise RunError(f"ff-head exited nonzero ({rc})", exit_code=1 if rc > 0 else 2)
        # T13 rider 1: hello_seen (telemetry PUB handshake) rides the session-complete line.
        print(f"ff run: session complete — {len(report.events)} telemetry events, "
              f"{report.dropped_count} dropped, {len(report.seq_gaps)} seq gaps, "
              f"hello_seen={report.hello_seen}",
              flush=True)
        return 0
    except MasterPlannerError as e:
        raise RunError(f"plan-sync failed: {e}") from e
    finally:
        # close-on-failure rider: terminate the child + close sockets + remove the session dir.
        if ev_fh is not None:
            ev_fh.close()
        if mp is not None:
            mp.close()
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        if session_dir is None:
            shutil.rmtree(sess, ignore_errors=True)
        mp_ctx.term()


# todo-2-35 (L9 / Decision 12): the one-shot ff-head harness is an INTERNAL service — the CLI
# entry point is `ff wip run-oneshot`; `ff run` is the interactive launcher front door. The public
# service name is `run_one_shot`. `ff.runner.run` is a back-compat alias kept per the 12-month
# stable-surface deprecation window (Decision 12 / Directive 11); new code MUST call
# `run_one_shot`. The alias is an identity binding (existing callers + tests rely on
# `runner.run is runner.run_one_shot`); after the deprecation window it is eligible for deliberate
# deletion. Only explicitly documented Python APIs are stable.
run = run_one_shot  # DEPRECATED alias of run_one_shot (Decision 12); prefer run_one_shot


# ---------------------------------------------------------------------------
# `ff run --interactive` — the STEP-1 interactive chat driver (todo-2-32; D-277 (ff run naming), D-279 (server frontend)).
#
# Same self-provisioning session as `ff run`, but the head child is the seam-enabled
# INTERACTIVE frontend `_ff_llama-cli` (not the one-shot ff-head oracle). The wrapper's
# job per the naming ruling: PROVISION (Builder validation = the prereqs gate; a missing
# worker fails HERE with a clean ff-side "prerequisites not met" diagnostic and the binary
# is NEVER launched) then launch `_ff_llama-cli` on the TTY and push the plan once.
#
# The frontend reads its provisioning config from FF_* env (provision::config_from_env),
# so no upstream arg.cpp edit is needed — the wrapper sets the envs. The child binds the
# plan-sync REP + telemetry PUB at startup, loads the model, and BLOCKS in its post-load
# provisioning hook until we push the plan; ack-after-PROVISIONED (D5) means push_plan()
# returns only once the seam is live, so the chat prompt appears exactly when the
# distributed experts are online. One-push v0: the plan is pushed ONCE; the interactive
# loop then runs for as many turns as the user likes on that single provisioned session
# (the session-lifecycle note in the todo — a long-lived child on a one-push handshake).
# ---------------------------------------------------------------------------
def _find_ff_cli(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("FF_CLI_BIN")
    if env:
        return env
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "_ff_llama-cli",
        repo / "cpp" / "ff_llama.cpp" / "build-cuda" / "bin" / "_ff_llama-cli",
        repo / "cpp" / "ff_llama.cpp" / "build-cpu-v2" / "bin" / "_ff_llama-cli",
    ):
        if cand.exists():
            return str(cand)
    raise RunError("_ff_llama-cli binary not found (pass --ff-cli or set FF_CLI_BIN)")


def run_interactive(config: str, *, ff_cli: str | None = None,
                    session_dir: str | None = None, prefill_local: bool | None = None,
                    ready_wait_ms: int = 180000, ack_timeout_ms: int = 180000,
                    n_gpu_layers: int | None = None, n_cpu_moe: int | None = None,
                    ctx_size: int | None = None, intercept_timeout_ms: int | None = None,
                    prompt: str | None = None, system_prompt: str | None = None,
                    greedy: bool = False, extra_cli_args: list[str] | None = None,
                    cmd_name: str = "ff cli") -> int:
    """`ff cli`: Builder validation (prereqs gate) -> launch `_ff_llama-cli` on the TTY with
    FF_* provisioning env -> push the plan once (blocks until PROVISIONED) -> drain telemetry
    until the user exits the chat. Returns the child's exit code.

    ``cmd_name`` labels the diagnostics/prereqs lines (todo-2-35: was hard-coded "ff run",
    which leaked into `ff cli` output — the caller now passes its own verb name)."""
    cli_bin = _find_ff_cli(ff_cli)
    loaded = _load_swarm_or_raise(config)
    live = loaded.swarm.model.load_mode == "live"
    head_path = loaded.swarm.model.full_model_path if live else loaded.swarm.model.head_path

    # ---- PREREQS GATE (the naming ruling): Builder validation describes every worker.
    # A down/unreachable receiver fails HERE, with OUR name, BEFORE any binary launch, so
    # llama.cpp never wears a raw crash for a missing swarm.
    try:
        plan = build_plan(config, n_ubatch=64, prefill_local=prefill_local,
                          ready_wait_ms=ready_wait_ms)
    except RunError as e:
        print(f"{cmd_name}: prerequisites not met: {e}", file=sys.stderr)
        print(f"{cmd_name}: start the ff-worker receivers declared in {config} "
              f"(one per worker box) and retry.", file=sys.stderr)
        return 3
    _emit_plan_diagnostics(plan, prefix=cmd_name)

    sess = _short_session_dir(session_dir)
    print(f"{cmd_name}: session dir {sess}", flush=True)
    ps_ep = f"ipc://{sess}/ps.sock"
    tel_ep = f"ipc://{sess}/tel.sock"

    # FF_* env → the frontend's provisioning hook (provision::config_from_env). The child
    # needs no new argv; the wrapper owns provisioning config end-to-end.
    env = dict(os.environ)
    env["FF_PLAN_SYNC_SOCKET"] = ps_ep
    env["FF_TELEMETRY_SOCKET"] = tel_ep
    # generous plan-wait window: the child arms its REP, loads the (cold, large) head, THEN
    # waits for the plan we push — the wait is bounded from the child's post-load point, so
    # this must cover any residual settle, not the whole load.
    env["FF_PLAN_WAIT_TIMEOUT_MS"] = str(ack_timeout_ms)
    if intercept_timeout_ms is not None:
        env["FF_INTERCEPT_TIMEOUT_MS"] = str(intercept_timeout_ms)
    if prefill_local or (prefill_local is None and loaded.swarm.operational.prefill_local):
        env["FF_PREFILL_LOCAL"] = "1"
    if live:
        env["FF_LIVE"] = "1"
        env["FF_SOURCE_SWARM"] = str(config)
        env["FF_LIVE_PLACEMENT"] = _live_placement_descriptor(plan.modes)

    # _ff_llama-cli argv: conversation (single-slot; n_parallel=1 + warmup off are forced in
    # the C++ hook), the head as the model, standard llama-cli knobs.
    cmd = [cli_bin, "--model", head_path, "-cnv"]
    if ctx_size is not None:
        cmd += ["-c", str(ctx_size)]
    if n_gpu_layers is not None:
        cmd += ["-ngl", str(n_gpu_layers)]
    # todo-2-35: honor --n-cpu-moe in the terminal frontend (was accepted but silently dropped).
    # Mirrors llama.cpp -ncmoe: keep the first N layers' routed-expert tensors on CPU.
    if n_cpu_moe is not None:
        cmd += ["--n-cpu-moe", str(n_cpu_moe)]
    if system_prompt:
        cmd += ["-sys", system_prompt]
    if greedy:
        # byte-exact spot-check leg: deterministic argmax (temp 0), matching ff-head's
        # first-max-wins greedy so an interactive exchange's tokens equal a one-shot run.
        cmd += ["--temp", "0", "--top-k", "1", "--seed", "0"]
    if prompt:
        cmd += ["-p", prompt]
    if extra_cli_args:
        cmd += list(extra_cli_args)

    mp_ctx = zmq.Context()
    mp = MasterPlanner(plan, ps_ep, tel_ep, ack_timeout_ms=ack_timeout_ms, ctx=mp_ctx)
    child = None
    pusher_state: dict = {}
    try:
        # Child inherits our stdin/stdout/stderr — the human's real chat window.
        child = subprocess.Popen(cmd, env=env)

        def _pusher():
            try:
                time.sleep(0.6)   # SUB slow-joiner settle (wire §4) before the round-trip
                ack = mp.push_plan()   # blocks until the child PROVISIONS (ack-after-provision, D5)
                pusher_state["acked"] = True
                print(f"\n{cmd_name}: plan ACCEPTED — seam provisioned; the routed experts are "
                      "live across the swarm. Chat away (/exit to quit).\n", flush=True)
                # best-effort lossy telemetry drain for the life of the chat
                mp.pump_telemetry(on_event=lambda ev: None,
                                  stop_when=lambda: child.poll() is not None)
            except Exception as e:   # noqa: BLE001 — surface, never crash the chat
                pusher_state["error"] = e

        pusher = threading.Thread(target=_pusher, daemon=True)
        pusher.start()

        rc = child.wait()   # the interactive session owns the terminal until the user exits
        pusher.join(timeout=5)
        if pusher_state.get("error") is not None and not pusher_state.get("acked"):
            # provisioning never completed — the child already printed its ff-side error.
            print(f"{cmd_name}: plan-sync failed: {pusher_state['error']}", file=sys.stderr)
            return rc or 1
        return rc
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        mp.close()
        if session_dir is None:
            shutil.rmtree(sess, ignore_errors=True)
        mp_ctx.term()


# ---------------------------------------------------------------------------
# `ff chat` / `ff serve` — the STEP-2 SERVER frontend driver (todo-2-32, D-278 (reusable ff_provision unit)).
#
# The server analog of run_interactive: the same reusable ff_provision session, but the head
# child is the seam-enabled `_ff_llama-server` (NEVER a bare llama-server — namespace hygiene).
# The wrapper PROVISIONS (Builder validation = prereqs gate; a missing worker fails HERE under
# OUR name with a clean "prerequisites not met" diagnostic and exit 3, binary NEVER launched),
# launches `_ff_llama-server` on the chosen port, and pushes the plan once (blocks until
# PROVISIONED so the chat endpoint is live exactly when the distributed experts are online).
#
#   ff chat  → --path <speedwagon webui>  → branded browser chat on :8985 (web UI + /v1 both
#              on that port; the Speedwagon index.html POSTs to the same origin's /v1)
#   ff serve → headless (--no-webui)       → OpenAI-compatible /v1 API on :8967
#
# One-push v0: the plan is pushed ONCE; the long-lived server then serves for as many requests
# as arrive on that single provisioned session. The C++ frontend forces single-slot
# (n_parallel=1) + warmup off (F1) and tears the seam down cleanly on shutdown (F2).
# ---------------------------------------------------------------------------
_SPEEDWAGON_WEBUI = str(Path(__file__).resolve().parent / "webui")


def _find_ff_server(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("FF_SERVER_BIN")
    if env:
        return env
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "_ff_llama-server",
        repo / "cpp" / "ff_llama.cpp" / "build-cuda" / "bin" / "_ff_llama-server",
        repo / "cpp" / "ff_llama.cpp" / "build-cpu-v2" / "bin" / "_ff_llama-server",
    ):
        if cand.exists():
            return str(cand)
    raise RunError("_ff_llama-server binary not found (pass --ff-server or set FF_SERVER_BIN)")


def run_server(config: str, *, ff_server: str | None = None, port: int = 8985,
               webui: bool = True, webui_path: str | None = None,
               cmd_name: str = "ff chat", session_dir: str | None = None,
               prefill_local: bool | None = None, ready_wait_ms: int = 180000,
               ack_timeout_ms: int = 180000, n_gpu_layers: int | None = None,
               n_cpu_moe: int | None = None, ctx_size: int | None = None,
               intercept_timeout_ms: int | None = None, host: str | None = None,
               extra_server_args: list[str] | None = None) -> int:
    """`ff chat` / `ff serve`: Builder validation (prereqs gate) -> launch `_ff_llama-server`
    with FF_* provisioning env on `port` -> push the plan once (blocks until PROVISIONED) ->
    serve until the operator stops it (Ctrl-C). Returns the child's exit code.

    `webui`: when True and no explicit `webui_path`, serve the branded Speedwagon chat UI
    (`ff chat`); when False, run headless with the UI disabled (`ff serve` = /v1 API only)."""
    server_bin = _find_ff_server(ff_server)
    loaded = _load_swarm_or_raise(config)
    live = loaded.swarm.model.load_mode == "live"
    head_path = loaded.swarm.model.full_model_path if live else loaded.swarm.model.head_path

    # ---- PREREQS GATE (naming ruling): a down/unreachable receiver fails HERE, under OUR
    # command name, BEFORE any binary launch (exit 3) — llama.cpp never wears a raw crash.
    try:
        plan = build_plan(config, n_ubatch=64, prefill_local=prefill_local,
                          ready_wait_ms=ready_wait_ms)
    except RunError as e:
        print(f"{cmd_name}: prerequisites not met: {e}", file=sys.stderr)
        print(f"{cmd_name}: start the ff-worker receivers declared in {config} "
              f"(one per worker box) and retry.", file=sys.stderr)
        return 3
    _emit_plan_diagnostics(plan, prefix=cmd_name)

    sess = _short_session_dir(session_dir)
    print(f"{cmd_name}: session dir {sess}", flush=True)
    ps_ep = f"ipc://{sess}/ps.sock"
    tel_ep = f"ipc://{sess}/tel.sock"

    env = dict(os.environ)
    env["FF_PLAN_SYNC_SOCKET"] = ps_ep
    env["FF_TELEMETRY_SOCKET"] = tel_ep
    env["FF_PLAN_WAIT_TIMEOUT_MS"] = str(ack_timeout_ms)
    if intercept_timeout_ms is not None:
        env["FF_INTERCEPT_TIMEOUT_MS"] = str(intercept_timeout_ms)
    if prefill_local or (prefill_local is None and loaded.swarm.operational.prefill_local):
        env["FF_PREFILL_LOCAL"] = "1"
    if live:
        env["FF_LIVE"] = "1"
        env["FF_SOURCE_SWARM"] = str(config)
        env["FF_LIVE_PLACEMENT"] = _live_placement_descriptor(plan.modes)

    cmd = [server_bin, "--model", head_path, "--port", str(port)]
    if host is not None:
        cmd += ["--host", host]
    if ctx_size is not None:
        cmd += ["-c", str(ctx_size)]
    if n_gpu_layers is not None:
        cmd += ["-ngl", str(n_gpu_layers)]
    # todo-2-35: honor --n-cpu-moe in the server frontend (was accepted but silently dropped).
    if n_cpu_moe is not None:
        cmd += ["--n-cpu-moe", str(n_cpu_moe)]
    if webui:
        wp = webui_path or _SPEEDWAGON_WEBUI
        cmd += ["--path", wp]            # branded Speedwagon chat UI (served at "/")
    else:
        cmd += ["--no-webui"]            # headless: /v1 API only
    if extra_server_args:
        cmd += list(extra_server_args)

    mp_ctx = zmq.Context()
    mp = MasterPlanner(plan, ps_ep, tel_ep, ack_timeout_ms=ack_timeout_ms, ctx=mp_ctx)
    child = None
    pusher_state: dict = {}
    try:
        child = subprocess.Popen(cmd, env=env)   # inherits stdout/stderr (server logs)

        def _pusher():
            try:
                time.sleep(0.6)   # SUB slow-joiner settle (wire §4) before the round-trip
                mp.push_plan()    # blocks until the child PROVISIONS (ack-after-provision, D5)
                pusher_state["acked"] = True
                url = f"http://localhost:{port}"
                if webui:
                    print(f"\n{cmd_name}: plan ACCEPTED — seam provisioned; routed experts live "
                          f"across the swarm.\n{cmd_name}: Speedwagon chat -> {url}  "
                          f"(OpenAI /v1 API on the same port). Ctrl-C to stop.\n", flush=True)
                else:
                    print(f"\n{cmd_name}: plan ACCEPTED — seam provisioned; routed experts live "
                          f"across the swarm.\n{cmd_name}: OpenAI /v1 API -> {url}/v1  "
                          f"Ctrl-C to stop.\n", flush=True)
                mp.pump_telemetry(on_event=lambda ev: None,
                                  stop_when=lambda: child.poll() is not None)
            except Exception as e:   # noqa: BLE001 — surface, never crash the server
                pusher_state["error"] = e

        pusher = threading.Thread(target=_pusher, daemon=True)
        pusher.start()

        rc = child.wait()   # long-lived; runs until the operator stops it
        pusher.join(timeout=5)
        if pusher_state.get("error") is not None and not pusher_state.get("acked"):
            print(f"{cmd_name}: plan-sync failed: {pusher_state['error']}", file=sys.stderr)
            return rc or 1
        return rc
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        mp.close()
        if session_dir is None:
            shutil.rmtree(sess, ignore_errors=True)
        mp_ctx.term()
