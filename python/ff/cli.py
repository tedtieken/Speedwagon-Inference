"""`ff` console-script entry point — the family command tree (todo-2-35).

The stable surface is organized into FAMILIES (2-35-call-sheet-notes.md FINAL AUTHORITATIVE
COMMAND TREE), not flat verbs:

  ff / ff run / ff run tui / ff run ff   → the interactive launcher (TUI)
  ff run cli | chat | serve              → direct frontends
  ff model inspect | split | verify-split
  ff yaml [| scaffold | validate]
  ff worker                              → top-level (start/diagnose an Expert Box)
  ff swarm discover | describe
  ff help | ff --help | ff help <topic>

Unstable / internal-only commands live under `ff wip`:
  ff wip help | run-oneshot | doctor | compare-tokens | model create-meta-package

Handlers stay thin: parse flags -> call the ff.* library API -> map the domain error's exit code.
cli.py knows nothing of TUI internals (the launcher lives behind `ff.launcher.launch`) or wire
framing (describe/doctor reuse ff.builder / ff.describe_svc).

Exit-code map (uniform contract):
  0  success
  1  generic/runtime/domain failure; argument/unknown-option errors (via _FFArgumentParser)
  2  top-level: no verb given (help printed)
  3  prerequisites not met (workers unreachable / builder gate); source-side failure
  3/4/5/6  ff model split's existing source/alignment/write/overwrite branches (preserved verbatim)

Namespace hygiene: run cli/chat/serve resolve only `_ff_llama-cli` / `_ff_llama-server`.
"""

from __future__ import annotations

import argparse
import sys

from ff import cli_help


class _FFArgumentParser(argparse.ArgumentParser):
    """argparse parser whose ARGUMENT errors exit 1, not argparse's default 2 (ff-split v0v9
    §"Exit codes"). Only `error()` is overridden — `--help` still exits 0 via the unchanged
    `exit()`. `allow_abbrev=False` so a mistyped long option is rejected, never silently matched
    to a prefix. Subparsers inherit this class (add_subparsers defaults parser_class to type(self))."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _prefill(args):
    if getattr(args, "prefill_local", False):
        return True
    if getattr(args, "no_prefill_local", False):
        return False
    return None


# =============================================================================== handlers
# --------------------------------------------------------------------------- run (launcher)
def _handle_run(args) -> int:
    # `ff run` (and bare `ff` / `ff run tui` / `ff run ff`) = the interactive FRONT DOOR. It
    # dispatches into the launcher boundary (`ff.launcher.launch`); the launcher UI is delivered
    # by todo-2-37. The one-shot ff-head harness is NOT reachable here anymore — it lives at
    # `ff wip run-oneshot` (CS-1: do not preserve hidden one-shot intent dispatch under stable run).
    from ff.launcher import LauncherError, launch
    try:
        return launch(config=args.config)
    except LauncherError as exc:
        print(f"ff run: {exc}", file=sys.stderr)
        return exc.exit_code


def _handle_run_oneshot(args) -> int:
    # `ff wip run-oneshot`: the laboratory/evidence one-shot ff-head harness
    # (internal service `ff.runner.run_one_shot`). Drives the oracle/gate/evidence pipeline.
    from ff.runner import RunError, run_one_shot
    try:
        return run_one_shot(
            args.config, ff_head=args.ff_head, n_ubatch=args.n_ubatch,
            steps=args.steps if args.steps is not None else 4, prefill_local=_prefill(args),
            session_dir=args.session_dir, ready_wait_ms=args.ready_wait_ms,
            ack_timeout_ms=args.ack_timeout_ms if args.ack_timeout_ms is not None else 10000,
            prompt_file=args.prompt_file, prompt_tokens=args.prompt_tokens,
            expect_prompt_tokens=args.expect_prompt_tokens, n_predict=args.n_predict,
            tokens_out=args.tokens_out, top5_out=args.top5_out,
            ctx_size=args.ctx_size, n_batch=args.n_batch,
            threads=args.threads, threads_batch=args.threads_batch,
            events_out=args.events_out,
            intercept_timeout_ms=(args.intercept_timeout_ms
                                  if args.intercept_timeout_ms is not None else 5000),
            no_repack=args.no_repack, n_gpu_layers=args.n_gpu_layers, n_cpu_moe=args.n_cpu_moe,
            co_residency_policy=(args.co_residency_policy
                                 if args.co_residency_policy is not None else "auto"),
            omp_wait_policy=args.omp_wait_policy)
    except RunError as exc:
        print(f"ff wip run-oneshot: {exc}", file=sys.stderr)
        return exc.exit_code


def _handle_cli(args) -> int:
    # `ff run cli`: the interactive terminal REPL — the seam-provisioned `_ff_llama-cli`.
    from ff.runner import RunError, run_interactive
    try:
        return run_interactive(
            args.config, ff_cli=args.ff_cli, session_dir=args.session_dir,
            prefill_local=_prefill(args), ready_wait_ms=args.ready_wait_ms,
            ack_timeout_ms=args.ack_timeout_ms, n_gpu_layers=args.n_gpu_layers,
            n_cpu_moe=args.n_cpu_moe, ctx_size=args.ctx_size,
            intercept_timeout_ms=args.intercept_timeout_ms,
            prompt=args.prompt, system_prompt=args.system_prompt, greedy=args.greedy,
            cmd_name="ff run cli")
    except RunError as exc:
        print(f"ff run cli: {exc}", file=sys.stderr)
        return exc.exit_code


def _handle_chat(args) -> int:
    # `ff run chat`: the branded Speedwagon browser chat on :8985 (web UI + /v1).
    from ff.runner import RunError, run_server
    try:
        return run_server(
            args.config, ff_server=args.ff_server, port=args.port, webui=True,
            webui_path=args.webui_path, cmd_name="ff run chat", session_dir=args.session_dir,
            prefill_local=_prefill(args), ready_wait_ms=args.ready_wait_ms,
            ack_timeout_ms=args.ack_timeout_ms, n_gpu_layers=args.n_gpu_layers,
            n_cpu_moe=args.n_cpu_moe, ctx_size=args.ctx_size, host=args.host,
            intercept_timeout_ms=args.intercept_timeout_ms)
    except RunError as exc:
        print(f"ff run chat: {exc}", file=sys.stderr)
        return exc.exit_code


def _handle_serve(args) -> int:
    # `ff run serve`: headless OpenAI-compatible /v1 API on :8967 (UI disabled).
    from ff.runner import RunError, run_server
    try:
        return run_server(
            args.config, ff_server=args.ff_server, port=args.port, webui=False,
            cmd_name="ff run serve", session_dir=args.session_dir,
            prefill_local=_prefill(args), ready_wait_ms=args.ready_wait_ms,
            ack_timeout_ms=args.ack_timeout_ms, n_gpu_layers=args.n_gpu_layers,
            n_cpu_moe=args.n_cpu_moe, ctx_size=args.ctx_size, host=args.host,
            intercept_timeout_ms=args.intercept_timeout_ms)
    except RunError as exc:
        print(f"ff run serve: {exc}", file=sys.stderr)
        return exc.exit_code


def _handle_compare_tokens(args) -> int:
    # `ff wip compare-tokens`: the byte-exact token-directory comparator (formerly `ff verify`).
    # Compares operator-supplied reference vs run token dirs; B2 false-green fixed in ff.verify.
    from ff.verify import VerifyError, render_report, verify_oracle
    try:
        report = verify_oracle(args.config, reference_dir=args.reference_dir,
                               run_dir=args.run_dir, prompts=args.prompts)
    except VerifyError as exc:
        print(f"ff wip compare-tokens: {exc}", file=sys.stderr)
        return exc.exit_code
    render_report(report, as_json=args.json)
    return 0 if report.ok else 1


def _handle_split(args) -> int:
    from ff.split import FFSplitError, split
    retired = []
    if args.config is not None:
        retired.append("--config")
    if args.swarm is not None:
        retired.append("--swarm")
    if args.head_out is not None:
        retired.append("--head-out")
    if args.prefill_local:
        retired.append("--prefill-local")
    if args.no_prefill_local:
        retired.append("--no-prefill-local")
    if retired:
        print("ff model split: canonical split rejects topology/full-head options "
              f"{', '.join(retired)}; use only --source and --out, then create a "
              "deployment meta-package separately", file=sys.stderr)
        return 1
    if args.source is None or args.out is None:
        print("ff model split: --source and --out are required", file=sys.stderr)
        return 1
    try:
        result = split(
            source=args.source, out_dir=args.out, force=args.force,
            dry_run=args.dry_run, checksum_manifest=args.checksum_manifest,
            verbose=args.verbose, evict_consumed_parts=args.evict_consumed_parts)
    except FFSplitError as exc:
        print(f"ff model split: {exc.message}", file=sys.stderr)
        return exc.exit_code
    if result.dry_run:
        print("ff model split: --dry-run OK (nothing written)", file=sys.stderr)
    elif args.verbose:
        print(f"ff model split: wrote {result.head_path} + {len(result.shard_paths)} shards "
              f"+ {result.manifest_path}", file=sys.stderr)
    return 0


def _handle_verify_split(args) -> int:
    from ff.split import FFSplitError, verify_manifest
    try:
        result = verify_manifest(args.manifest, source=args.source)
    except FFSplitError as exc:
        print(f"ff model verify-split: {exc.message}", file=sys.stderr)
        return exc.exit_code
    if args.json:
        import json
        json.dump({
            "ok": result.ok, "artifact_class": result.artifact_class,
            "verification_level": result.verification_level,
            "source_complete": result.source_complete,
            "checked": result.checked,
            "missing": list(result.missing),
            "mismatches": [[p, r] for p, r in result.mismatches],
            "skipped": [[w, r] for w, r in result.skipped],
        }, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0 if result.ok else 1
    for path in result.missing:
        print(f"ff model verify-split: MISSING {path}", file=sys.stderr)
    for path, reason in result.mismatches:
        print(f"ff model verify-split: MISMATCH {path}: {reason}", file=sys.stderr)
    for what, reason in result.skipped:
        print(f"ff model verify-split: SKIPPED {what}: {reason}", file=sys.stderr)  # visible, never a pass
    if result.ok:
        status = "SOURCE-COMPLETE OK" if result.source_complete else "INTEGRITY OK"
        print(f"ff model verify-split: {status} [{result.artifact_class}] "
              f"({result.checked} files match)", file=sys.stderr)
        return 0
    return 1


def _handle_inspect(args) -> int:
    from ff.inspect import run_inspect
    return run_inspect(args.gguf, as_json=args.json)


def _handle_yaml_instructions(args) -> int:
    # bare `ff yaml`: print the agent-authoring instructions/prompt material for swarm.yaml v1.
    from ff.yaml_help import print_authoring_instructions
    return print_authoring_instructions()


def _handle_yaml_scaffold(args) -> int:
    # `ff yaml scaffold`: mechanically emit a schema-valid starting swarm.yaml from explicit facts.
    from ff.swarmgen import SwarmGenError, generate_swarm
    try:
        generate_swarm(
            source=args.source, workers=args.worker, out=args.config, head_path=args.head_path,
            shard_root=args.shard_root, identity=args.identity, force=args.force,
            dry_run=args.dry_run)
    except SwarmGenError as exc:
        print(f"ff yaml scaffold: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.dry_run:
        print("ff yaml scaffold: --dry-run OK (valid; nothing written)", file=sys.stderr)
    else:
        print(f"ff yaml scaffold: wrote {args.config}", file=sys.stderr)
    return 0


def _handle_yaml_validate(args) -> int:
    # `ff yaml validate`: validate an authored swarm.yaml (schema/coverage) WITHOUT splitting or
    # contacting any worker. Pure offline validation via the real ff_swarm validator.
    import ff_swarm
    try:
        ff_swarm.load_swarm(args.config)
    except ff_swarm.SwarmValidationError as exc:
        print(f"ff yaml validate: {args.config} is INVALID:", file=sys.stderr)
        for issue in getattr(exc, "issues", []) or [exc]:
            print(f"  - {issue}", file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"ff yaml validate: no such file: {args.config}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 — a broken/unparseable file -> one clean diagnostic
        print(f"ff yaml validate: cannot read {args.config}: {exc}", file=sys.stderr)
        return 1
    print(f"ff yaml validate: OK ({args.config} is a schema-valid swarm.yaml)", file=sys.stderr)
    return 0


def _handle_describe(args) -> int:
    # `ff swarm describe` (describe v0v6): per-box/-node REOP capability self-check.
    from ff.describe_svc import DescribeSvcError, describe_boxes, render_report
    try:
        report = describe_boxes(args.config, boxes=args.box or None, nodes=args.node or None,
                                describe_timeout_ms=args.describe_timeout_ms,
                                ready_wait_ms=args.ready_wait_ms)
    except DescribeSvcError as exc:
        print(f"ff swarm describe: {exc}", file=sys.stderr)
        return exc.exit_code
    render_report(report, as_json=args.json)
    return 0 if report.ok else 1


def _handle_doctor(args) -> int:
    # `ff wip doctor`: read-only "why won't this run" diagnostics (composition-only).
    from ff.doctor import render_report, run_checks
    report = run_checks(args.config, boxes=args.box or None, manifest=args.manifest,
                        deep=args.deep, describe_timeout_ms=args.describe_timeout_ms,
                        ready_wait_ms=args.ready_wait_ms, n_ubatch=args.n_ubatch)
    render_report(report, as_json=args.json)
    return 1 if report.failed else 0


def _handle_create_meta_package(args) -> int:
    from ff.meta_package import create_meta_package
    from ff.split import FFSplitError
    try:
        output = create_meta_package(
            manifest_path=args.manifest, config_path=args.config, out_dir=args.out)
    except FFSplitError as exc:
        print(f"ff wip model create-meta-package: {exc.message}", file=sys.stderr)
        return exc.exit_code
    print(f"ff wip model create-meta-package: wrote {output}", file=sys.stderr)
    return 0


def _handle_discover(args) -> int:
    # `ff swarm discover`: read-only LAN candidate lister. INSECURE and opt-in; the loud warning
    # fires before the browse socket opens; NOTHING is admitted or written to a swarm.yaml here.
    from ff.swarm_discover import run_discover
    return run_discover(
        insecure=args.insecure_discovery, seconds=args.seconds,
        namespace=args.namespace, as_json=args.json,
        interface=args.discovery_interface)


def _handle_worker_argv(worker_args) -> int:
    # `ff worker ...` -> the ff-worker implementation. A leading `--` (argparse escape) is stripped
    # so `ff worker -- --from-swarm ...` also works. Forwarded VERBATIM: worker internals + exit
    # codes are todo-2-33-owned (call sheet CS-8).
    from ff_worker.cli import main as worker_main
    forwarded = list(worker_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return worker_main(forwarded)


def _handle_help(args) -> int:
    # `ff help` / `ff help <topic>` / `ff help --include-wip`.
    if getattr(args, "topic", None):
        return cli_help.print_topic(" ".join(args.topic))
    return cli_help.print_help(include_wip=args.include_wip)


def _handle_wip_help(args) -> int:
    return cli_help.print_wip_help()


# =============================================================================== parser
def _add_frontend_flags(p):
    p.add_argument("--config", required=True, help="swarm.yaml path")
    p.add_argument("--prefill-local", dest="prefill_local", action="store_true")
    p.add_argument("--no-prefill-local", dest="no_prefill_local", action="store_true")
    p.add_argument("--ready-wait-ms", dest="ready_wait_ms", type=int, default=180000)
    p.add_argument("--ack-timeout-ms", dest="ack_timeout_ms", type=int, default=180000)
    p.add_argument("--ctx-size", dest="ctx_size", type=int, default=None)
    p.add_argument("--n-gpu-layers", "-ngl", dest="n_gpu_layers", type=int, default=None)
    p.add_argument("--n-cpu-moe", dest="n_cpu_moe", type=int, default=None,
                   help="keep the first N layers' routed-expert tensors on CPU (llama.cpp -ncmoe)")
    p.add_argument("--intercept-timeout-ms", dest="intercept_timeout_ms", type=int, default=None)
    p.add_argument("--session-dir", dest="session_dir", help="ipc session dir (default: short /tmp)")


def _add_cli_frontend(p):
    _add_frontend_flags(p)
    p.add_argument("--ff-cli", dest="ff_cli", help="path to _ff_llama-cli (or FF_CLI_BIN)")
    p.add_argument("--system-prompt", dest="system_prompt", help="system prompt")
    p.add_argument("--prompt", dest="prompt", help="seed the first user turn")
    p.add_argument("--greedy", dest="greedy", action="store_true",
                   help="deterministic argmax sampling (temp 0) — byte-exact spot-check leg")
    p.set_defaults(_handler=_handle_cli)


def _add_chat_frontend(p):
    _add_frontend_flags(p)
    p.add_argument("--ff-server", dest="ff_server", help="path to _ff_llama-server (or FF_SERVER_BIN)")
    p.add_argument("--port", type=int, default=8985, help="chat/web-UI port (default 8985)")
    p.add_argument("--host", default=None, help="bind host (default: server default)")
    p.add_argument("--webui-path", dest="webui_path", default=None,
                   help="override the served web-UI dir (default: bundled Speedwagon UI)")
    p.set_defaults(_handler=_handle_chat)


def _add_serve_frontend(p):
    _add_frontend_flags(p)
    p.add_argument("--ff-server", dest="ff_server", help="path to _ff_llama-server (or FF_SERVER_BIN)")
    p.add_argument("--port", type=int, default=8967, help="OpenAI /v1 API port (default 8967)")
    p.add_argument("--host", default=None, help="bind host (default: server default)")
    p.set_defaults(_handler=_handle_serve)


def _add_split_flags(p):
    p.add_argument("--source", help="complete source MoE GGUF", required=False)
    p.add_argument("--out", help="canonical artifact root", required=False)
    # Retired spellings stay parseable so they can fail with the migration message.
    p.add_argument("--config", help=argparse.SUPPRESS)
    p.add_argument("--swarm", help=argparse.SUPPRESS)
    p.add_argument("--head-out", dest="head_out", help=argparse.SUPPRESS)
    p.add_argument("--prefill-local", dest="prefill_local", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--no-prefill-local", dest="no_prefill_local", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--checksum-manifest", dest="checksum_manifest", action="store_true")
    p.add_argument("--evict-consumed-parts", dest="evict_consumed_parts", action="store_true",
                   help="multi-part sources: unlink each consumed source part during the shard pass")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(_handler=_handle_split)


def _add_yaml_scaffold_flags(p):
    p.add_argument("--config", required=True, help="output swarm.yaml path to write")
    p.add_argument("--source", required=True, help="source MoE GGUF (model facts via `ff model inspect`)")
    p.add_argument("--worker", action="append", default=[], metavar="HOST:MGMT[:REOP:PRELOAD]",
                   help="a worker endpoint (repeatable; at least one required)")
    p.add_argument("--head-path", dest="head_path", required=True,
                   help="head artifact path recorded in the generated swarm.yaml")
    p.add_argument("--shard-root", dest="shard_root", required=True,
                   help="shard root recorded in the generated swarm.yaml")
    p.add_argument("--identity", default=None, help="model identity (default: source stem)")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="validate + print, write nothing")
    p.add_argument("--force", action="store_true", help="overwrite an existing output file")
    p.set_defaults(_handler=_handle_yaml_scaffold)


def _add_discover_flags(p):
    p.add_argument("--insecure-discovery", action="store_true",
                   help="required acknowledgement that LAN discovery trusts the local network")
    p.add_argument("--seconds", type=float, default=5.0, help="listen window (default 5s)")
    p.add_argument("--namespace", default="default", help="discovery namespace (NOT a password)")
    p.add_argument("--discovery-interface", metavar="IFACE_OR_IPV4",
                   help="IPv4 interface name/address to use (default: route to multicast group)")
    p.add_argument("--json", action="store_true", help="machine-readable candidate list")
    p.set_defaults(_handler=_handle_discover)


def _add_describe_flags(p):
    p.add_argument("--config", required=True, help="swarm.yaml whose worker box(es) to describe")
    p.add_argument("--box", action="append", default=None,
                   help="every worker role on this physical box (repeatable; default: all)")
    p.add_argument("--node", action="append", default=None,
                   help="an exact worker process/role instance (repeatable)")
    p.add_argument("--describe-timeout-ms", dest="describe_timeout_ms", type=int, default=2000)
    p.add_argument("--ready-wait-ms", dest="ready_wait_ms", type=int, default=120000)
    p.add_argument("--json", action="store_true", help="emit each validated body as JSON")
    p.set_defaults(_handler=_handle_describe)


def _add_oneshot_flags(p):
    p.add_argument("--config", default=None, help="distributed swarm.yaml under test")
    p.add_argument("--prefill-local", dest="prefill_local", action="store_true")
    p.add_argument("--no-prefill-local", dest="no_prefill_local", action="store_true")
    p.add_argument("--n-ubatch", dest="n_ubatch", type=int, default=64)
    p.add_argument("--ready-wait-ms", dest="ready_wait_ms", type=int, default=120000)
    p.add_argument("--ff-head", dest="ff_head", default=None)
    p.add_argument("--session-dir", dest="session_dir", default=None)
    p.add_argument("--ack-timeout-ms", dest="ack_timeout_ms", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prompt-file", dest="prompt_file", default=None)
    p.add_argument("--prompt-tokens", dest="prompt_tokens", default=None)
    p.add_argument("--expect-prompt-tokens", dest="expect_prompt_tokens", type=int, default=None)
    p.add_argument("--n-predict", dest="n_predict", type=int, default=None)
    p.add_argument("--tokens-out", dest="tokens_out", default=None)
    p.add_argument("--top5-out", dest="top5_out", default=None)
    p.add_argument("--ctx-size", dest="ctx_size", type=int, default=None)
    p.add_argument("--n-batch", dest="n_batch", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--threads-batch", dest="threads_batch", type=int, default=None)
    p.add_argument("--events-out", dest="events_out", default=None)
    p.add_argument("--intercept-timeout-ms", dest="intercept_timeout_ms", type=int, default=None)
    p.add_argument("--no-repack", dest="no_repack", action="store_true")
    p.add_argument("--n-gpu-layers", dest="n_gpu_layers", type=int, default=None)
    p.add_argument("--n-cpu-moe", dest="n_cpu_moe", type=int, default=None)
    p.add_argument("--co-residency-policy", dest="co_residency_policy",
                   choices=("auto", "floor", "off"), default=None)
    p.add_argument("--omp-wait-policy", dest="omp_wait_policy",
                   choices=("passive", "active"), default=None)
    p.set_defaults(_handler=_handle_run_oneshot)


def build_parser() -> argparse.ArgumentParser:
    parser = _FFArgumentParser(prog="ff", add_help=False,
                               description="Speedwagon — distributed MoE inference control CLI. "
                                           "Run `ff help` for the command surface.")
    parser.add_argument("-h", "--help", action="store_true", dest="_top_help",
                        help="show the Speedwagon command surface")
    sub = parser.add_subparsers(dest="command",
                                metavar="{run,model,yaml,worker,swarm,help,wip}")

    # --- run (family: launcher + cli/chat/serve) ---------------------------
    rp = sub.add_parser("run", help="run inference (launcher, or `run cli|chat|serve`)")
    rp.add_argument("--config", default=None, help="swarm.yaml to preselect in the launcher")
    rp.set_defaults(_handler=_handle_run)
    rsub = rp.add_subparsers(dest="run_command", metavar="{tui,ff,cli,chat,serve}")
    # `ff run tui` / `ff run ff` -> same launcher as bare `ff run`.
    for alias in ("tui", "ff"):
        ap = rsub.add_parser(alias, help="open the interactive launcher (same as `ff run`)")
        ap.add_argument("--config", default=None)
        ap.set_defaults(_handler=_handle_run)
    _add_cli_frontend(rsub.add_parser("cli", help="terminal REPL frontend (_ff_llama-cli)"))
    _add_chat_frontend(rsub.add_parser("chat", help="branded browser chat on :8985"))
    _add_serve_frontend(rsub.add_parser("serve", help="OpenAI-compatible /v1 API on :8967"))

    # --- model (inspect / split / verify-split) ----------------------------
    mp = sub.add_parser("model", help="prepare model artifacts (inspect | split | verify-split)")
    mp.set_defaults(_handler=_no_subcommand("ff model", "inspect | split | verify-split"))
    msub = mp.add_subparsers(dest="model_command", metavar="{inspect,split,verify-split}")
    ip = msub.add_parser("inspect", help="print a source GGUF's swarm.yaml metadata (offline)")
    ip.add_argument("gguf", help="path to the source .gguf to inspect")
    ip.add_argument("--json", action="store_true", help="emit the facts as a JSON object")
    ip.set_defaults(_handler=_handle_inspect)
    _add_split_flags(msub.add_parser("split",
                                     help="cut a source GGUF into a canonical head + shards + manifest"))
    vsp = msub.add_parser("verify-split", help="verify canonical integrity; add --source for completeness")
    vsp.add_argument("--manifest", required=True)
    vsp.add_argument("--source", default=None,
                     help="reopen the original complete GGUF to prove source-relative completeness")
    vsp.add_argument("--json", action="store_true", help="machine-readable result on stdout")
    vsp.set_defaults(_handler=_handle_verify_split)

    # --- yaml (instructions / scaffold / validate) -------------------------
    yp = sub.add_parser("yaml", help="author/validate a swarm.yaml (instructions | scaffold | validate)")
    yp.set_defaults(_handler=_handle_yaml_instructions)  # bare `ff yaml` prints instructions
    ysub = yp.add_subparsers(dest="yaml_command", metavar="{scaffold,validate}")
    _add_yaml_scaffold_flags(ysub.add_parser("scaffold",
                                             help="mechanically emit a schema-valid starting YAML"))
    yv = ysub.add_parser("validate", help="validate an authored swarm.yaml (offline; no workers)")
    yv.add_argument("--config", required=True, help="the swarm.yaml to validate")
    yv.set_defaults(_handler=_handle_yaml_validate)

    # --- worker (top-level; forwarded verbatim to ff-worker, 2-33-owned) ---
    wp = sub.add_parser("worker", help="start/diagnose/advertise this box as an Expert Box")
    wp.add_argument("worker_args", nargs=argparse.REMAINDER,
                    help="forwarded to ff-worker: [diagnose-bindings] --from-swarm PATH --as NODE")
    wp.set_defaults(_handler=lambda a: _handle_worker_argv(a.worker_args))

    # --- swarm (discover / describe) ---------------------------------------
    swp = sub.add_parser("swarm", help="observe the live swarm (discover | describe)")
    swp.set_defaults(_handler=_no_subcommand("ff swarm", "discover | describe"))
    swsub = swp.add_subparsers(dest="swarm_command", metavar="{discover,describe}")
    _add_discover_flags(swsub.add_parser("discover",
                                         help="INSECURE: list workers advertising on the LAN"))
    _add_describe_flags(swsub.add_parser("describe",
                                         help="describe validated live/configured topology"))

    # --- help --------------------------------------------------------------
    hp = sub.add_parser("help", help="the Speedwagon command surface", add_help=False)
    hp.add_argument("topic", nargs="*", help="a command or family to detail")
    hp.add_argument("--include-wip", action="store_true", help="also document the WIP surface")
    hp.set_defaults(_handler=_handle_help)

    # --- wip (unstable / internal namespace) -------------------------------
    _build_wip(sub)

    return parser


def _build_wip(sub) -> None:
    wp = sub.add_parser("wip", help="Work In Progress: experimental/unstable/internal commands",
                        add_help=True)
    wp.set_defaults(_handler=_no_subcommand(
        "ff wip", "help | run-oneshot | doctor | compare-tokens | model create-meta-package"))
    wsub = wp.add_subparsers(dest="wip_command",
                             metavar="{help,run-oneshot,doctor,compare-tokens,model}")

    whp = wsub.add_parser("help", help="list every WIP command", add_help=False)
    whp.set_defaults(_handler=_handle_wip_help)

    _add_oneshot_flags(wsub.add_parser("run-oneshot",
                                       help="laboratory/evidence one-shot ff-head harness"))

    dcp = wsub.add_parser("doctor", help="read-only 'why won't this run' diagnostics")
    dcp.add_argument("--config", required=True, help="swarm.yaml to diagnose")
    dcp.add_argument("--box", action="append", default=None,
                     help="restrict worker checks to this box name (repeatable)")
    dcp.add_argument("--manifest", default=None, help="also run shard-integrity on this manifest")
    dcp.add_argument("--deep", action="store_true", help="run the opt-in expensive integrity checks")
    dcp.add_argument("--n-ubatch", dest="n_ubatch", type=int, default=64,
                     help="micro-batch size to validate placement admissibility against (default 64)")
    dcp.add_argument("--describe-timeout-ms", dest="describe_timeout_ms", type=int, default=2000)
    dcp.add_argument("--ready-wait-ms", dest="ready_wait_ms", type=int, default=120000)
    dcp.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    dcp.set_defaults(_handler=_handle_doctor)

    ctp = wsub.add_parser("compare-tokens",
                          help="byte-compare operator-supplied recorded token directories")
    ctp.add_argument("--config", required=True, help="swarm.yaml identifying the config under test")
    ctp.add_argument("--reference-dir", dest="reference_dir", required=True,
                     help="genuine-stock reference dir (per-prompt <name>/tokens.txt)")
    ctp.add_argument("--run-dir", dest="run_dir", required=True,
                     help="distributed-run dir (per-prompt <name>/tokens.txt)")
    ctp.add_argument("--prompts", default=None,
                     help="prompts manifest naming the prompts to compare (default: both dirs, symmetric)")
    ctp.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    ctp.set_defaults(_handler=_handle_compare_tokens)

    # `ff wip model create-meta-package`
    wmp = wsub.add_parser("model", help="WIP model-artifact operations")
    wmp.set_defaults(_handler=_no_subcommand("ff wip model", "create-meta-package"))
    wmsub = wmp.add_subparsers(dest="wip_model_command", metavar="{create-meta-package}")
    cmp_ = wmsub.add_parser("create-meta-package",
                            help="bind a verified canonical set to one deployment")
    cmp_.add_argument("--manifest", required=True, help="canonical manifest v3")
    cmp_.add_argument("--config", required=True, help="deployment swarm.yaml")
    cmp_.add_argument("--out", required=True, help="output package directory (outside canonical root)")
    cmp_.set_defaults(_handler=_handle_create_meta_package)


def _no_subcommand(prog, choices):
    def _h(_args):
        print(f"{prog}: choose a subcommand: {choices}", file=sys.stderr)
        return 1
    return _h


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

    # `ff worker ...` short-circuits argparse and forwards verbatim to ff-worker (argparse REMAINDER
    # leaks a leading `--flag` up to the parent). `ff worker --help` shows ff-worker's help.
    if argv and argv[0] == "worker":
        return _handle_worker_argv(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "_top_help", False):
        return cli_help.print_help()
    handler = getattr(args, "_handler", None)
    if handler is None:
        # a bare `ff` with no verb: show the help surface, exit 2 (no verb).
        cli_help.print_help(out=sys.stderr)
        return 2
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
