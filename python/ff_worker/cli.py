"""`ff-worker` console-script entry point (T7).

``--from-swarm <swarm.yaml> --as <node>`` starts a REOP Receiver for the named
worker Node (swarm_yaml §9). ``--help`` exits 0. Flags-only start (no
``--from-swarm``) is deferred in v0 (spec OQ3: no model-metadata channel) and
keeps the todo-2 E3 behavior — exit 2. ``--from-swarm`` and ``--as`` must be
given together (argparse-level pairing error → exit 2).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

_DEFERRED_MSG = (
    "ff-worker: explicit-flags start (without --from-swarm) is deferred in v0 — "
    "no model-metadata channel (spec OQ3). Use --from-swarm <swarm.yaml> --as <node>.")


def _ram_budget_arg(s: str):
    """todo-2-31 (W2): parse --kcache-ram-budget-bytes. Accepts a positive integer OR the literal
    'auto' (working-set sizing, resolved in the C++ via the kRamBudgetAuto sentinel)."""
    if s == "auto":
        return "auto"
    try:
        n = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--kcache-ram-budget-bytes must be a positive integer or 'auto', got {s!r}")
    if n <= 0:
        raise argparse.ArgumentTypeError(
            f"--kcache-ram-budget-bytes must be > 0 (or 'auto'), got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ff-worker", description="Speedwagon REOP worker.")
    parser.add_argument("--from-swarm", metavar="swarm.yaml",
                        help="read this Node's config from a swarm.yaml")
    parser.add_argument("--as", dest="node_name", metavar="node-name",
                        help="the Node name to configure as (with --from-swarm)")
    # todo-2-33: zero-config LAN discovery — the EASY *and INSECURE* onboarding path. OFF by
    # default; the secure/default path is explicit --from-swarm endpoints + SSH keys. When on, a
    # loud, unmissable security warning fires before any LAN socket opens (spec-v1 §5.3).
    parser.add_argument("--insecure-discovery", action="store_true",
                        help="INSECURE: advertise this already-configured worker on the LAN. "
                             "Trusts the local network. The SECURE path is SSH keys + explicit "
                             "endpoints in swarm.yaml. Fires a loud warning.")
    parser.add_argument("--discovery-interface", metavar="IFACE_OR_IPV4",
                        help="IPv4 interface name/address for discovery "
                             "(default: route to multicast group)")
    parser.add_argument("--discovery-namespace", metavar="NS", default=None,
                        help="discovery namespace (default: default; collision-avoidance only — NOT a password)")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable JSON output (diagnose-bindings)")
    # explicit-flag escape hatch (swarm_yaml §9) — surface only, deferred (OQ3)
    parser.add_argument("--expert-shard-root")
    parser.add_argument("--experts")
    parser.add_argument("--expert-backend")
    parser.add_argument("--management-socket")
    parser.add_argument("--reop-socket")
    parser.add_argument("--preload-socket")
    # todo-2-3 (D-198 (kcache CLI config surface)): first-class operator surface for the hot-expert
    # VRAM cache (ggml_cuda lanes) — the roster FILE + pinned mode without hand-setting env. These
    # feed the SAME env knobs the backend resolves (D-169 (cache MODE via env) / D-197 (pinned static-residency mode)), so validation stays single-
    # sourced in the backend load() path. A cache config knob rides the CLI, NOT the swarm.yaml
    # schema (spec-owned, swarm_yaml v0v3 + Builder) — the FF_KGGML_REPACK precedent (OQ-4).
    parser.add_argument("--kcache-layer-bytes", type=int, metavar="N",
                        help="enable the hot-expert per-layer VRAM cache with an N-byte/layer "
                             "budget (ggml_cuda lane only; sets FF_KCACHE_LAYER_BYTES)")
    parser.add_argument("--kcache-roster", metavar="PATH",
                        help="pre-warm the cache from a roster JSON FILE, hottest-first "
                             "(requires --kcache-layer-bytes; sets FF_KCACHE_ROSTER)")
    parser.add_argument("--kcache-pinned", action="store_true",
                        help="pinned/static-residency: freeze the roster resident, no eviction "
                             "under non-roster traffic (requires a roster; sets FF_KCACHE_PINNED)")
    # todo-2-28 (D-237 (tier model)): the storage-tier knobs (CLI -> env -> backend, the D-198 (kcache CLI config surface) precedent — a
    # cache-config knob rides the CLI, NOT the swarm.yaml schema, which reserves+rejects tier keys
    # in schema_version 0; see SI-036).
    parser.add_argument("--kcache-ram-budget-bytes", type=_ram_budget_arg, metavar="N|auto",
                        help="partial residency: hold only an N-byte RAM hot-set resident, serve the "
                             "cold remainder from NVMe on demand (absent/>=full-set => full-resident, "
                             "byte-identical to today; requires --kcache-layer-bytes; sets "
                             "FF_KCACHE_RAM_BUDGET_BYTES). todo-2-31 (W2): pass 'auto' to size the "
                             "budget to the full owned working set (holds the resident floor, deletes "
                             "the SI-041 LRU thrash) — auto fails loud if the working set exceeds host "
                             "RAM. A budget BELOW the working set is a DECLARED capacity_limited lane.")
    parser.add_argument("--kcache-o-direct", action="store_true",
                        help="open the NVMe-tier reader with O_DIRECT (unbuffered; avoids page-cache "
                             "double-caching when NVMe is the capacity tier; sets FF_KCACHE_O_DIRECT)")
    # todo-2-29 (D-239 (heatmap persistence)): the placement-policy heatmap knobs — CLI -> env (the D-198 (kcache CLI config surface)/SI-036 precedent;
    # a cache-config knob rides the CLI, NOT the swarm.yaml schema). The heatmap governs RAM->VRAM
    # placement under partial residency (requires --kcache-ram-budget-bytes to engage the policy).
    parser.add_argument("--kcache-heatmap", metavar="PATH",
                        help="load-if-exists + save-back the learned per-expert HEATMAP (a directory "
                             "picks the default .ff_heatmap.<quant>.<fp>.json inside it). Enables the "
                             "cost-aware placement policy under partial residency; precedence "
                             "CLI roster > disk heatmap > profiling burst (sets FF_KCACHE_HEATMAP)")
    parser.add_argument("--kcache-profile-tokens", type=int, metavar="N",
                        help="override the profiling-burst length, counted in OBSERVED STEPS per layer "
                             "(a layer ticks once per decode compute() it participates in — NOT wall-clock "
                             "tokens; default 512 = 2x the 256-observed-step window); the burst admits-on-miss "
                             "to build the heatmap AND measure the transfer costs before the threshold "
                             "engages (sets FF_KCACHE_PROFILE_TOKENS)")
    # todo-2-30 (D-248 (config surface); D-250 (review-1 rework); D-251 (review-1 pass-2 gap-fix)): PREDICTIVE PREFETCH — OFF by
    # default (the inertness law). --kcache-prefetch is THE on-switch (unset/off => no Predictor, no
    # Builder, no Executor, no thread, no stats block). LIVE-WIRED: with the flag set, HotExpertCache
    # constructs the executor on its OWN thread, tees the §9.1 observer, and drives the real
    # prefetch_to_vram/prefetch_to_ram verbs, with the LIVE outcome loop (note_demand_hit/note_eviction)
    # feeding real used/waste counters (witnessed by ff-2-30-prefetch-live-active: a nonzero "prefetch"
    # stats block, issued > queue cap, and byte-for-byte identical output off==on). Speculative RAM reads
    # SHARE the cache's tier_io_ (thread-isolated, not a second ring — pass-2 (ii); a dedicated ring is
    # OQ-3). SELF-SUFFICIENT (pass-2 (iv)): --kcache-prefetch / --kcache-target-roster construct the
    # placement policy THEMSELVES — FF_KCACHE_HEATMAP is NOT a prerequisite (set it only to load/persist
    # a heatmap file). --kcache-target-roster activates the pure planner-control on-ramp
    # (reconcile-to-pushed-roster, executor ON even with prefetch off). CLI->env per
    # D-198 (kcache CLI config surface)/SI-036 (NOT swarm.yaml); the C++ reads the envs via getenv at
    # init (G7-avoidance — no cache_new_ex signature change).
    parser.add_argument("--kcache-prefetch", metavar="MODE", choices=["off", "heatmap", "couple", "chain"],
                        help="predictive prefetch predictor: off (default) | heatmap (the 2-29 ring, "
                             "horizon 256) | couple (online cross-layer correlation, horizon 1) | chain "
                             "(the couple table read as near-deterministic conditional chains — follow "
                             "the deterministic links first). off/unset => NOTHING constructed (inertness "
                             "law). Self-sufficient: constructs its own placement policy — FF_KCACHE_HEATMAP "
                             "is NOT required (set it only to load/persist a heatmap file). Sets FF_KCACHE_PREFETCH")
    parser.add_argument("--kcache-target-roster", metavar="PATH",
                        help="activate the StaticRosterSource (roster JSON v1 schema): reconcile residency "
                             "to a pushed target roster. Implies the executor ON even with "
                             "--kcache-prefetch off (the pure planner-control on-ramp shape); sets "
                             "FF_KCACHE_TARGET_ROSTER")
    parser.add_argument("--kcache-prefetch-k", type=int, metavar="N",
                        help="per-event speculative-issue bound (default 2); sets FF_KCACHE_PREFETCH_K")
    parser.add_argument("--kcache-prefetch-queue", type=int, metavar="N",
                        help="pending speculative-intent cap (default 8); sets FF_KCACHE_PREFETCH_QUEUE")
    parser.add_argument("--kcache-repin-steps", type=int, metavar="N",
                        help="periodic full-reconcile cadence in per-layer OBSERVED steps (default 64; "
                             "0 = event-driven only); sets FF_KCACHE_REPIN_STEPS")
    parser.add_argument("--kcache-batch-aware-admit", action="store_true",
                        help="addendum C: count the triggering request's own hits at batch size in the "
                             "admission benefit (a prefill-sized request can justify its promotion "
                             "within itself; decode bs=1 is the contrast). OFF by default; sets "
                             "FF_KCACHE_BATCH_AWARE_ADMIT")
    # todo-2-3a (D-201 (kggml host-residency ABI)): CPU weight residency on the ggml host lanes — a DISTINCT axis from the
    # kcache pinned/roster knobs (own FF_KGGML_* namespace). Flags feed the env the backend
    # validates (D-198 (kcache CLI config surface) pattern; the backend is the single validation point).
    parser.add_argument("--kggml-residency", metavar="MODE",
                        choices=["legacy", "prefault", "mlock-best-effort", "mlock-required"],
                        help="CPU weight residency: legacy (default) | prefault | mlock-best-effort "
                             "| mlock-required (fails load before bind if the lock can't be taken); "
                             "sets FF_KGGML_RESIDENCY")
    parser.add_argument("--kggml-drop-after-load", action="store_true",
                        help="advise each clean shard range out of the page cache after load "
                             "(posix_fadvise DONTNEED; the hot-expert cache overrides it off); "
                             "sets FF_KGGML_DROP_AFTER_LOAD=1")
    return parser


def _apply_kcache_env(args) -> None:
    """Translate the --kcache-* CLI flags onto the FF_KCACHE_* env knobs the backend resolves.

    The CLI is the first-class surface; env is the underlying D-169 (cache MODE via env)/D-197 (pinned static-residency mode) mechanism (kept working).
    A flag and a differing pre-set env var is a fail-fast conflict (never a silent override) — the
    operator asked for two different things. All value validation (positive budget, roster
    readable/valid, pinned-requires-roster) stays in the backend load() path (single-sourced)."""
    def _set(flag_name, env_name, value):
        if value is None:
            return
        cur = os.environ.get(env_name)
        sval = str(value)
        if cur is not None and cur != "" and cur != sval:
            raise SystemExit(
                f"ff-worker: {flag_name} {sval!r} conflicts with {env_name}={cur!r} already in "
                f"the environment; pass only one")
        os.environ[env_name] = sval

    _set("--kcache-layer-bytes", "FF_KCACHE_LAYER_BYTES",
         None if args.kcache_layer_bytes is None else args.kcache_layer_bytes)
    _set("--kcache-roster", "FF_KCACHE_ROSTER", args.kcache_roster)
    # store_true: only push the env when the flag is present, so an unset flag never clobbers a
    # pre-set FF_KCACHE_PINNED=1 (env-only operators keep working).
    _set("--kcache-pinned", "FF_KCACHE_PINNED", "1" if args.kcache_pinned else None)
    # todo-2-28 (D-237 (tier model)): the storage-tier knobs, same feed-the-env / conflict-fail-fast discipline.
    _set("--kcache-ram-budget-bytes", "FF_KCACHE_RAM_BUDGET_BYTES",
         None if args.kcache_ram_budget_bytes is None else args.kcache_ram_budget_bytes)
    _set("--kcache-o-direct", "FF_KCACHE_O_DIRECT", "1" if args.kcache_o_direct else None)
    # todo-2-29 (D-239 (heatmap persistence)): the placement-policy heatmap knobs, same feed-the-env / conflict-fail-fast
    # discipline. The C++ policy reads FF_KCACHE_HEATMAP/FF_KCACHE_PROFILE_TOKENS via getenv at
    # init() (the D-169 (cache MODE via env) env-resolve precedent, NOT threaded through the ABI — gap-fix-1 G7 avoidance).
    _set("--kcache-heatmap", "FF_KCACHE_HEATMAP", args.kcache_heatmap)
    _set("--kcache-profile-tokens", "FF_KCACHE_PROFILE_TOKENS",
         None if args.kcache_profile_tokens is None else args.kcache_profile_tokens)
    # todo-2-30 (D-248 (config surface)): the predictive-prefetch knobs, same feed-the-env / conflict-fail-fast
    # discipline. The C++ executor reads FF_KCACHE_PREFETCH/TARGET_ROSTER/PREFETCH_K/PREFETCH_QUEUE/
    # REPIN_STEPS/BATCH_AWARE_ADMIT via getenv at init (the D-169 (cache MODE via env) env-resolve precedent, NOT threaded
    # through the ABI — G7 avoidance). --kcache-prefetch off is the DEFAULT; pushing "off" is inert
    # (nothing constructed), so an unset flag never clobbers a pre-set env.
    _set("--kcache-prefetch", "FF_KCACHE_PREFETCH", args.kcache_prefetch)
    _set("--kcache-target-roster", "FF_KCACHE_TARGET_ROSTER", args.kcache_target_roster)
    _set("--kcache-prefetch-k", "FF_KCACHE_PREFETCH_K",
         None if args.kcache_prefetch_k is None else args.kcache_prefetch_k)
    _set("--kcache-prefetch-queue", "FF_KCACHE_PREFETCH_QUEUE",
         None if args.kcache_prefetch_queue is None else args.kcache_prefetch_queue)
    _set("--kcache-repin-steps", "FF_KCACHE_REPIN_STEPS",
         None if args.kcache_repin_steps is None else args.kcache_repin_steps)
    _set("--kcache-batch-aware-admit", "FF_KCACHE_BATCH_AWARE_ADMIT",
         "1" if args.kcache_batch_aware_admit else None)
    # todo-2-3a (D-201 (kggml host-residency ABI)): the FF_KGGML_* residency axis (own namespace). Same feed-the-env,
    # conflict-fail-fast, backend-validates discipline.
    _set("--kggml-residency", "FF_KGGML_RESIDENCY", args.kggml_residency)
    _set("--kggml-drop-after-load", "FF_KGGML_DROP_AFTER_LOAD",
         "1" if args.kggml_drop_after_load else None)


def _diagnose_bindings(path: str, node: str, as_json: bool) -> int:
    """`ff worker diagnose-bindings` (spec-v1 §3): resolve the config, run the REAL binding
    self-check, print the report, exit nonzero on a fatal misbinding. Serves nothing and opens
    no discovery/REOP socket."""
    from .bindings import diagnose_bindings
    from .startup import WorkerStartupError, worker_config_from_swarm

    try:
        cfg = worker_config_from_swarm(path, node)
    except WorkerStartupError as e:
        print(f"ff-worker: {e}", file=sys.stderr)
        return e.exit_code
    report = diagnose_bindings(cfg)
    print(report.to_json() if as_json else report.render_human())
    return 0 if report.overall == "pass" else 1


def _warn_non_loopback_binds(cfg) -> None:
    """Loudly warn (spec-v1 R6 / D-282 (non-loopback REOP warn)) for any REOP-family socket bound to a non-loopback
    address — plaintext, unauthenticated activations exposed on the LAN. Warns, never refuses."""
    from .security import is_loopback_endpoint, non_loopback_reop_warning

    for kind in ("management_endpoint", "reop_endpoint", "preload_endpoint"):
        ep = getattr(cfg, kind, None)
        if ep and not is_loopback_endpoint(ep):
            non_loopback_reop_warning(ep)


class DiscoveryStartupError(ValueError):
    """Discovery was explicitly requested but cannot be advertised safely/correctly."""


def _discovery_tcp_port(endpoint: str, kind: str) -> int:
    """Return one advertisable TCP port or fail before any discovery/Receiver socket opens."""
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(endpoint or "")
        port = parsed.port
    except ValueError as exc:
        raise DiscoveryStartupError(
            f"{kind} endpoint {endpoint!r} is malformed; discovery requires tcp://HOST:PORT"
        ) from exc
    if (
        parsed.scheme != "tcp"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or port is None
        or not (1 <= port <= 65535)
        or bool(parsed.path)
        or parsed.query
        or parsed.fragment
    ):
        raise DiscoveryStartupError(
            f"{kind} endpoint {endpoint!r} is not advertisable; "
            "--insecure-discovery requires tcp://HOST:PORT for management, REOP, and preload"
        )
    return port


def _prepare_advertiser(cfg, namespace: str, interface: str | None = None):
    """Validate ports and resolve one interface after warning, but before Receiver bind."""
    from .discovery import WorkerAdvertiser, resolve_ipv4_interface
    from .security import load_or_create_instance_id

    # Validate every endpoint before the resolver's routing probe socket. Secure IPC workers never
    # enter this path; IPC remains valid when discovery is off.
    ports = {
        "management_port": _discovery_tcp_port(cfg.management_endpoint, "management"),
        "reop_port": _discovery_tcp_port(cfg.reop_endpoint, "REOP"),
        "preload_port": _discovery_tcp_port(cfg.preload_endpoint, "preload"),
    }
    try:
        interface_info = resolve_ipv4_interface(
            interface or os.environ.get("FF_DISCOVERY_INTERFACE")
        )
    except OSError as exc:
        raise DiscoveryStartupError(f"discovery interface resolution failed: {exc}") from exc

    return WorkerAdvertiser(
        namespace=namespace,
        **ports,
        worker_instance_id=load_or_create_instance_id(),
        state="ready",
        interface_ip=interface_info.address,
    )


def _start_advertiser(advertiser):
    """Open the multicast socket synchronously, then start the periodic daemon sender."""
    import threading
    import time as _time

    # Synchronous open makes an explicitly requested advertiser a startup gate rather than a daemon
    # thread that can die silently after the worker has begun serving.
    sock = advertiser.make_socket()

    def _loop():
        from .discovery import ADVERT_INTERVAL_S

        while True:
            try:
                sock.sendto(advertiser.next_packet(), (advertiser.group, advertiser.port))
            except OSError:  # pragma: no cover - transient network error
                pass
            _time.sleep(ADVERT_INTERVAL_S)

    thread = threading.Thread(target=_loop, name="ff-discovery-advertiser", daemon=True)
    thread.start()
    return advertiser


def _run_from_swarm(path: str, node: str, *, insecure_discovery: bool = False,
                    namespace: str = "default", discovery_interface: str | None = None) -> int:
    # Imports deferred so --help / flags-only paths never pay the torch/zmq cost.
    import zmq

    from ff_backends import BackendLoadError

    from .bindings import diagnose_bindings
    from .receiver import Receiver
    from .startup import WorkerStartupError, worker_config_from_swarm

    try:
        cfg = worker_config_from_swarm(path, node)
    except WorkerStartupError as e:
        print(f"ff-worker: {e}", file=sys.stderr)
        return e.exit_code

    # Fail-loud binding self-check BEFORE load (seed mandate): a provable misbinding aborts;
    # a valid config (or one we cannot fully probe) proceeds.
    report = diagnose_bindings(cfg)
    if report.overall == "fail":
        print(report.render_human(), file=sys.stderr)
        print("ff-worker: binding self-check FAILED — refusing to start (no fallback).",
              file=sys.stderr)
        return 1

    # A TTY request takes two deliberate affirmative steps. In non-interactive use, the explicit
    # flag is the machine-readable Page-2 consent. A refusal happens before any network socket.
    if insecure_discovery:
        from .security import authorize_insecure_discovery

        if not authorize_insecure_discovery(
            explicit_flag=True,
            interactive_invocation=True,
        ):
            return 2

    # Loud warnings BEFORE any socket opens. Preparing discovery then validates all advertised
    # endpoints and resolves the selected interface; its route probe is therefore also after the
    # warning and before Receiver construction/bind.
    _warn_non_loopback_binds(cfg)
    advertiser = None
    if insecure_discovery:
        from .security import emit_insecure_warning

        emit_insecure_warning()
        try:
            advertiser = _prepare_advertiser(
                cfg, namespace, interface=discovery_interface
            )
        except DiscoveryStartupError as exc:
            print(f"ff-worker: {exc}", file=sys.stderr)
            return 1

    try:
        receiver = Receiver(cfg)
        receiver.load()
    except BackendLoadError as e:
        print(f"ff-worker: shard load failed: {e}", file=sys.stderr)
        return 1

    try:
        receiver.bind()
    except zmq.ZMQError as e:
        print(f"ff-worker: failed to bind sockets: {e}", file=sys.stderr)
        receiver.close()
        return 1

    if advertiser is not None:
        try:
            _start_advertiser(advertiser)
        except OSError as exc:
            print(f"ff-worker: discovery advertiser could not open its multicast socket: {exc}",
                  file=sys.stderr)
            receiver.close()
            return 1

    def _stop(_signum, _frame):
        receiver.request_stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"ff-worker: serving Node {node!r} (box {cfg.worker_box_name!r})", file=sys.stderr)
    try:
        receiver.serve_forever()
    finally:
        receiver.close()
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # `ff worker diagnose-bindings ...` (spec-v1 §3) — a leading subcommand token. Popped here
    # so the rest keeps the flat flags-only parser (ff-worker has no argparse subcommands).
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    mode = None
    if argv and argv[0] == "diagnose-bindings":
        mode = "diagnose-bindings"
        argv = argv[1:]

    parser = build_parser()
    args = parser.parse_args(argv)

    if mode == "diagnose-bindings":
        discovery_only = ("--insecure-discovery", "--discovery-interface", "--discovery-namespace")
        if any(
            token == option or token.startswith(option + "=")
            for token in argv
            for option in discovery_only
        ):
            parser.error("diagnose-bindings does not accept discovery flags")
        if not (args.from_swarm and args.node_name):
            parser.error("diagnose-bindings requires --from-swarm <swarm.yaml> --as <node>")
        return _diagnose_bindings(args.from_swarm, args.node_name, args.json)

    if (args.discovery_interface is not None or args.discovery_namespace is not None) and not args.insecure_discovery:
        parser.error("--discovery-interface/--discovery-namespace require --insecure-discovery")

    if args.from_swarm or args.node_name:
        if not (args.from_swarm and args.node_name):
            parser.error("--from-swarm and --as must be given together")
        _apply_kcache_env(args)   # D-198 (kcache CLI config surface): CLI kcache flags -> FF_KCACHE_* before startup
        return _run_from_swarm(
            args.from_swarm, args.node_name,
            insecure_discovery=args.insecure_discovery,
            namespace=args.discovery_namespace or "default",
            discovery_interface=args.discovery_interface,
        )

    # Flags-only start: with --insecure-discovery this is the future zero-config bootstrap
    # (Phase C, gated on SI-046) — not yet a running worker. Still fire the loud warning so the
    # security posture is never silent, then report the deferral honestly.
    if args.insecure_discovery:
        from .security import authorize_insecure_discovery, emit_insecure_warning

        if not authorize_insecure_discovery(
            explicit_flag=True,
            interactive_invocation=True,
        ):
            return 2
        emit_insecure_warning()
        print("ff-worker: --insecure-discovery without --from-swarm is the Phase-C zero-config "
              "bootstrap (auto-assign an unconfigured worker), deferred pending SI-046. Provide "
              "--from-swarm <swarm.yaml> --as <node> to advertise an already-configured worker.",
              file=sys.stderr)
        return 2

    print(_DEFERRED_MSG, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
