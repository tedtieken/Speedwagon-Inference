"""todo-2-33 Phase B — `ff swarm discover`: read-only LAN candidate lister (head side).

INSECURE and opt-in. The loud security warning fires BEFORE the browse socket opens; every
candidate is labelled UNAUTHENTICATED. This command NEVER admits a worker and NEVER writes a
swarm.yaml — it only reports what is advertising on the LAN so the operator (or the `ff run`
wizard) can decide. Canonical describe + Builder remain the sole admission gate (spec-v1 §5, §7).
"""

from __future__ import annotations

import os
import socket
import struct
import sys
import time

from ff.discover import CandidateRoster
from ff_worker.discovery import DEFAULT_GROUP, DEFAULT_PORT, InterfaceIPv4, resolve_ipv4_interface
from ff_worker.security import authorize_insecure_discovery, emit_insecure_warning


def _open_browse_socket(group: str, port: int, interface_ip: str):
    """Join the discovery group on exactly one selected IPv4 interface."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", port))
        packed_interface = socket.inet_aton(interface_ip)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, packed_interface)
        mreq = struct.pack("=4s4s", socket.inet_aton(group), packed_interface)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.settimeout(0.5)
        return sock
    except BaseException:
        sock.close()
        raise


def run_discover(
    *,
    insecure: bool,
    seconds: float = 5.0,
    namespace: str = "default",
    as_json: bool = False,
    group: str = DEFAULT_GROUP,
    port: int = DEFAULT_PORT,
    interface: str | None = None,
    interface_info: InterfaceIPv4 | None = None,
    sock=None,
    clock=time.monotonic,
    consent_input=None,
    consent_output=None,
) -> int:
    """Browse one interface for unauthenticated worker adverts and list accepted candidates."""
    if not authorize_insecure_discovery(
        explicit_flag=insecure,
        interactive_invocation=True,
        input_stream=consent_input,
        output_stream=consent_output,
    ):
        return 2

    # LOUD warning precedes interface probing as well as the multicast listener. The default
    # interface resolver opens a routing probe socket, so moving this call is a regression.
    emit_insecure_warning()

    if interface_info is None:
        try:
            interface_info = resolve_ipv4_interface(
                interface or os.environ.get("FF_DISCOVERY_INTERFACE"), group=group, port=port
            )
        except OSError as exc:
            print(
                f"ff swarm discover: could not resolve discovery interface: {exc}. "
                "Choose an IPv4 interface explicitly. The SSH-key path does not need discovery.",
                file=sys.stderr,
            )
            return 1

    roster = CandidateRoster(namespace=namespace, on_link_networks=(interface_info.network,))
    owns_sock = False
    if sock is None:
        try:
            sock = _open_browse_socket(group, port, interface_info.address)
            owns_sock = True
        except OSError as exc:
            print(f"ff swarm discover: could not join multicast group {group}:{port} on "
                  f"{interface_info.name} ({interface_info.address}) — {exc}. "
                  f"Check the interface/firewall; multicast may be blocked on this network. "
                  f"The SSH-key + explicit-endpoint path always works.", file=sys.stderr)
            return 1

    deadline = clock() + seconds
    try:
        while clock() < deadline:
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            roster.ingest_datagram(data, addr[0], now=clock())
    finally:
        if owns_sock:
            sock.close()

    now = clock()
    candidates = roster.candidates(now)
    return _print(candidates, roster, now, as_json)


def _print(candidates, roster, now, as_json) -> int:
    if as_json:
        import json

        out = {
            "insecure": True,
            "candidate_count": len(candidates),
            "rejects": dict(roster.rejects),
            "candidates": [
                {
                    "source_ip": c.source_ip,
                    "instance_id": c.instance_id,
                    "state": c.advert.state,
                    "age_s": round(c.age(now), 2),
                    "management_endpoint": c.advert.management_endpoint,
                    "reop_endpoint": c.advert.reop_endpoint,
                    "preload_endpoint": c.advert.preload_endpoint,
                    "authenticated": False,
                }
                for c in candidates
            ],
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    print("INSECURE LAN MODE — the candidates below are UNAUTHENTICATED. Trust only hosts you "
          "control. The secure path is SSH keys + explicit endpoints.")
    if not candidates:
        print("  (no workers advertising — none discovered in the listen window)")
    for c in candidates:
        print("  " + c.label(now))
    if roster.rejects:
        print(f"  (dropped {sum(roster.rejects.values())} malformed/stale adverts: "
              f"{dict(roster.rejects)})")
    return 0
