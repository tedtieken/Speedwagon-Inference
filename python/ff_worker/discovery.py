"""todo-2-33 Phase B — the UDP multicast discovery WIRE + the worker advertiser.

SECURITY: this is the EASY/INSECURE onboarding path. ``ff_worker.security.emit_insecure_warning``
MUST fire before any socket here is opened. Discovery is opt-in (``--insecure-discovery``) and
finds CANDIDATES only — canonical ``describe`` + Builder validation remain the sole admission
gate (spec-v1 §4, §7). This is a NEW pre-provisioning transport, entirely separate from the
REOP hot path and the ff-seam control channels; it changes neither.

Source-derived endpoints (spec-v1 R4): the packet advertises **ports only**. The head uses
the datagram source address rather than a packet-claimed host, so an advert has no explicit
third-party redirect field. This does NOT prevent source-IP spoofing; selected-interface on-link
filtering is a safety rail, not authentication. No hostnames, paths, usernames, model identity,
shard lists, or hardware inventory go in a multicast datagram.

Wire: a versioned, bounded (≤1200 B) UTF-8 JSON datagram, magic ``FFDISC``.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import struct
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

# ── protocol constants (spec-v1 §4; group/port/TTL are human-ratifiable, F5) ────────────────
FFDISC_MAGIC = "FFDISC"
DISCOVERY_VERSION = 1
ADVERT_KIND = "worker_advert"

DEFAULT_GROUP = "239.255.70.70"
DEFAULT_PORT = 8916
DEFAULT_TTL = 1                     # link-local only — never routed off the subnet
MAX_DATAGRAM = 1200                 # below the typical MTU → no IP fragmentation
ADVERT_INTERVAL_S = 1.0
CANDIDATE_EXPIRY_S = 3.5            # ~3 missed adverts
MAX_ADVERT_EXPIRES_MS = 60_000     # a sane upper bound; larger is rejected
MAX_CANDIDATES = 256               # cap the roster so a flood can't exhaust memory
MAX_VERSION_LIST_ITEMS = 16        # hard bound for both advertised u32 version lists
MAX_CAPABILITY_DIGEST_CHARS = 128
MAX_SEQ = 0xFFFFFFFFFFFFFFFF         # wire sequence is an unsigned 64-bit integer
MAX_RETIRED_BOOT_IDS = 8           # per roster identity; newer boots wait for tombstone expiry

VALID_STATES = ("available", "loading", "ready", "failed")


class DiscoveryReject(Exception):
    """A datagram was rejected. ``code`` is a stable machine-readable reason; ``detail`` is
    human context. Rejections are drop-and-count, never fatal to the browser."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Advert:
    """A decoded worker advert. Endpoints are SOURCE-DERIVED — built from the datagram's
    source IP plus the advertised ports, never from anything the packet itself claims."""

    namespace: str
    worker_instance_id: str
    boot_id: str
    seq: int
    state: str
    management_port: int
    reop_port: int
    preload_port: int
    supported_reop_versions: tuple
    supported_describe_versions: tuple
    capability_digest: str
    expires_ms: int
    source_ip: str
    received_at: float

    def _endpoint(self, port: int) -> str:
        # Bracket IPv6 literals for the ZeroMQ tcp:// form.
        host = f"[{self.source_ip}]" if ":" in self.source_ip else self.source_ip
        return f"tcp://{host}:{port}"

    @property
    def management_endpoint(self) -> str:
        return self._endpoint(self.management_port)

    @property
    def reop_endpoint(self) -> str:
        return self._endpoint(self.reop_port)

    @property
    def preload_endpoint(self) -> str:
        return self._endpoint(self.preload_port)


def _port(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise DiscoveryReject("bad_type", f"{name} must be an integer")
    if not (1 <= value <= 65535):
        raise DiscoveryReject("bad_range", f"{name}={value} out of 1..65535")
    return value


def _u32_list(value, name: str) -> tuple:
    if not isinstance(value, list) or not value:
        raise DiscoveryReject("bad_type", f"{name} must be a non-empty list")
    if len(value) > MAX_VERSION_LIST_ITEMS:
        raise DiscoveryReject(
            "bad_range", f"{name} has {len(value)} entries; max is {MAX_VERSION_LIST_ITEMS}"
        )
    out = []
    for v in value:
        if type(v) is not int:
            raise DiscoveryReject("bad_type", f"{name} entries must be u32 integers")
        if not (0 <= v <= 0xFFFFFFFF):
            raise DiscoveryReject("bad_range", f"{name} entry {v} is outside u32")
        out.append(v)
    return tuple(out)


def _capability_digest(obj: dict) -> str:
    if "capability_digest" not in obj:
        raise DiscoveryReject("missing_field", "capability_digest")
    value = obj["capability_digest"]
    if not isinstance(value, str):
        raise DiscoveryReject("bad_type", "capability_digest must be a string")
    if len(value) > MAX_CAPABILITY_DIGEST_CHARS:
        raise DiscoveryReject("bad_range", "capability_digest too long")
    return value


def _str(value, name: str, maxlen: int = 128) -> str:
    if not isinstance(value, str) or not value:
        raise DiscoveryReject("bad_type", f"{name} must be a non-empty string")
    if len(value) > maxlen:
        raise DiscoveryReject("bad_range", f"{name} too long")
    return value


def encode_advert(
    *,
    namespace: str,
    worker_instance_id: str,
    boot_id: str,
    seq: int,
    state: str,
    management_port: int,
    reop_port: int,
    preload_port: int,
    supported_reop_versions=(1,),
    supported_describe_versions=(1, 2),
    capability_digest: str = "",
    expires_ms: int = int(CANDIDATE_EXPIRY_S * 1000),
) -> bytes:
    """Build a bounded discovery datagram. Raises ``ValueError`` for an invalid local field
    or if the encoded packet exceeds ``MAX_DATAGRAM``."""
    if type(seq) is not int or not (0 <= seq <= MAX_SEQ):
        raise ValueError(f"seq must be a u64 integer, got {seq!r}")
    payload = {
        "magic": FFDISC_MAGIC,
        "version": DISCOVERY_VERSION,
        "kind": ADVERT_KIND,
        "namespace": namespace,
        "worker_instance_id": worker_instance_id,
        "boot_id": boot_id,
        "seq": seq,
        "state": state,
        "management_port": management_port,
        "reop_port": reop_port,
        "preload_port": preload_port,
        "supported_reop_versions": list(supported_reop_versions),
        "supported_describe_versions": list(supported_describe_versions),
        "capability_digest": capability_digest,
        "expires_ms": expires_ms,
    }
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_DATAGRAM:
        raise ValueError(f"advert {len(data)}B exceeds MAX_DATAGRAM {MAX_DATAGRAM}")
    return data


def decode_advert(data: bytes, source_ip: str, now: Optional[float] = None) -> Advert:
    """Parse and STRICTLY validate a datagram. Every failure raises ``DiscoveryReject`` with
    a stable code — the browser drops and counts, never trusts, never dials on the raw bytes."""
    if now is None:
        now = time.monotonic()
    if len(data) > MAX_DATAGRAM:
        raise DiscoveryReject("oversize", f"{len(data)}B > {MAX_DATAGRAM}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise DiscoveryReject("bad_utf8", "not valid UTF-8")
    try:
        obj = json.loads(text)
    except (ValueError, json.JSONDecodeError):
        raise DiscoveryReject("bad_json", "not valid JSON")
    if not isinstance(obj, dict):
        raise DiscoveryReject("not_mapping", "top-level is not a JSON object")
    if obj.get("magic") != FFDISC_MAGIC:
        raise DiscoveryReject("bad_magic", repr(obj.get("magic")))
    version = obj.get("version")
    if type(version) is not int or version != DISCOVERY_VERSION:
        raise DiscoveryReject("bad_version", repr(version))
    if obj.get("kind") != ADVERT_KIND:
        raise DiscoveryReject("bad_kind", repr(obj.get("kind")))

    seq = obj.get("seq")
    if type(seq) is not int:
        raise DiscoveryReject("bad_type", "seq must be a u64 integer")
    if not (0 <= seq <= MAX_SEQ):
        raise DiscoveryReject("bad_range", f"seq={seq!r} outside u64")
    state = obj.get("state")
    if state not in VALID_STATES:
        raise DiscoveryReject("bad_state", repr(state))
    expires_ms = obj.get("expires_ms")
    if not isinstance(expires_ms, int) or isinstance(expires_ms, bool) or not (
        0 < expires_ms <= MAX_ADVERT_EXPIRES_MS
    ):
        raise DiscoveryReject("bad_range", f"expires_ms={expires_ms!r}")

    if not source_ip:
        raise DiscoveryReject("no_source", "missing datagram source address")
    try:
        parsed_source = ipaddress.ip_address(source_ip)
    except ValueError:
        raise DiscoveryReject("bad_source", repr(source_ip))

    return Advert(
        namespace=_str(obj.get("namespace"), "namespace", 64),
        worker_instance_id=_str(obj.get("worker_instance_id"), "worker_instance_id"),
        boot_id=_str(obj.get("boot_id"), "boot_id"),
        seq=seq,
        state=state,
        management_port=_port(obj.get("management_port"), "management_port"),
        reop_port=_port(obj.get("reop_port"), "reop_port"),
        preload_port=_port(obj.get("preload_port"), "preload_port"),
        supported_reop_versions=_u32_list(obj.get("supported_reop_versions"), "supported_reop_versions"),
        supported_describe_versions=_u32_list(
            obj.get("supported_describe_versions"), "supported_describe_versions"
        ),
        capability_digest=_capability_digest(obj),
        expires_ms=expires_ms,
        source_ip=str(parsed_source),
        received_at=now,
    )


@dataclass(frozen=True)
class InterfaceIPv4:
    """Selected IPv4 interface and its actual on-link subnet."""

    name: str
    address: str
    network: ipaddress.IPv4Network


def _interface_address_and_mask(name: str) -> tuple[str, str]:
    """Read one Linux/POSIX interface's IPv4 address and netmask."""
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - Windows is not a supported worker target yet
        raise OSError("per-interface IPv4 discovery requires POSIX interface ioctls") from exc

    ifreq = struct.pack("256s", name.encode("utf-8")[:15])
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            address = socket.inet_ntoa(fcntl.ioctl(probe.fileno(), 0x8915, ifreq)[20:24])
            mask = socket.inet_ntoa(fcntl.ioctl(probe.fileno(), 0x891B, ifreq)[20:24])
        except OSError as exc:
            raise OSError(f"interface {name!r} has no usable IPv4 address/netmask") from exc
    return address, mask


def resolve_ipv4_interface(
    interface: Optional[str] = None,
    *,
    group: str = DEFAULT_GROUP,
    port: int = DEFAULT_PORT,
) -> InterfaceIPv4:
    """Resolve a selected interface name/address, or the route used for the multicast group.

    The returned real netmask is load-bearing: browsers admit only datagram sources in this exact
    subnet. Merely being RFC1918/private is not enough.
    """
    names = [name for _index, name in socket.if_nameindex()]
    wanted_name = None
    wanted_ip = None
    if interface:
        if interface in names:
            wanted_name = interface
        else:
            try:
                wanted_ip = str(ipaddress.IPv4Address(interface))
            except ipaddress.AddressValueError as exc:
                raise OSError(f"unknown IPv4 discovery interface {interface!r}") from exc
    else:
        # Ask the kernel which local address routes to the accepted multicast group. This opens no
        # listener and sends no packet, but callers still invoke it only after the loud warning.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((group, port))
            wanted_ip = probe.getsockname()[0]

    for name in names:
        if wanted_name is not None and name != wanted_name:
            continue
        try:
            address, mask = _interface_address_and_mask(name)
        except OSError:
            continue
        if wanted_ip is not None and address != wanted_ip:
            continue
        network = ipaddress.IPv4Interface(f"{address}/{mask}").network
        return InterfaceIPv4(name=name, address=address, network=network)
    target = wanted_name or wanted_ip or interface or "default route"
    raise OSError(f"could not resolve usable IPv4 discovery interface {target!r}")


def is_on_link(source_ip: str, networks) -> bool:
    """Return whether ``source_ip`` belongs to one of the selected interface subnets.

    This is a source-scope safety rail only. Source IPs can still be spoofed; neither the check nor
    TTL 1 authenticates the sender.
    """
    try:
        ip = ipaddress.IPv4Address(source_ip)
    except ipaddress.AddressValueError:
        return False
    if ip.is_unspecified or ip.is_multicast:
        return False
    for value in networks:
        try:
            network = value if isinstance(value, ipaddress.IPv4Network) else ipaddress.IPv4Network(value)
        except (ipaddress.AddressValueError, ipaddress.NetmaskValueError, ValueError, TypeError):
            continue
        if ip in network and ip not in (network.network_address, network.broadcast_address):
            return True
    return False


def is_local_scope(source_ip: str, on_link_networks=()) -> bool:
    """Compatibility wrapper: local means on one explicitly selected interface, not RFC1918."""
    return is_on_link(source_ip, on_link_networks)


# ── worker-side advertiser ──────────────────────────────────────────────────────────────────
@dataclass
class WorkerAdvertiser:
    """Emits periodic worker adverts on the multicast group. State/socket are injectable so
    tests drive it deterministically without real multicast. The caller MUST have already
    emitted the insecure-discovery warning (this class does not — separation of concerns)."""

    namespace: str
    management_port: int
    reop_port: int
    preload_port: int
    worker_instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    boot_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "ready"
    group: str = DEFAULT_GROUP
    port: int = DEFAULT_PORT
    ttl: int = DEFAULT_TTL
    supported_reop_versions: tuple = (1,)
    supported_describe_versions: tuple = (1, 2)
    capability_digest: str = ""
    interface_ip: Optional[str] = None
    _seq: int = 0

    def next_packet(self) -> bytes:
        """Build the next advert datagram and advance the monotonic sequence."""
        pkt = encode_advert(
            namespace=self.namespace,
            worker_instance_id=self.worker_instance_id,
            boot_id=self.boot_id,
            seq=self._seq,
            state=self.state,
            management_port=self.management_port,
            reop_port=self.reop_port,
            preload_port=self.preload_port,
            supported_reop_versions=self.supported_reop_versions,
            supported_describe_versions=self.supported_describe_versions,
            capability_digest=self.capability_digest,
        )
        self._seq += 1
        return pkt

    def make_socket(self):  # pragma: no cover - exercised only in live/integration runs
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, struct.pack("b", self.ttl))
            if self.interface_ip is not None:
                packed = socket.inet_aton(self.interface_ip)
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, packed)
                s.bind((self.interface_ip, 0))
            return s
        except BaseException:
            s.close()
            raise

    def send_once(self, sock) -> int:
        """Send one advert to the multicast group. Returns bytes sent."""
        pkt = self.next_packet()
        return sock.sendto(pkt, (self.group, self.port))
