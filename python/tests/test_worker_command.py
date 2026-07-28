"""todo-2-33 — `ff worker` command routing + `ff-worker` shim parity + no-discovery default
(spec-v1 §2, AC-1/AC-2).
"""

from __future__ import annotations

import ipaddress
import socket
from types import SimpleNamespace

import pytest

import ff.cli as ffcli
import ff_worker.cli as wcli
from ff_worker.discovery import InterfaceIPv4


def _interface_info():
    return InterfaceIPv4(
        name="eth-test",
        address="expert-box.example",
        network=ipaddress.IPv4Network("expert-box.example/24"),
    )


def _run_ff(argv):
    try:
        return ffcli.main(argv)
    except SystemExit as e:  # argparse --help / error paths
        return e.code


def _run_worker(argv):
    try:
        return wcli.main(argv)
    except SystemExit as e:
        return e.code


def _worker_cfg(*, endpoint_scheme="tcp"):
    if endpoint_scheme == "ipc":
        endpoints = [f"ipc:///tmp/ff-test-{name}.sock" for name in ("management", "reop", "preload")]
    else:
        endpoints = [f"tcp://127.0.0.1:{port}" for port in (5555, 5556, 5557)]
    return SimpleNamespace(
        worker_box_name="box-a",
        management_endpoint=endpoints[0],
        reop_endpoint=endpoints[1],
        preload_endpoint=endpoints[2],
    )


def _install_worker_start_fakes(monkeypatch, cfg, events):
    monkeypatch.setattr("ff_worker.startup.worker_config_from_swarm", lambda _path, _node: cfg)
    monkeypatch.setattr(
        "ff_worker.bindings.diagnose_bindings",
        lambda _cfg: SimpleNamespace(overall="pass"),
    )

    class _Receiver:
        def __init__(self, actual_cfg):
            assert actual_cfg is cfg
            events.append("receiver-init")

        def load(self):
            events.append("load")

        def bind(self):
            events.append("bind")

        def serve_forever(self):
            events.append("serve")

        def request_stop(self):
            events.append("stop")

        def close(self):
            events.append("close")

    monkeypatch.setattr("ff_worker.receiver.Receiver", _Receiver)
    monkeypatch.setattr(wcli.signal, "signal", lambda *_args: None)


# ── `ff worker` delegates to the ff-worker implementation ───────────────────────────────────
def test_ff_worker_delegates(monkeypatch):
    seen = {}

    def fake_worker_main(argv):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr("ff_worker.cli.main", fake_worker_main)
    rc = ffcli.main(["worker", "--from-swarm", "s.yaml", "--as", "n"])
    assert rc == 0
    assert seen["argv"] == ["--from-swarm", "s.yaml", "--as", "n"]


def test_ff_worker_diagnose_bindings_forwarded(monkeypatch):
    seen = {}
    monkeypatch.setattr("ff_worker.cli.main", lambda argv: seen.setdefault("argv", argv) or 0)
    ffcli.main(["worker", "diagnose-bindings", "--from-swarm", "s.yaml", "--as", "n"])
    assert seen["argv"][0] == "diagnose-bindings"


# ── flags-only ff-worker stays deferred (compat behavior unchanged) ─────────────────────────
def test_worker_flags_only_still_deferred(capsys):
    assert _run_worker([]) == 2
    assert "deferred" in capsys.readouterr().err.lower()


def test_worker_paired_flags_required():
    # --from-swarm without --as still errors (argparse exit 2), behavior preserved
    assert _run_worker(["--from-swarm", "s.yaml"]) == 2


def test_removed_allow_insecure_reop_flag_is_rejected(capsys):
    assert _run_worker(["--allow-insecure-reop"]) == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_worker_discovery_interface_reaches_startup(monkeypatch):
    seen = {}

    def run(path, node, **kwargs):
        seen.update(path=path, node=node, **kwargs)
        return 0

    monkeypatch.setattr(wcli, "_run_from_swarm", run)
    assert _run_worker([
        "--from-swarm", "s.yaml", "--as", "node-a", "--insecure-discovery",
        "--discovery-interface", "lab0", "--discovery-namespace", "cluster-a",
    ]) == 0
    assert seen["discovery_interface"] == "lab0"
    assert seen["namespace"] == "cluster-a"
    assert seen["insecure_discovery"] is True


@pytest.mark.parametrize(
    "discovery_args",
    [
        ["--insecure-discovery"],
        ["--discovery-interface", "lab0"],
        ["--discovery-namespace", "default"],
    ],
)
def test_diagnose_bindings_rejects_discovery_flags(monkeypatch, discovery_args, capsys):
    monkeypatch.setattr(
        wcli, "_diagnose_bindings", lambda *_a, **_k: pytest.fail("diagnose should not run")
    )
    rc = _run_worker([
        "diagnose-bindings", "--from-swarm", "s.yaml", "--as", "node-a", *discovery_args,
    ])
    assert rc == 2
    assert "does not accept discovery flags" in capsys.readouterr().err


# ── AC-2: no insecure flag ⇒ real valid start, no discovery/advertiser/warning ──────────────
@pytest.mark.parametrize("endpoint_scheme", ["tcp", "ipc"])
def test_secure_configured_start_is_silent_and_never_advertises(monkeypatch, endpoint_scheme):
    events = []
    cfg = _worker_cfg(endpoint_scheme=endpoint_scheme)
    _install_worker_start_fakes(monkeypatch, cfg, events)
    monkeypatch.setattr(
        "ff_worker.security.emit_insecure_warning", lambda: events.append("insecure-warning")
    )
    monkeypatch.setattr(
        "ff_worker.security.non_loopback_reop_warning",
        lambda _endpoint: events.append("non-loopback-warning"),
    )
    monkeypatch.setattr(wcli, "_prepare_advertiser", lambda *_a, **_k: events.append("prepare"))
    monkeypatch.setattr(wcli, "_start_advertiser", lambda *_a, **_k: events.append("advertiser"))

    assert _run_worker(["--from-swarm", "s.yaml", "--as", "node-a"]) == 0
    assert events == ["receiver-init", "load", "bind", "serve", "close"]


def test_insecure_worker_warning_precedes_interface_probe_bind_and_advertiser(monkeypatch):
    events = []
    cfg = _worker_cfg(endpoint_scheme="tcp")
    _install_worker_start_fakes(monkeypatch, cfg, events)
    monkeypatch.setattr(
        "ff_worker.security.authorize_insecure_discovery",
        lambda **_kwargs: events.append("consent") or True,
    )
    monkeypatch.setattr(
        "ff_worker.security.emit_insecure_warning", lambda: events.append("insecure-warning")
    )
    monkeypatch.setattr(
        "ff_worker.security.load_or_create_instance_id", lambda: "worker-instance"
    )

    def resolve(interface):
        assert interface == "lab0"
        events.append("interface-probe")
        return _interface_info()

    def start(advertiser):
        assert advertiser.interface_ip == "expert-box.example"
        events.append("advertiser")
        return advertiser

    monkeypatch.setattr("ff_worker.discovery.resolve_ipv4_interface", resolve)
    monkeypatch.setattr(wcli, "_start_advertiser", start)

    assert _run_worker([
        "--from-swarm", "s.yaml", "--as", "node-a", "--insecure-discovery",
        "--discovery-interface", "lab0",
    ]) == 0
    assert events == [
        "consent", "insecure-warning", "interface-probe", "receiver-init", "load", "bind",
        "advertiser", "serve", "close",
    ]


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "ipc:///tmp/ff-worker.sock",
        "127.0.0.1:5555",
        "tcp://127.0.0.1",
        "tcp://127.0.0.1:notaport",
        "tcp://127.0.0.1:0",
        "tcp://127.0.0.1:65536",
        "tcp://user@127.0.0.1:5555",
    ],
)
def test_insecure_worker_rejects_unadvertisable_endpoint_before_probe_or_bind(
    monkeypatch, capsys, bad_endpoint
):
    events = []
    cfg = _worker_cfg(endpoint_scheme="tcp")
    cfg.management_endpoint = bad_endpoint
    _install_worker_start_fakes(monkeypatch, cfg, events)
    monkeypatch.setattr(
        "ff_worker.discovery.resolve_ipv4_interface",
        lambda *_a, **_k: pytest.fail("interface probe must not run"),
    )
    monkeypatch.setattr(
        "ff_worker.security.authorize_insecure_discovery", lambda **_kwargs: True
    )

    rc = _run_worker([
        "--from-swarm", "s.yaml", "--as", "node-a", "--insecure-discovery",
    ])
    assert rc == 1
    assert bad_endpoint in capsys.readouterr().err
    assert events == []


# ── head discovery CLI: interface plumbing + explicit insecure opt-in ───────────────────────
# todo-2-35 family tree: discovery lives ONLY under `ff swarm discover` (the top-level `ff discover`
# flat spelling was retired; the family tree is the compatibility surface).
@pytest.mark.parametrize(
    "argv",
    [
        ["swarm", "discover"],
    ],
)
def test_head_discovery_interface_reaches_service(monkeypatch, argv):
    seen = {}

    def run_discover(**kwargs):
        seen.update(kwargs)
        return 0

    monkeypatch.setattr("ff.swarm_discover.run_discover", run_discover)
    assert ffcli.main([
        *argv, "--insecure-discovery", "--discovery-interface", "lab0",
    ]) == 0
    assert seen["interface"] == "lab0"
    assert seen["insecure"] is True


def test_swarm_discover_requires_insecure_flag(capsys):
    rc = ffcli.main(["swarm", "discover"])
    assert rc == 2
    assert "INSECURE" in capsys.readouterr().err


def test_swarm_discover_warns_then_lists(monkeypatch, capsys):
    # inject a socket-less run via ff.swarm_discover.run_discover's test seams
    from ff import swarm_discover

    class _NoSock:
        def recvfrom(self, n):
            raise __import__("socket").timeout()

        def close(self):
            pass

    t = {"n": 0.0}

    def clock():
        t["n"] += 0.6
        return t["n"]

    rc = swarm_discover.run_discover(
        insecure=True,
        seconds=1.0,
        sock=_NoSock(),
        clock=clock,
        interface_info=_interface_info(),
    )
    err = capsys.readouterr()
    assert rc == 0
    assert "SECURITY WARNING — INSECURE LAN DISCOVERY" in err.err  # warning fired before listen


def test_browse_socket_joins_only_selected_interface(monkeypatch):
    from ff import swarm_discover

    made = []

    class _Socket:
        def __init__(self):
            self.options = []
            self.bound = None
            self.timeout = None
            made.append(self)

        def setsockopt(self, level, option, value):
            self.options.append((level, option, value))

        def bind(self, address):
            self.bound = address

        def settimeout(self, value):
            self.timeout = value

        def close(self):
            pass

    monkeypatch.setattr(swarm_discover.socket, "socket", lambda *args: _Socket())
    opened = swarm_discover._open_browse_socket(
        "239.255.70.70", 8916, "expert-box.example"
    )
    packed = socket.inet_aton("expert-box.example")
    assert opened.bound == ("", 8916)
    assert (socket.IPPROTO_IP, socket.IP_MULTICAST_IF, packed) in opened.options
    memberships = [
        value
        for level, option, value in opened.options
        if level == socket.IPPROTO_IP and option == socket.IP_ADD_MEMBERSHIP
    ]
    assert len(memberships) == 1
    assert memberships[0].endswith(packed)


def test_swarm_discover_warning_mechanically_precedes_socket_open(monkeypatch):
    from ff import swarm_discover

    events = []

    class _NoSock:
        def recvfrom(self, _size):
            raise __import__("socket").timeout()

        def close(self):
            events.append("close")

    def warning():
        events.append("warning")

    def resolve_interface(interface, *, group, port):
        assert interface is None
        assert group == "239.255.70.70"
        assert port == 8916
        events.append("resolver")
        return _interface_info()

    def open_socket(group, port, interface_ip):
        assert group == "239.255.70.70"
        assert port == 8916
        assert interface_ip == "expert-box.example"
        events.append("socket")
        return _NoSock()

    tick = iter((0.0, 0.0, 0.6, 1.2, 1.2))
    monkeypatch.delenv("FF_DISCOVERY_INTERFACE", raising=False)
    monkeypatch.setattr(swarm_discover, "emit_insecure_warning", warning)
    monkeypatch.setattr(swarm_discover, "resolve_ipv4_interface", resolve_interface)
    monkeypatch.setattr(swarm_discover, "_open_browse_socket", open_socket)
    rc = swarm_discover.run_discover(
        insecure=True,
        seconds=1.0,
        clock=lambda: next(tick),
    )
    assert rc == 0
    assert events[:3] == ["warning", "resolver", "socket"]
