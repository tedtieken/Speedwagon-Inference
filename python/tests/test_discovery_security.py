"""todo-2-33 — the SECURITY-LOUD contract (spec-v1 §5.3, AC-2/AC-9).

The human's hard requirement: LAN discovery must LOUDLY, UNMISSABLY warn that it is the easy
*insecure* path and that the right way is SSH keys — every time, before any LAN socket opens.
These tests assert the warning actually FIRES, is not suppressible, and that the secure path
emits nothing.
"""

from __future__ import annotations

import io
import json

from ff_worker import security
from ff_worker.discovery import encode_advert
from ff_worker.security import (
    INSECURE_DISCOVERY_WARNING,
    WARNING_SENTINEL,
    authorize_insecure_discovery,
    emit_insecure_warning,
    interactive_discovery_consent,
    is_loopback_endpoint,
    non_loopback_reop_warning,
)


# ── the warning FIRES and says the load-bearing things ──────────────────────────────────────
def test_insecure_warning_fires_and_names_ssh():
    buf = io.StringIO()
    emit_insecure_warning(stream=buf)
    out = buf.getvalue()
    assert WARNING_SENTINEL in out
    assert "SSH keys" in out
    assert "THE EASY PATH IS THE INSECURE PATH." in out
    assert "not authenticated" in out


def test_warning_body_is_stable_snapshot():
    # The banner text is a stable contract (may be reflowed, but the heading/risks/recommendation
    # and opt-in acknowledgement are pinned). Guard the whole body against silent softening.
    assert INSECURE_DISCOVERY_WARNING.startswith("=" * 80)
    for must in [
        "SECURITY WARNING — INSECURE LAN DISCOVERY",
        "impersonate a worker, send compute requests, read activations",
        "RECOMMENDED: SSH keys + verified host keys + explicit loopback/tunneled endpoints.",
        "Continuing only after explicit insecure-discovery consent.",
    ]:
        assert must in INSECURE_DISCOVERY_WARNING


def test_warning_goes_to_stderr_by_default(capsys):
    emit_insecure_warning()
    captured = capsys.readouterr()
    assert WARNING_SENTINEL in captured.err
    assert captured.out == ""  # never hidden on stdout / mixed with data output


class _TTYInput(io.StringIO):
    def isatty(self):
        return True


class _TTYOutput(io.StringIO):
    def isatty(self):
        return True


def test_interactive_consent_requires_open_then_danger_acknowledgement():
    inp = _TTYInput("2\n1\n")
    out = _TTYOutput()
    assert interactive_discovery_consent(input_stream=inp, output_stream=out)
    text = out.getvalue()
    assert "Secure via SSH (suggested) [default]" in text
    assert "Open discovery" in text
    assert "I understand this could be dangerous, still yes" in text
    assert text.count("Learn how to set up SSH") == 2


def test_interactive_consent_defaults_secure_and_educates():
    out = _TTYOutput()
    assert not interactive_discovery_consent(
        input_stream=_TTYInput("\n"), output_stream=out
    )
    assert "docs/adding-workers.md" in out.getvalue()
    assert "I understand this could be dangerous, still yes" not in out.getvalue()


def test_interactive_page_two_keeps_ssh_escape_hatch():
    out = _TTYOutput()
    assert not interactive_discovery_consent(
        input_stream=_TTYInput("2\n2\n"), output_stream=out
    )
    assert "docs/adding-workers.md" in out.getvalue()


def test_non_tty_refuses_without_flag_and_flag_is_headless_consent():
    refused = io.StringIO()
    assert not authorize_insecure_discovery(
        explicit_flag=False,
        interactive_invocation=True,
        input_stream=io.StringIO(),
        output_stream=refused,
    )
    assert "--insecure-discovery" in refused.getvalue()

    accepted = io.StringIO()
    assert authorize_insecure_discovery(
        explicit_flag=True,
        interactive_invocation=True,
        input_stream=io.StringIO(),
        output_stream=accepted,
    )
    assert accepted.getvalue() == ""


# ── non-loopback REOP warning (spec-v1 R6) ──────────────────────────────────────────────────
def test_is_loopback_endpoint_ipv4_ipv6_and_exact_localhost():
    assert is_loopback_endpoint("ipc:///tmp/ff/x.sock")
    assert is_loopback_endpoint("tcp://127.0.0.1:5556")
    assert is_loopback_endpoint("tcp://127.255.1.9:5556")
    assert is_loopback_endpoint("tcp://localhost:5556")
    assert is_loopback_endpoint("tcp://LOCALHOST:5556")
    assert is_loopback_endpoint("tcp://[::1]:5556")
    for exposed_or_malformed in (
        "tcp://*:5556",
        "tcp://0.0.0.0:5556",
        "tcp://expert-box.example:5556",
        "tcp://127.attacker.example:5556",
        "tcp://127.0.0.1.attacker.example:5556",
        "tcp://localhost.attacker.example:5556",
        "tcp://localhost.:5556",
        "tcp://[::2]:5556",
        "tcp://[::1",
    ):
        assert not is_loopback_endpoint(exposed_or_malformed), exposed_or_malformed


def test_non_loopback_reop_warning_fires():
    buf = io.StringIO()
    non_loopback_reop_warning("tcp://0.0.0.0:5556", stream=buf)
    out = buf.getvalue()
    assert "NON-LOOPBACK REOP BIND" in out
    assert "tcp://0.0.0.0:5556" in out
    assert "SSH tunnel" in out


# ── secure path emits NOTHING; packet leaks nothing ─────────────────────────────────────────
def test_advert_packet_carries_no_identity_secrets():
    data = encode_advert(namespace="default", worker_instance_id="wi", boot_id="b", seq=0,
                         state="ready", management_port=1, reop_port=2, preload_port=3)
    obj = json.loads(data.decode())
    # a worker_instance_id is a dedupe id, explicitly NOT authenticated; no keys/paths/model here
    for banned in ("private_key", "signature", "shard_root", "head_path", "model_identity",
                   "hostname", "username"):
        assert banned not in obj


def test_instance_id_persists(tmp_path):
    p = tmp_path / "worker_instance_id"
    a = security.load_or_create_instance_id(p)
    b = security.load_or_create_instance_id(p)
    assert a == b and len(a) == 32  # stable across calls (survives restart)
