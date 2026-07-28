"""todo-2-33 — the SECURITY-LOUD layer for zero-config discovery.

The human mandate (seed.md, non-negotiable): LAN auto-discovery is the EASY *and INSECURE*
onboarding path. Running it MUST loudly, unmissably warn — every time, before any LAN socket
is opened — that the RIGHT way is SSH keys + explicit authenticated endpoints. This module
owns that warning and the small identity/endpoint helpers around it.

Design rules (spec-v1 §5.3):
  * The warning prints to STDERR unconditionally — even when stderr is not a TTY and even
    when color is disabled — and is NOT suppressible by quiet/log-level. It is a first-class
    deliverable, not a footnote.
  * The banner text is STABLE (snapshot-tested); wrapping may adapt but the all-caps heading,
    the risks, the recommended SSH path, and the explicit-opt-in acknowledgement do not drift.
  * A discovery ``worker_instance_id`` is a dedupe id only — NEVER proof of identity. There is
    no authentication in v0.1; that is the booked debt TD-W2-5 (Phase D).
"""

from __future__ import annotations

import ipaddress
import os
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

# ── the stable warning body (snapshot-tested; see test_discovery_security.py) ──────────────
_RULE = "=" * 80

INSECURE_DISCOVERY_WARNING = "\n".join(
    [
        _RULE,
        "SECURITY WARNING — INSECURE LAN DISCOVERY",
        "This mode trusts every device on the local network. Discovery adverts and REOP",
        "endpoints are not authenticated; traffic is not encrypted. A LAN host may",
        "impersonate a worker, send compute requests, read activations, or disrupt the swarm.",
        "THE EASY PATH IS THE INSECURE PATH.",
        "RECOMMENDED: SSH keys + verified host keys + explicit loopback/tunneled endpoints.",
        "Continuing only after explicit insecure-discovery consent.",
        _RULE,
    ]
)

# The single sentinel every warning line carries — assert on THIS in tests so the exact
# wording can evolve without breaking the "the warning fired" contract.
WARNING_SENTINEL = "SECURITY WARNING — INSECURE LAN DISCOVERY"


def emit_insecure_warning(stream=None) -> None:
    """Print the insecure-discovery banner to stderr, unconditionally.

    Called BEFORE any discovery socket is opened, on both the worker and the head
    (``ff discover`` / ``ff swarm discover``). Deliberately uses a raw stderr write, not the
    logging module, so no log-level or quiet flag can swallow it.
    """
    out = stream if stream is not None else sys.stderr
    out.write(INSECURE_DISCOVERY_WARNING + "\n")
    out.flush()


def is_loopback_endpoint(endpoint: str) -> bool:
    """True if a ZeroMQ endpoint is loopback/IPC (safe to bind without the REOP warning).

    ``ipc://`` is same-host by construction. A ``tcp://`` host is loopback only when it is
    exactly ``localhost`` (case-insensitive) or parses as an IPv4/IPv6 address whose
    :attr:`ipaddress.ip_address.is_loopback` property is true. Wildcards, lookalike hostnames,
    malformed endpoints, and routable addresses are not loopback.
    """
    ep = (endpoint or "").strip()
    if ep.startswith("ipc://"):
        return True
    try:
        parsed = urlsplit(ep)
        if parsed.scheme != "tcp" or parsed.username is not None or parsed.password is not None:
            return False
        host = parsed.hostname
        # Accessing ``port`` validates brackets and the numeric port without treating a malformed
        # endpoint as safe. A missing port is not a usable REOP endpoint either.
        if host is None or parsed.port is None:
            return False
    except ValueError:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


NON_LOOPBACK_REOP_WARNING_HEADING = "SECURITY WARNING — NON-LOOPBACK REOP BIND"


def non_loopback_reop_warning(endpoint: str, stream=None) -> None:
    """Warn (loudly, to stderr) when a REOP/management/preload socket binds to a non-loopback
    address, exposing UNAUTHENTICATED, UNENCRYPTED plaintext activations on the network.

    This is an unconditional WARNING, not a refusal or a separate acknowledgement prompt
    (spec-v1 R6 / D-282 (non-loopback REOP warn)). ``swarm.yaml`` v0v4 ships remote
    ``tcp://*`` REOP as a first-class deployment, so a hard refusal would break existing
    remote runs. The secure path is SSH tunnels to loopback binds.
    """
    out = stream if stream is not None else sys.stderr
    out.write(
        "\n".join(
            [
                _RULE,
                NON_LOOPBACK_REOP_WARNING_HEADING,
                f"  {endpoint}",
                "REOP is not authenticated or encrypted. A non-loopback bind lets any LAN host",
                "connect and read/inject model activations. RECOMMENDED: bind to 127.0.0.1 and",
                "reach the worker over an SSH tunnel with a verified host key.",
                _RULE,
                "",
            ]
        )
    )
    out.flush()


SSH_EDUCATION_PATH = "docs/adding-workers.md"


def _show_ssh_education(stream) -> None:
    stream.write(
        "Secure setup: use SSH keys, verify and pin worker host keys, bind REOP to loopback, "
        "and forward the ports. See docs/adding-workers.md.\n"
    )
    stream.flush()


def interactive_discovery_consent(*, input_stream=None, output_stream=None) -> bool:
    """Run the binding two-page TTY consent flow.

    Returns true only after the operator deliberately selects Open discovery on Page 1 and the
    danger acknowledgement on Page 2. Every other choice, empty input, malformed input, or EOF
    fails closed. SSH education is available on both pages.
    """
    inp = input_stream if input_stream is not None else sys.stdin
    out = output_stream if output_stream is not None else sys.stderr

    out.write(
        "Open LAN discovery?\n"
        "  1. Secure via SSH (suggested) [default]\n"
        "  2. Open discovery\n"
        "  3. Learn how to set up SSH\n"
        "Select [1]: "
    )
    out.flush()
    try:
        first = inp.readline()
    except (OSError, KeyboardInterrupt):
        return False
    if first == "":
        return False
    first = first.strip()
    if first in ("", "1"):
        _show_ssh_education(out)
        return False
    if first == "3":
        _show_ssh_education(out)
        return False
    if first != "2":
        out.write("Invalid selection; refusing insecure discovery.\n")
        out.flush()
        return False

    out.write(
        "Open discovery trusts the LAN and exposes unauthenticated, unencrypted endpoints.\n"
        "  1. I understand this could be dangerous, still yes\n"
        "  2. Learn how to set up SSH\n"
        "Select: "
    )
    out.flush()
    try:
        second = inp.readline()
    except (OSError, KeyboardInterrupt):
        return False
    if second == "":
        return False
    second = second.strip()
    if second == "2":
        _show_ssh_education(out)
        return False
    if second != "1":
        out.write("Insecure discovery not authorized.\n")
        out.flush()
        return False
    return True


def authorize_insecure_discovery(
    *,
    explicit_flag: bool,
    interactive_invocation: bool,
    input_stream=None,
    output_stream=None,
) -> bool:
    """Resolve TTY consent without weakening the headless contract.

    An interactive invocation always uses the two-page flow. Non-TTY/piped use proceeds only
    when ``--insecure-discovery`` was explicit; that flag is the machine-readable Page-2 consent.
    Worker secure startup passes neither condition and remains completely silent.
    """
    inp = input_stream if input_stream is not None else sys.stdin
    out = output_stream if output_stream is not None else sys.stderr
    is_tty = bool(getattr(inp, "isatty", lambda: False)()) and bool(
        getattr(out, "isatty", lambda: False)()
    )
    if is_tty and interactive_invocation:
        return interactive_discovery_consent(input_stream=inp, output_stream=out)
    if explicit_flag:
        return True
    out.write(
        "LAN discovery is INSECURE and requires interactive consent on a TTY or explicit "
        "--insecure-discovery for non-interactive use. The secure path is SSH keys + explicit "
        "loopback/tunneled endpoints.\n"
    )
    out.flush()
    return False


def _instance_id_path() -> Path:
    base = os.environ.get("FF_STATE_DIR") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "ff"
    )
    return Path(base) / "worker_instance_id"


def load_or_create_instance_id(path=None) -> str:
    """Return this worker's persisted random ``worker_instance_id``, creating it once.

    A dedupe/UX id only — NOT authenticated (spec-v1 R7 / D-283 (worker_instance_id now)). It is the natural slot a
    future signed-advert identity key (Phase D) will bind to, but on its own it proves
    nothing. Generated once and persisted so a worker keeps a stable id across restarts
    (restarts are told apart by the per-process ``boot_id``, not this).
    """
    p = Path(path) if path is not None else _instance_id_path()
    try:
        existing = p.read_text().strip()
        if existing:
            return existing
    except OSError:
        pass
    new_id = uuid.uuid4().hex
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new_id + "\n")
    except OSError:
        # Non-persistable environment (read-only FS): fall back to an ephemeral id. Still a
        # valid dedupe id for this process; it just won't survive a restart.
        pass
    return new_id
