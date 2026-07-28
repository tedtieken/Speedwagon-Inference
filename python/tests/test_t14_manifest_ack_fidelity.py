"""T14 gap-fix (review-1 must-fix / D-099 (real-remote worker-kill leg)): the
measurement manifest must record `knobs.ack_timeout_ms` VERBATIM from the real ack-timeout knob
(D-097 (shared measurement bundle)), NOT
re-read the ready-wait value. Two can-fail guards:

1. behavioural — `emit_manifest.py` records ack and ready INDEPENDENTLY (distinct in -> distinct
   out), so a manifest can never conflate them;
2. source — `run_gate.sh` feeds `--ack-timeout-ms` (both the `ff run` call AND the emit_manifest
   call) from `${ACK_TIMEOUT_MS}`, never from `${READY_WAIT_MS}` (the original mis-wiring the
   reviewer caught). This test would FAIL against the pre-gap-fix run_gate.sh.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EMIT = REPO / "tests" / "integration" / "emit_manifest.py"
RUN_GATE = REPO / "tests" / "integration" / "run_gate.sh"


def test_emit_manifest_records_ack_and_ready_independently(tmp_path):
    """Distinct ack/ready in -> distinct ack/ready out. A conflating emitter fails this."""
    subprocess.run(
        [sys.executable, str(EMIT), "--evidence", str(tmp_path), "--leg", "fidelity-probe",
         "--pass", "2", "--worker-locality", "remote",
         "--ack-timeout-ms", "12345", "--ready-wait-ms", "67890",
         "--intercept-timeout-ms", "8000"],
        check=True, cwd=str(REPO))
    m = json.loads((tmp_path / "manifest.yaml").read_text())
    assert m["knobs"]["ack_timeout_ms"] == "12345", m["knobs"]
    assert m["knobs"]["ready_wait_ms"] == "67890", m["knobs"]
    assert m["knobs"]["ack_timeout_ms"] != m["knobs"]["ready_wait_ms"]


def test_run_gate_sources_ack_timeout_from_its_own_knob_not_ready_wait():
    """Source guard: every `--ack-timeout-ms` argument in run_gate.sh (the ff run call and the
    emit_manifest call) is fed ${ACK_TIMEOUT_MS}; none is fed ${READY_WAIT_MS} (the mis-wiring)."""
    txt = RUN_GATE.read_text()
    # a distinct ACK_TIMEOUT_MS knob exists and defaults to READY_WAIT_MS (preserving behaviour)
    assert "ACK_TIMEOUT_MS" in txt
    assert re.search(r'ACK_TIMEOUT_MS="\$\{READY_WAIT_MS\}"', txt), "ack knob must default to ready-wait"
    # no --ack-timeout-ms is wired to READY_WAIT_MS anywhere
    assert not re.search(r'--ack-timeout-ms\s+"\$\{READY_WAIT_MS\}"', txt), \
        "run_gate.sh must not pass READY_WAIT_MS as the ack-timeout (the review-1 mis-wiring)"
    # every --ack-timeout-ms argument is fed from ACK_TIMEOUT_MS
    acks = re.findall(r'--ack-timeout-ms\s+"\$\{([A-Z_]+)\}"', txt)
    assert acks, "expected at least one --ack-timeout-ms argument"
    assert all(a == "ACK_TIMEOUT_MS" for a in acks), f"unexpected ack-timeout source(s): {acks}"
