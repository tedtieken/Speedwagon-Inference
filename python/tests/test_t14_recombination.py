"""T14 §7.1 — Receiver-local recombination order (determinism sweep).

Upstream: v0_test_plan_v0_v6 §7.1.1 (>=3-lane bit-identity across 100 runs) + §7.1.2
(placement-plan declaration order independent of lexical lane_name order), with the
REQUIRED calibration guard run FIRST.

Packet decisions (todo-14 spec-arch-hld):
- D4 — synthetic elementwise Expert Backend fixtures (``_ScaleBackend``/``_ScaleLane``),
  injected as lanes into a real ``Receiver`` (todo-6 test-42/52 template extended);
  pure-torch elementwise kernel ``out = weight * input * lane_scale`` — NO matmul/BLAS,
  so any byte mismatch is unambiguously accumulation order (spec §7.1.1 methodology).
- D5 — fp32 calibration reality. Our wire/accumulation dtype is fp32, NOT the spec's
  bf16 examples. The spec's own ``[1e4, -1e4, 1.0]`` is EXACTLY representable through all
  orderings in fp32 (1e4 + 1.0 is exact) and COLLAPSES — a "pass" would then be vacuous.
  So the calibration guard runs FIRST and walks a scale ladder until the orderings are
  distinguishable; the spec-example collapse is recorded (SPEC_ISSUES SI-010 candidate).
- PN-6 / lesson-20 guard-liveness: every real assertion is paired with a buggy-order
  can-fail proof (completion-order for 7.1.1, lexical-order for 7.1.2) that DOES diverge,
  so the passing assertion is not vacuous.

Evidence: when ``T14_RECOMB_OUT`` is set, the calibration record + results are written
there (P1 dev box, P3 the-reference-workstation -> platform/recombination-{devbox,the-reference-workstation}.yaml).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time

import numpy as np
import torch

from ff_worker.receiver import Receiver, ReceiverConfig
from ff_worker.validation import ComputeRequest
from ff_worker.wire import DTYPE_FP32, VERB_EXPERT_COMPUTE
from _worker_helpers import make_header

LAYER = 1
HIDDEN = 4

# --- the fp32 scale ladder (D5) ---------------------------------------------
# Rung 0 is the spec's own bf16-era example; rungs escalate until BOTH calibration
# conditions hold in fp32. Each rung is (role1_scale, role2_scale, role3_scale).
SCALE_LADDER = [
    ("spec-example [1e4,-1e4,1.0]", (1e4, -1e4, 1.0)),
    ("D5 [1e8,-1e8,1.2345678]", (1e8, -1e8, 1.2345678)),
    ("signed 2^24-span [16777216,-16777207,1.5]", (16777216.0, -16777207.0, 1.5)),
]


# --- synthetic elementwise backend / lane (D4) ------------------------------


class _ScaleBackend:
    """Deterministic elementwise kernel: out += weight * input * lane_scale.

    Pure torch elementwise ops (no matmul, no BLAS reduction) so the math is
    bitwise deterministic and any output-byte difference is accumulation order.
    """

    def __init__(self, layer, expert, lane_scale, *, inject_delay=False):
        self._le = [(layer, expert)]
        self.lane_scale = float(lane_scale)
        self.inject_delay = inject_delay

    def describe(self):
        from ff_backends import BackendDescription
        return BackendDescription("scale-synth", "fp32", ["none"], list(self._le), 0)

    def ready(self):
        return True

    def load(self):
        pass

    def shutdown(self):
        pass

    def compute(self, activation, token_idx, expert_id, weight, layer_idx, out):
        # randomized completion-delay injection (spec §7.1.1): a completion-order
        # accumulator would then vary; a declaration-order one must not.
        if self.inject_delay:
            time.sleep(random.uniform(0.0, 0.0005))
        out.zero_()
        rows = token_idx.to(torch.int64)
        act = activation.index_select(0, rows).to(out.dtype)          # [n_assign, hidden]
        contrib = act * weight.to(out.dtype).unsqueeze(1) * self.lane_scale
        out.index_add_(0, rows, contrib)


class _ScaleLane:
    def __init__(self, name, layer, expert, lane_scale, *, inject_delay=False):
        self.name = name
        self.backend = _ScaleBackend(layer, expert, lane_scale, inject_delay=inject_delay)

    def ready(self):
        return True

    def load(self):
        pass

    def shutdown(self):
        pass

    def compute_into(self, activation, token_idx, expert_id, weight, layer_idx, out):
        self.backend.compute(activation, token_idx, expert_id, weight, layer_idx, out)


def _receiver(lanes):
    cfg = ReceiverConfig(
        management_endpoint="ipc:///tmp/na-m", reop_endpoint="ipc:///tmp/na-r",
        preload_endpoint="ipc:///tmp/na-p", worker_box_name="b", model_identity="m",
        hidden_size=HIDDEN, ffn_intermediate_size=HIDDEN + 1, activation_fn="silu",
        activation_dtype_name="fp32", activation_dtype_code=DTYPE_FP32,
        weight_dtype_or_quant="f16", n_routed_experts_per_layer=8,
        n_shared_experts_per_layer=0, router_top_k=8, n_layers=3, moe_layers=(1,),
        max_tokens_per_request=8, max_assignments_per_request=64, max_preload_experts=64,
        reop_timeout_ms=1000, lanes=lanes)
    r = Receiver(cfg)
    r.load()
    return r


def _req():
    """One token routed to experts [0,1,2] with unit weights; activation all ones."""
    hdr = make_header(verb=VERB_EXPERT_COMPUTE, activation_dtype=DTYPE_FP32, n_tokens=1,
                      hidden_dim=HIDDEN, n_assignments=3, layer_idx=LAYER)
    return ComputeRequest(
        header=hdr,
        activation=torch.ones(1, HIDDEN, dtype=torch.float32),
        token_idx=torch.tensor([0, 0, 0], dtype=torch.int32),
        expert_id=torch.tensor([0, 1, 2], dtype=torch.int32),
        weight=torch.ones(3, dtype=torch.float32),
        frames=[])


def _sha(out):
    return hashlib.sha256(out.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _fp32_order(scales):
    """Reduce a scale sequence in the given order through fp32 (the accumulation model)."""
    acc = np.float32(0.0)
    for s in scales:
        acc = np.float32(acc + np.float32(s))
    return float(acc)


# --- calibration guard (D5) — runs FIRST, walks the ladder ------------------


def _calibrate():
    """Return (rung_label, scales, record[]). Picks the first ladder rung where BOTH
    fp32 calibration conditions hold:
      (a) declaration order for Placement A == Placement B (trivially true: same scales), AND
      (b) >=1 lexical order differs from declaration AND the two lexical orders differ.
    The spec-example collapse is recorded honestly (SI-010 candidate)."""
    record = []
    chosen = None
    for label, (s1, s2, s3) in SCALE_LADDER:
        decl = _fp32_order((s1, s2, s3))         # role1,role2,role3
        lexA = _fp32_order((s2, s3, s1))         # placement A lexical: role2,role3,role1
        lexB = _fp32_order((s1, s3, s2))         # placement B lexical: role1,role3,role2
        cond_a = (decl != lexA) or (decl != lexB)
        cond_b = lexA != lexB
        record.append({"rung": label, "scales": [s1, s2, s3],
                       "decl": decl, "lexA": lexA, "lexB": lexB,
                       "cond_one_lexical_differs": bool(cond_a),
                       "cond_lexicals_differ": bool(cond_b),
                       "distinguishable": bool(cond_a and cond_b)})
        if cond_a and cond_b and chosen is None:
            chosen = (label, (s1, s2, s3))
    assert chosen is not None, f"fp32 calibration ladder exhausted (collapse): {record}"
    return chosen[0], chosen[1], record


def _emit(payload):
    out = os.environ.get("T14_RECOMB_OUT")
    if not out:
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    payload = dict(payload)
    payload["platform"] = {"machine": platform.machine(), "node": platform.node(),
                           "processor": platform.processor()}
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)


# --- 7.1.1 : >=3-lane bit-identity across 100 runs --------------------------


def test_7_1_1_three_lane_bit_identity_100_runs():
    label, (s1, s2, s3), cal = _calibrate()
    assert "spec-example" not in label, "spec example should NOT be the chosen (fp32-distinguishable) rung"
    # 3 lanes, one expert each, declaration order role1,role2,role3.
    lanes = [_ScaleLane("role1", LAYER, 0, s1, inject_delay=True),
             _ScaleLane("role2", LAYER, 1, s2, inject_delay=True),
             _ScaleLane("role3", LAYER, 2, s3, inject_delay=True)]
    r = _receiver(lanes)
    hashes = set()
    val = None
    for _ in range(100):
        out = r._recombine(_req())
        hashes.add(_sha(out))
        val = float(out[0, 0].item())
    assert len(hashes) == 1, f"non-deterministic recombination: {len(hashes)} distinct hashes"
    # correctness cross-check: declaration-order fp32 reduction
    assert val == _fp32_order((s1, s2, s3)), (val, _fp32_order((s1, s2, s3)))
    _emit({"test": "7.1.1", "chosen_rung": label, "scales": [s1, s2, s3],
           "n_runs": 100, "distinct_hashes": len(hashes), "output_value": val,
           "calibration_ladder": cal, "verdict": "PASS"})


def test_7_1_1_completion_order_can_fail():
    """Guard-liveness (PN-6): a completion-order accumulator DOES vary under delay
    injection — proving the declaration-order assertion above is not vacuous."""
    _label, (s1, s2, s3), _cal = _calibrate()
    lanes = [_ScaleLane("role1", LAYER, 0, s1, inject_delay=True),
             _ScaleLane("role2", LAYER, 1, s2, inject_delay=True),
             _ScaleLane("role3", LAYER, 2, s3, inject_delay=True)]
    r = _receiver(lanes)

    def _buggy_completion_order(req):
        """Accumulate lanes in RANDOMIZED completion order (the bug §7.1.1 targets)."""
        n = req.header.n_tokens
        out = torch.zeros(n, HIDDEN, dtype=torch.float32)
        partial = torch.zeros_like(out)
        shuffled = list(r.cfg.lanes)
        random.shuffle(shuffled)
        for lane in shuffled:
            owned = {e for (l, e) in lane.backend.describe().loaded_experts if l == LAYER}
            allowed = torch.tensor(sorted(owned) or [-1], dtype=torch.int32)
            mask = torch.isin(req.expert_id, allowed)
            if not bool(mask.any()):
                continue
            lane.compute_into(req.activation, req.token_idx[mask], req.expert_id[mask],
                              req.weight[mask], LAYER, partial)
            out += partial
        return out

    hashes = {_sha(_buggy_completion_order(_req())) for _ in range(100)}
    assert len(hashes) > 1, "buggy completion-order accumulator did NOT vary — scales not order-sensitive"


# --- 7.1.2 : declaration order independent of lexical lane_name order --------


def test_7_1_2_lexical_vs_declaration():
    label, (s1, s2, s3), cal = _calibrate()
    # Placement A: role1=zebra, role2=alpha, role3=mango (declaration role1,role2,role3).
    A = [_ScaleLane("zebra", LAYER, 0, s1), _ScaleLane("alpha", LAYER, 1, s2),
         _ScaleLane("mango", LAYER, 2, s3)]
    # Placement B: role1=alpha, role2=zebra, role3=mango (declaration role1,role2,role3).
    B = [_ScaleLane("alpha", LAYER, 0, s1), _ScaleLane("zebra", LAYER, 1, s2),
         _ScaleLane("mango", LAYER, 2, s3)]
    outA = _receiver(A)._recombine(_req())
    outB = _receiver(B)._recombine(_req())
    assert _sha(outA) == _sha(outB), "declaration-order recombination differs across lexical namings"

    # can-fail (PN-6): a lexical-name-sort accumulator diverges A vs B (calibration proved it).
    def _buggy_lexical(lanes):
        n = 1
        out = torch.zeros(n, HIDDEN, dtype=torch.float32)
        partial = torch.zeros_like(out)
        req = _req()
        for lane in sorted(lanes, key=lambda ln: ln.name):   # THE BUG: sort by name
            owned = {e for (l, e) in lane.backend.describe().loaded_experts if l == LAYER}
            allowed = torch.tensor(sorted(owned) or [-1], dtype=torch.int32)
            mask = torch.isin(req.expert_id, allowed)
            lane.compute_into(req.activation, req.token_idx[mask], req.expert_id[mask],
                              req.weight[mask], LAYER, partial)
            out += partial
        return out
    assert _sha(_buggy_lexical(A)) != _sha(_buggy_lexical(B)), \
        "lexical-order bug did NOT diverge across placements — test would be vacuous"

    _emit({"test": "7.1.2", "chosen_rung": label, "scales": [s1, s2, s3],
           "declaration_order_A_eq_B": True, "lexical_bug_diverges": True,
           "calibration_ladder": cal, "verdict": "PASS"})


def test_spec_example_collapses_in_fp32():
    """SI-010 candidate: the spec's own [1e4,-1e4,1.0] example is byte-identical across all
    orderings in fp32 (our wire dtype), so a calibration on it would be vacuous — the guard
    correctly rejects it and the ladder escalates."""
    label, scales, record = _calibrate()
    spec = record[0]
    assert spec["rung"].startswith("spec-example")
    assert not spec["distinguishable"], "spec example unexpectedly distinguishable in fp32"
    assert spec["decl"] == spec["lexA"] == spec["lexB"] == 1.0, spec
    # the chosen rung is a later, distinguishable one
    assert scales != tuple(SCALE_LADDER[0][1])
