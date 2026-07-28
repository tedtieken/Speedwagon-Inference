# SPDX-License-Identifier: MIT
"""todo-2-31 (W6, D-266 (sizing calculator)): the seam SIZING CALCULATOR — the analytic (n, m) placement that makes
the honest release claim ("never loses to vanilla by much") automatic.

The human's corrected model (execution-packet): **layer% × number of layers**, not whole layers.
"If the vanilla config allows 3 layers we are never going to fit 6 whole layers, but we can fit 6
half layers." So the decision space is, per MoE layer, m = the number of its HOTTEST experts held
resident in VRAM (coverage = m / n_experts_per_layer), under a global VRAM expert budget of
S = budget_bytes // expert_bytes slots.

Per-layer economics vs the all-CPU baseline (native-CPU experts), for a layer whose hottest-m
coverage CDF is H(m) (the fraction of that layer's routed activations landing in its hottest m
experts — a REAL per-layer curve from the campaign heatmap; layers differ, never one global curve):

    unit_saving  = k * E * (1/B_ram - 1/B_hbm)          # seconds saved per token if all k reads
                                                          # for this layer come from HBM not RAM
    V(m) = 0                         if m == 0           # native CPU: baseline, no intercept
         = H(m) * unit_saving - c    if 0 < m < N        # SEAM intercept: pays the per-intercept
                                                          # coordination cost c, saves the covered frac
         = unit_saving               if m == N           # whole-resident => NATIVE GPU: H(N)=1, c=0
                                                          # (the m=512 boundary == a vanilla on-GPU layer)

The objective is Σ over layers of V(m_l), maximized subject to Σ m_l ≤ S. Solved EXACTLY by a
multiple-choice knapsack DP, D-268 (exact multiple choice knapsack DP): one m_l per layer,
dp[s] = best Σ V using ≤ s VRAM slots, layer
by layer, O(L·S·N) — the published config IS the true integer peak, never a greedy/hull approximation.
The c-penalty jump at m=1 and the c-refund at m=N are folded in per-layer first-class. Layer selection
is therefore by exact optimum, NEVER uniform-n.

The result DECLINES holdable layers automatically:
  * m_l == N  -> declined to NATIVE GPU (whole-resident, no seam, no c) — the "hold it, don't
                 intercept-and-lose" decision. Maps to --n-gpu-layers offload.
  * m_l == 0  -> declined to NATIVE CPU. Maps to --n-cpu-moe (D-263 (declined-experts CPU override)).
  * 0<m_l<N   -> INTERCEPTED with m_l VRAM anchors (the kcache lake's per-layer hot set).

**c_local vs c_remote (gpt-sol's refinement):** the per-intercept coordination cost differs
materially between a co-resident IPC worker and a remote GbE worker, so both are first-class inputs;
`solve` takes one `c` and the report/sensitivity sweep runs both. Approximate + STATIC (heatmap in,
config out); dynamic runtime re-placement stays era-3 (fence §4).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# Per-layer heatmap -> coverage CDF                                            #
# --------------------------------------------------------------------------- #
@dataclass
class LayerHeatmap:
    """One layer's routed-activation counts, hottest-first. H(m) is the cumulative fraction of the
    layer's activations captured by its m hottest experts (H(0)=0, H(n_experts)=1)."""
    layer: int
    n_experts: int
    _sorted_counts: List[int] = field(default_factory=list)   # descending
    _cum: List[float] = field(default_factory=list)           # _cum[m] = H(m), len n_experts+1

    @classmethod
    def from_counts(cls, layer: int, counts: Dict[int, float], n_experts: int) -> "LayerHeatmap":
        vals = sorted((float(v) for v in counts.values()), reverse=True)
        # pad with zero-count experts up to n_experts (unobserved experts are genuinely cold)
        if len(vals) < n_experts:
            vals = vals + [0.0] * (n_experts - len(vals))
        else:
            vals = vals[:n_experts]
        total = sum(vals)
        cum = [0.0]
        run = 0.0
        for v in vals:
            run += v
            cum.append(run / total if total > 0 else 0.0)
        return cls(layer=layer, n_experts=n_experts, _sorted_counts=[int(x) for x in vals], _cum=cum)

    def H(self, m: int) -> float:
        if m <= 0:
            return 0.0
        if m >= self.n_experts:
            return 1.0
        return self._cum[m]


def load_heatmap(path: str) -> Tuple[Dict[int, LayerHeatmap], dict]:
    """Load a kcache heatmap JSON (counts[layer][expert] = count). Returns (layers, key/system_info)."""
    with open(path) as f:
        doc = json.load(f)
    n_experts = int(doc.get("key", {}).get("n_experts_total", 0)) or 0
    counts = doc["counts"]
    if n_experts <= 0:
        n_experts = max((max((int(e) for e in v), default=-1) for v in counts.values()), default=0) + 1
    layers: Dict[int, LayerHeatmap] = {}
    for lk, ecounts in counts.items():
        c = {int(e): float(n) for e, n in ecounts.items()}
        layers[int(lk)] = LayerHeatmap.from_counts(int(lk), c, n_experts)
    meta = {"key": doc.get("key", {}), "system_info": doc.get("system_info", {}), "version": doc.get("version")}
    return layers, meta


# --------------------------------------------------------------------------- #
# Hardware / model constants                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class HardwareModel:
    top_k: int                      # experts routed per token per layer
    expert_bytes: int               # E: bytes of ONE expert's {gate,up,down}
    n_experts_per_layer: int        # N (512 at 397B)
    b_ram_bytes_per_s: float        # effective RAM read bandwidth on the CPU serve path
    b_hbm_bytes_per_s: float        # effective VRAM/HBM read bandwidth on the GPU serve path
    t_fixed_s: float = 0.0          # per-token non-expert time (attn/dense/KV); 0 => report expert-only

    @property
    def unit_saving_s(self) -> float:
        """Seconds saved per token per layer if all k of its expert reads come from HBM not RAM."""
        return self.top_k * self.expert_bytes * (1.0 / self.b_ram_bytes_per_s - 1.0 / self.b_hbm_bytes_per_s)


# --------------------------------------------------------------------------- #
# Per-layer value curve + exact placement DP                                   #
# --------------------------------------------------------------------------- #
def _layer_value(H_of_m, N: int, us: float, c: float, m: int) -> float:
    if m <= 0:
        return 0.0
    if m >= N:
        return us            # whole-resident => native GPU: H(N)=1, no coordination cost
    return H_of_m(m) * us - c


def _layer_value_vector(hm: "LayerHeatmap", N: int, us: float, c: float) -> "np.ndarray":
    """V_l[m] for m in 0..N as a dense vector (the DP's per-layer choice table). V(0)=0 (native CPU),
    V(N)=us (native GPU, c refunded), 0<m<N = H(m)*us − c (seam intercept paying the coordination c)."""
    v = np.empty(N + 1, dtype=np.float64)
    v[0] = 0.0
    v[N] = us
    if N > 1:
        # H(m) for m=1..N-1 straight off the cached cumulative (H concave; no pathology).
        cum = np.asarray(hm._cum[1:N], dtype=np.float64)   # H(1)..H(N-1)
        v[1:N] = cum * us - c
    return v


def _solve_exact_dp(layers: Dict[int, "LayerHeatmap"], lids: List[int], hw: "HardwareModel",
                    N: int, S: int, c: float) -> Dict[int, int]:
    """EXACT multiple-choice knapsack: choose one m_l per layer maximizing Σ V_l(m_l) s.t. Σ m_l ≤ S.
    dp[s] = best objective using ≤ s VRAM slots; each layer folds in as ndp[s] = max_m dp[s−m]+V_l[m].
    O(L·S·N), exact (no greedy/hull approximation), with an argmax backtrack for the per-layer m."""
    us = hw.unit_saving_s
    if S <= 0:
        return {L: 0 for L in lids}
    # dp uses ≤-s-slots semantics: before any layer the objective is 0 at any budget (place nothing),
    # so dp starts all-zero and stays non-decreasing as layers fold — never forcing over-spend into a
    # negative-value m (a plain "exactly s" table would). dp[S] is therefore the true peak.
    dp = np.zeros(S + 1, dtype=np.float64)
    L = len(lids)
    choice = np.zeros((L, S + 1), dtype=np.int32)   # m chosen for each layer at each slot budget s
    for li, lid in enumerate(lids):
        v = _layer_value_vector(layers[lid], N, us, c)
        best = dp.copy()          # m=0: take ≤ s slots on prior layers, add V(0)=0
        arg = np.zeros(S + 1, dtype=np.int32)
        mmax = min(N, S)
        for m in range(1, mmax + 1):
            # cand[s] = dp[s−m] + V[m] for s ≥ m (using ≤-slot semantics; dp is non-decreasing)
            cand = dp[: S + 1 - m] + v[m]
            seg = best[m:]
            take = cand > seg
            seg[take] = cand[take]
            arg[m:][take] = m
        dp = best
        choice[li] = arg
    # Backtrack from the full budget S (dp is "≤ s", so dp[S] is the peak; walk the recorded m's).
    m_of: Dict[int, int] = {}
    s = S
    for li in range(L - 1, -1, -1):
        m = int(choice[li][s])
        m_of[lids[li]] = m
        s -= m
    return m_of


# --------------------------------------------------------------------------- #
# The solve                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class LayerPlacement:
    layer: int
    m: int                    # VRAM-resident hottest experts
    mode: str                 # "intercept" | "decline_gpu" | "decline_cpu"
    coverage: float           # m / N
    value_s: float            # V(m): per-token saving vs all-CPU baseline


class RealizabilityError(ValueError):
    """Raised when a computed placement cannot be faithfully expressed by the v0 run flags — a LOUD
    refusal (never a silent mis-placement). Fix #1 / D-269 (realizable decline wiring)."""


@dataclass
class RunConfig:
    """A v0-realizable calculator result, split along the two real consumption surfaces.

    ``swarm_modes`` must be emitted into a live ``swarm.yaml``: ``ff.runner.run`` validates that
    file into ``BuiltPlan.modes`` and derives ``--live-placement`` from the validated plan. Device
    flags in ``run_kwargs()`` are the separate direct runner surface. ``live_placement`` is only a
    diagnostic mirror of the descriptor the runner will derive; it is never passed to ``run()``.
    """
    swarm_modes: Dict[int, str]           # consumed from emitted swarm.yaml -> BuiltPlan.modes
    live_placement: str                   # diagnostic mirror of runner-derived --live-placement
    n_gpu_layers: int                     # llama.cpp suffix offload count (includes output layer)
    n_cpu_moe: Optional[int]              # --n-cpu-moe prefix (only when cpu_home='ncmoe'); else None
    layer_budget_bytes: int              # global per-layer VRAM expert budget (uniform anchor count)
    intercept_layers: List[int]
    decline_gpu_layers: List[int]
    decline_cpu_layers: List[int]
    uniform_anchor_m: int                # the single per-layer anchor count all intercept layers share
    realized_total_saving_s: float       # present only after every claimed decline is expressible

    def run_kwargs(self) -> dict:
        """Only direct ``ff.runner.run`` keyword parameters; placement modes do not travel here."""
        # Explicit 0 preserves ff-head's all-CPU default and makes the realized device placement
        # inspectable. Positive values are computed from llama.cpp's suffix rule in realize().
        kw: dict = {"n_gpu_layers": self.n_gpu_layers}
        if self.n_cpu_moe is not None:
            kw["n_cpu_moe"] = self.n_cpu_moe
        return kw

    @staticmethod
    def _rule_layers(rule: Mapping) -> List[int]:
        selectors = [k for k in ("layer", "layer_range", "layer_ids") if k in rule]
        if len(selectors) != 1:
            raise RealizabilityError(
                f"cannot emit swarm.yaml: placement rule needs exactly one layer selector, got {selectors}")
        selector = selectors[0]
        if selector == "layer":
            return [int(rule[selector])]
        if selector == "layer_range":
            bounds = rule[selector]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise RealizabilityError(
                    f"cannot emit swarm.yaml: layer_range must be [start, end], got {bounds!r}")
            return list(range(int(bounds[0]), int(bounds[1]) + 1))
        return [int(layer) for layer in rule[selector]]

    def swarm_yaml(self, template) -> dict:
        """Return a live swarm document whose modes are the realized calculator placement.

        This is the honest runner consumption path: the returned document is suitable for
        ``ff.runner.run(config=...)``, which rebuilds ``BuiltPlan.modes`` from these rules. Existing
        intercept assignments are preserved layer-by-layer. A calculator layer may be declined from
        an existing intercept rule, but it cannot be changed to intercept unless the template already
        supplies that layer's complete expert assignment.
        """
        if isinstance(template, Mapping):
            doc = copy.deepcopy(dict(template))
        else:
            try:
                doc = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise RealizabilityError(f"cannot read swarm template {template!r}: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise RealizabilityError("cannot emit swarm.yaml: template root is not a mapping")
        model = doc.get("model")
        if not isinstance(model, Mapping) or model.get("load_mode") != "live":
            raise RealizabilityError(
                "calculator placement requires model.load_mode='live': ff.runner.run derives "
                "--live-placement from the emitted swarm plan only for a live head; a split head's "
                "ghost/decline set is baked and must be re-split")
        placement = doc.get("placement")
        rules = placement.get("rules") if isinstance(placement, Mapping) else None
        if not isinstance(rules, list) or not rules:
            raise RealizabilityError("cannot emit swarm.yaml: placement.rules is missing or empty")

        emitted_rules = []
        seen = set()
        for rule in rules:
            if not isinstance(rule, Mapping):
                raise RealizabilityError("cannot emit swarm.yaml: a placement rule is not a mapping")
            source_mode = rule.get("mode")
            for layer in self._rule_layers(rule):
                mode = self.swarm_modes.get(layer, source_mode)
                out_rule = {"layer": layer, "mode": mode}
                if mode == "intercept":
                    experts = rule.get("experts")
                    if source_mode != "intercept" or not isinstance(experts, list) or not experts:
                        raise RealizabilityError(
                            f"cannot realize layer {layer} as intercept: its swarm template rule has no "
                            "intercept expert assignments; realization never invents worker ownership")
                    out_rule["experts"] = copy.deepcopy(experts)
                emitted_rules.append(out_rule)
                if layer in self.swarm_modes:
                    seen.add(layer)
        missing = sorted(set(self.swarm_modes) - seen)
        if missing:
            raise RealizabilityError(
                f"cannot emit swarm.yaml: calculator layers {missing} are absent from template placement rules")

        doc = copy.deepcopy(dict(doc))
        doc["placement"] = copy.deepcopy(dict(placement))
        doc["placement"]["rules"] = emitted_rules
        # Validate the exact mapping before it is written. The runner repeats this validation from
        # file bytes; this early pass gives the calculator caller the same fail-loud schema boundary.
        from .validate import validate
        try:
            validate(doc)
        except Exception as exc:  # SwarmValidationError, kept local to avoid an import cycle at import time
            raise RealizabilityError(f"emitted swarm.yaml is not v0-valid: {exc}") from exc
        return doc

    def emit_swarm_yaml(self, template, destination) -> str:
        """Write the actual ``swarm.yaml`` consumed by ``ff.runner.run`` and return its path."""
        destination = Path(destination)
        destination.write_text(
            yaml.safe_dump(self.swarm_yaml(template), sort_keys=False, allow_unicode=True),
            encoding="utf-8")
        return str(destination)


@dataclass
class Placement:
    layers: List[LayerPlacement]
    slots_used: int
    slots_budget: int
    c: float
    total_saving_s: float                 # Σ V(m_l): objective, per-token seconds saved vs all-CPU
    n_intercept: int
    n_decline_gpu: int
    n_decline_cpu: int
    expert_time_s: float                  # per-token expert-serve time under this placement
    predicted_tok_s: Optional[float]      # 1 / (t_fixed + expert_time), when t_fixed known

    def swarm_placement(self) -> dict:
        """The decline WIRING: the per-layer placement the swarm/CLI applies. `modes` maps each layer
        to the swarm per-layer mode (G5: intercept | decline); the two decline flavors are separated
        so the operator applies --n-gpu-layers (native-GPU experts) vs --n-cpu-moe (native-CPU experts,
        D-263 (declined-experts CPU override)). A `decline_gpu` / `decline_cpu` layer is NEVER intercepted — the calculator's automatic
        "hold it, don't intercept-and-lose" decision. Note: --n-cpu-moe is a block PREFIX (0..N-1); the
        `n_cpu_moe_prefix` field is the largest CPU-declined prefix expressible with today's flag."""
        modes = {lp.layer: ("intercept" if lp.mode == "intercept" else "decline") for lp in self.layers}
        gpu = sorted(lp.layer for lp in self.layers if lp.mode == "decline_gpu")
        cpu = sorted(lp.layer for lp in self.layers if lp.mode == "decline_cpu")
        anchors = {lp.layer: lp.m for lp in self.layers if lp.mode == "intercept"}
        # largest CPU-declined prefix 0..P-1 (the exact --n-cpu-moe expressible set)
        cpu_set = set(cpu)
        p = 0
        while p in cpu_set:
            p += 1
        return {"modes": modes, "decline_gpu_layers": gpu, "decline_cpu_layers": cpu,
                "intercept_anchors": anchors, "n_cpu_moe_prefix": p}

    def realize(self, hw: "HardwareModel", *, cpu_home: str = "live",
                n_model_layers: Optional[int] = None) -> "RunConfig":
        """Translate the placement into a concrete live-swarm artifact plus direct device flags.

        ``RunConfig.emit_swarm_yaml`` is the mode consumer: ``ff.runner.run`` reads that file,
        validates it into ``BuiltPlan.modes``, and derives ``--live-placement`` from that same plan.
        ``live_placement`` below is a diagnostic mirror, not a fictitious runner kwarg.
        ``layer_budget_bytes`` is the separate worker ``--kcache-layer-bytes`` value.

        REALIZABILITY (v0, no fork):
          * INTERCEPT anchors — v0 kcache derives EVERY intercept layer's per-layer VRAM anchor
            capacity from one global `--kcache-layer-bytes` (the per-layer VRAM anchor knob,
            ff_worker/cli.py → FF_KCACHE_LAYER_BYTES → kcache.cpp capacity), so heterogeneous
            per-layer anchor counts m_l are NOT expressible. (This is the VRAM per-layer budget —
            NOT `--kcache-ram-budget-bytes`, which is the host-RAM partial-residency tier, a
            different knob.) If the intercept layers disagree on m, raise `RealizabilityError` (the
            calculator's fine-grained per-layer m is a post-v0 flag; the run must not silently apply a
            uniform budget that mis-sizes some layer).
          * CPU-DECLINE home — with `cpu_home="ncmoe"` the declined-to-CPU experts ride
            `--n-cpu-moe`, a block PREFIX 0..P-1 (ff_head.cpp). A value-ordered decline set is
            generally NOT a prefix; if it isn't, raise `RealizabilityError`. With `cpu_home="live"`
            (default), the per-layer `decline` mode selects native execution while the realized
            `--n-gpu-layers` suffix below determines GPU vs CPU residency.
          * GPU-DECLINE home — llama.cpp's real `n_gpu_layers` offloads a repeating-layer SUFFIX plus
            the output layer (`i_gpu_start = n_layer_all + 1 - n_gpu_layers`). Therefore the set of
            `decline_gpu` layers must be exactly `start..n_model_layers-1`; any arbitrary/non-suffix
            optimizer set is refused. No refused GPU saving is reported as realized.
        """
        inter = [lp for lp in self.layers if lp.mode == "intercept"]
        ms = sorted({lp.m for lp in inter})
        if len(ms) > 1:
            raise RealizabilityError(
                f"placement is NOT v0-realizable: intercept layers need heterogeneous per-layer anchor "
                f"counts {ms}, but v0 derives every intercept layer's VRAM anchor capacity from ONE global "
                f"--kcache-layer-bytes (kcache.cpp) — per-layer m_l is a post-v0 flag. Re-solve at "
                f"a budget whose intercept layers share one anchor count, or decline the outliers.")
        m_uniform = ms[0] if ms else 0
        cpu = sorted(lp.layer for lp in self.layers if lp.mode == "decline_cpu")
        placed = sorted(lp.layer for lp in self.layers)
        if not placed or placed[0] < 0 or len(set(placed)) != len(placed):
            raise RealizabilityError(
                f"placement is NOT v0-realizable: layer ids must be non-negative and unique, got {placed}")
        inferred_layers = placed[-1] + 1
        if n_model_layers is None:
            n_model_layers = inferred_layers
        if n_model_layers < inferred_layers:
            raise RealizabilityError(
                f"placement contains layer {placed[-1]}, outside n_model_layers={n_model_layers}")
        gpu = sorted(lp.layer for lp in self.layers if lp.mode == "decline_gpu")
        n_gpu_layers = 0
        if gpu:
            suffix = list(range(gpu[0], n_model_layers))
            if gpu != suffix:
                raise RealizabilityError(
                    f"placement is NOT --n-gpu-layers-realizable: GPU-declined layers {gpu} are not "
                    f"the repeating-layer suffix {suffix}. llama.cpp offloads only a suffix "
                    f"(i_gpu_start = n_layer_all + 1 - n_gpu_layers); no realized config or saving "
                    f"is emitted for this placement")
            # llama.cpp counts the output layer in n_gpu_layers, hence +1 beyond the repeating suffix.
            n_gpu_layers = n_model_layers - gpu[0] + 1
        if not inter:
            raise RealizabilityError(
                "placement is NOT v0-provisionable: an all-decline endpoint has no intercepted "
                "layer, so the worker owned set and head ghost set are empty (both rejected in v0). "
                "A realizable hybrid must retain at least one intercepted layer")
        n_cpu_moe = None
        if cpu_home == "ncmoe":
            if cpu != list(range(len(cpu))):
                raise RealizabilityError(
                    f"placement is NOT --n-cpu-moe-realizable: the CPU-declined layers {cpu} are not a "
                    f"contiguous 0..P-1 prefix, but --n-cpu-moe declines only a block prefix "
                    f"(ff_head.cpp). Use cpu_home='live' (per-layer decline via --live-placement), or "
                    f"re-solve so the CPU-declined set is a prefix.")
            n_cpu_moe = len(cpu)
        elif cpu_home != "live":
            raise ValueError(f"cpu_home must be 'live' or 'ncmoe', got {cpu_home!r}")
        # the live-placement descriptor ff-head consumes: decline_{gpu,cpu} -> 'decline', else 'intercept'
        live_placement = ",".join(
            f"{lp.layer}:{'intercept' if lp.mode == 'intercept' else 'decline'}"
            for lp in sorted(self.layers, key=lambda x: x.layer))
        modes = {
            lp.layer: ("intercept" if lp.mode == "intercept" else "decline")
            for lp in self.layers
        }
        return RunConfig(
            swarm_modes=modes,
            live_placement=live_placement,
            n_gpu_layers=n_gpu_layers,
            n_cpu_moe=n_cpu_moe,
            layer_budget_bytes=m_uniform * hw.expert_bytes,
            intercept_layers=sorted(lp.layer for lp in inter),
            decline_gpu_layers=sorted(lp.layer for lp in self.layers if lp.mode == "decline_gpu"),
            decline_cpu_layers=cpu,
            uniform_anchor_m=m_uniform,
            realized_total_saving_s=self.total_saving_s)

    def summary(self) -> dict:
        return {
            "c_s": self.c,
            "slots_used": self.slots_used,
            "slots_budget": self.slots_budget,
            "n_intercept": self.n_intercept,
            "n_decline_gpu": self.n_decline_gpu,
            "n_decline_cpu": self.n_decline_cpu,
            "total_saving_s_per_tok": self.total_saving_s,
            "expert_time_s_per_tok": self.expert_time_s,
            "predicted_tok_s": self.predicted_tok_s,
        }


def _layer_time_s(hm: LayerHeatmap, hw: HardwareModel, m: int) -> float:
    """Per-token expert-serve time for a layer at coverage m (excludes the intercept c)."""
    k, E, N = hw.top_k, hw.expert_bytes, hw.n_experts_per_layer
    if m <= 0:
        return k * E / hw.b_ram_bytes_per_s                       # native CPU
    if m >= N:
        return k * E / hw.b_hbm_bytes_per_s                       # native GPU
    Hm = hm.H(m)
    return k * E * (Hm / hw.b_hbm_bytes_per_s + (1.0 - Hm) / hw.b_ram_bytes_per_s)   # seam partial


def solve(layers: Dict[int, LayerHeatmap], hw: HardwareModel, vram_expert_budget_bytes: int,
          c: float) -> Placement:
    """EXACT multiple-choice-knapsack placement, D-268 (exact multiple choice knapsack DP):
    the DP picks one m_l per layer maximizing
    Σ V(m_l) s.t. Σ m_l ≤ S — the true integer peak, not a greedy/hull approximation. Layers that end
    whole-resident (m=N) are declined to native GPU, layers that get no slot (m=0) are declined to
    native CPU, the rest are intercepted with m_l VRAM anchors."""
    us = hw.unit_saving_s
    N = hw.n_experts_per_layer
    S = int(vram_expert_budget_bytes // hw.expert_bytes) if hw.expert_bytes > 0 else 0

    # todo-2-31 (W6 fix, D-268 (exact placement DP)): EXACT multiple-choice knapsack — the published
    # config IS the peak, not a greedy approximation. The prior whole-segment hull-greedy was only the
    # CONTINUOUS-relaxation optimum: it took each activation bundle (0->k) atomically and idled budget
    # below the true integer peak (gpt-sol BLOCKER 1: ~812MB/116 slots left idle on the real c2 cell),
    # and a budget-remainder polish still missed the peak on adversarial concave CDFs (a genuine MCKP
    # gap, e.g. combo (3,2,3) beating the polish). The value is separable — one m per layer, Σ m ≤ S —
    # so an exact DP over slots (dp[s] = best Σ V using ≤ s VRAM slots, layer by layer) lands the true
    # optimum in O(L·S·N). H is concave so V has no pathology; the DP handles the c-activation jump and
    # the c-refund at m=N first-class. Verified == brute force over randomized heatmaps in the tests.
    lids = sorted(layers.keys())
    m_of = _solve_exact_dp(layers, lids, hw, N, S, c)
    used = sum(m_of.values())

    # Build placement + costs.
    placements: List[LayerPlacement] = []
    total_saving = 0.0
    expert_time = 0.0
    n_i = n_dg = n_dc = 0
    for L in lids:
        hm = layers[L]
        m = m_of[L]
        v = _layer_value(hm.H, N, us, c, m)
        total_saving += v
        lt = _layer_time_s(hm, hw, m)
        expert_time += lt
        if m <= 0:
            mode = "decline_cpu"; n_dc += 1
        elif m >= N:
            mode = "decline_gpu"; n_dg += 1
        else:
            mode = "intercept"; n_i += 1
            expert_time += c                      # the intercept pays c per token
        placements.append(LayerPlacement(layer=L, m=m, mode=mode, coverage=m / N, value_s=v))

    predicted = None
    if hw.t_fixed_s > 0:
        total = hw.t_fixed_s + expert_time
        predicted = (1.0 / total) if total > 0 else None
    return Placement(layers=placements, slots_used=used, slots_budget=S, c=c,
                     total_saving_s=total_saving, n_intercept=n_i, n_decline_gpu=n_dg,
                     n_decline_cpu=n_dc, expert_time_s=expert_time, predicted_tok_s=predicted)


def sensitivity(layers, hw, vram_expert_budget_bytes, c_values: Sequence[float]) -> List[dict]:
    """The peak config as a function of c — high c favors few high-coverage/native layers, low c
    favors broad thin coverage. Rows in c order (the operator sizing story across hardware)."""
    return [solve(layers, hw, vram_expert_budget_bytes, c).summary() for c in sorted(c_values)]


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def _fmt_bytes(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or u == "TiB":
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n} B"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ff-sizing", description=__doc__.split("\n")[0])
    ap.add_argument("--heatmap", required=True, help="kcache heatmap JSON (counts[layer][expert])")
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--expert-bytes", type=int, required=True, help="E: bytes of one expert's gate+up+down")
    ap.add_argument("--n-experts", type=int, default=0, help="experts/layer (default: from heatmap key)")
    ap.add_argument("--n-model-layers", type=int, default=None,
                    help="full repeating-layer count for --n-gpu-layers suffix validation "
                         "(default: highest heatmap layer + 1)")
    ap.add_argument("--vram-budget-bytes", type=int, required=True, help="VRAM budget for expert weights")
    ap.add_argument("--b-ram-gbs", type=float, required=True, help="effective RAM read bandwidth (GB/s)")
    ap.add_argument("--b-hbm-gbs", type=float, required=True, help="effective HBM/VRAM read bandwidth (GB/s)")
    ap.add_argument("--c-local-ms", type=float, required=True, help="per-intercept coordination cost, LOCAL (IPC)")
    ap.add_argument("--c-remote-ms", type=float, default=None, help="per-intercept coordination cost, REMOTE (GbE)")
    ap.add_argument("--t-fixed-ms", type=float, default=0.0, help="per-token non-expert time (attn/dense/KV)")
    ap.add_argument("--cpu-home", choices=("live", "ncmoe"), default="live",
                    help="how CPU-declined experts are realized: 'live' (per-layer --live-placement) "
                         "or 'ncmoe' (--n-cpu-moe block prefix; errors on a non-prefix decline set)")
    ap.add_argument("--swarm-template",
                    help="live swarm.yaml whose existing worker assignments are used to emit the local peak")
    ap.add_argument("--swarm-out",
                    help="write the realized local-peak swarm.yaml consumed by `ff run` (requires --swarm-template)")
    ap.add_argument("--json", action="store_true", help="emit the peak placement as JSON")
    a = ap.parse_args(argv)
    if bool(a.swarm_template) != bool(a.swarm_out):
        ap.error("--swarm-template and --swarm-out must be supplied together")

    layers, meta = load_heatmap(a.heatmap)
    n_experts = a.n_experts or (next(iter(layers.values())).n_experts if layers else 0)
    hw = HardwareModel(top_k=a.top_k, expert_bytes=a.expert_bytes, n_experts_per_layer=n_experts,
                       b_ram_bytes_per_s=a.b_ram_gbs * 1e9, b_hbm_bytes_per_s=a.b_hbm_gbs * 1e9,
                       t_fixed_s=a.t_fixed_ms / 1e3)
    c_local = a.c_local_ms / 1e3
    regimes = [("local", c_local)]
    if a.c_remote_ms is not None:
        regimes.append(("remote", a.c_remote_ms / 1e3))

    out = {"heatmap_key": meta.get("key"), "n_layers": len(layers), "n_experts_per_layer": n_experts,
           "vram_budget_bytes": a.vram_budget_bytes, "unit_saving_ms": hw.unit_saving_s * 1e3,
           "regimes": {}}
    emitted_swarm = None
    emitted_error = None
    for name, c in regimes:
        p = solve(layers, hw, a.vram_budget_bytes, c)
        out["regimes"][name] = {
            "c_ms": c * 1e3, "summary": p.summary(),
            "declined_gpu_layers": sorted(x.layer for x in p.layers if x.mode == "decline_gpu"),
            "declined_cpu_layers": sorted(x.layer for x in p.layers if x.mode == "decline_cpu"),
            "intercept": sorted(({"layer": x.layer, "m": x.m, "coverage": round(x.coverage, 3)}
                                 for x in p.layers if x.mode == "intercept"), key=lambda d: d["layer"]),
        }
        # a small c-sensitivity table around this regime
        cs = [c * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)]
        out["regimes"][name]["sensitivity"] = sensitivity(layers, hw, a.vram_budget_bytes, cs)
        # D-269 (realizable decline wiring): the CONSUMER — translate the peak into the concrete run
        # config a live `ff run` applies, or report loudly WHY it is not v0-realizable (never silent).
        try:
            rc = p.realize(hw, cpu_home=a.cpu_home, n_model_layers=a.n_model_layers)
            out["regimes"][name]["run_config"] = {
                "realizable": True, "cpu_home": a.cpu_home,
                "live_placement": rc.live_placement, "n_gpu_layers": rc.n_gpu_layers,
                "n_cpu_moe": rc.n_cpu_moe,
                "layer_budget_bytes": rc.layer_budget_bytes, "uniform_anchor_m": rc.uniform_anchor_m,
                "realized_total_saving_s_per_tok": rc.realized_total_saving_s,
                "swarm_modes": rc.swarm_modes, "run_kwargs": rc.run_kwargs(),
            }
            if name == "local" and a.swarm_template:
                try:
                    emitted_swarm = rc.emit_swarm_yaml(a.swarm_template, a.swarm_out)
                    out["regimes"][name]["run_config"]["swarm_yaml"] = emitted_swarm
                except RealizabilityError as e:
                    emitted_error = str(e)
                    out["regimes"][name]["run_config"] = {
                        "realizable": False, "reason": emitted_error}
        except RealizabilityError as e:
            out["regimes"][name]["run_config"] = {"realizable": False, "reason": str(e)}
            if name == "local" and a.swarm_template:
                emitted_error = str(e)

    if a.json:
        json.dump(out, sys.stdout, indent=2)
        sys.stdout.write("\n")
        if a.swarm_template and emitted_swarm is None:
            print(f"ff-sizing: cannot emit realized swarm.yaml: {emitted_error}", file=sys.stderr)
            return 2
        return 0

    print(f"# ff sizing calculator — {len(layers)} layers × {n_experts} experts, "
          f"unit_saving={hw.unit_saving_s*1e3:.3f} ms/layer/tok")
    print(f"# VRAM expert budget {_fmt_bytes(a.vram_budget_bytes)} = "
          f"{a.vram_budget_bytes // a.expert_bytes} expert slots")
    for name, c in regimes:
        r = out["regimes"][name]
        s = r["summary"]
        print(f"\n== regime {name} (c={c*1e3:.3f} ms/intercept) ==")
        print(f"  peak: {s['n_intercept']} intercepted, {s['n_decline_gpu']} native-GPU (declined), "
              f"{s['n_decline_cpu']} native-CPU (declined); slots {s['slots_used']}/{s['slots_budget']}")
        print(f"  saving vs all-CPU baseline: {s['total_saving_s_per_tok']*1e3:.3f} ms/tok"
              + (f"; predicted {s['predicted_tok_s']:.2f} tok/s" if s['predicted_tok_s'] else ""))
        print(f"  declined-to-GPU (native, no seam): {r['declined_gpu_layers']}")
        print(f"  intercepted (seam anchors): "
              f"{[(d['layer'], d['m']) for d in r['intercept']]}")
        print("  c-sensitivity (c_ms -> #intercept/#gpu/#cpu, saving_ms):")
        for row in r["sensitivity"]:
            print(f"    {row['c_s']*1e3:8.3f} -> {row['n_intercept']:3d}/{row['n_decline_gpu']:3d}/"
                  f"{row['n_decline_cpu']:3d}  {row['total_saving_s_per_tok']*1e3:.3f}")
        rc = r["run_config"]
        if rc["realizable"]:
            ncm = "" if rc["n_cpu_moe"] is None else f" --n-cpu-moe {rc['n_cpu_moe']}"
            print(f"  run config ({rc['cpu_home']}): REALIZABLE — --kcache-layer-bytes "
                  f"{rc['layer_budget_bytes']} --n-gpu-layers {rc['n_gpu_layers']}{ncm} "
                  f"(uniform VRAM anchor m={rc['uniform_anchor_m']})")
            if rc.get("swarm_yaml"):
                print(f"  ff run consumption artifact: {rc['swarm_yaml']}")
        else:
            print(f"  run config ({a.cpu_home}): NOT v0-realizable — {rc['reason']}")
    if a.swarm_template and emitted_swarm is None:
        print(f"ff-sizing: cannot emit realized swarm.yaml: {emitted_error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
