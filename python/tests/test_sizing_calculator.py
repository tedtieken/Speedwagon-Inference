# SPDX-License-Identifier: MIT
"""todo-2-31 (W6, D-266 (sizing calculator)): unit tests for the seam sizing calculator (ff_swarm.sizing).

Covers the execution-packet's preregistered checks:
  * uniform heatmap + large c  => m=512 whole-resident (native GPU) layers win; NO partial intercepts
  * peaked per-layer CDFs      => partial coverage wins where H(m)*unit_saving > c
  * the m=512/m=0 endpoints reproduce a vanilla-ncmoe allocation as a degenerate case
  * exact-DP layer selection differs from uniform-n on a heterogeneous heatmap
  * the peak moves monotonically with c in the c-sensitivity table
"""
from __future__ import annotations

import math

import pytest

import itertools

import ff_swarm.sizing as _sizing
from ff_swarm.sizing import (
    HardwareModel,
    LayerHeatmap,
    LayerPlacement,
    Placement,
    RealizabilityError,
    solve,
    sensitivity,
)


N = 8   # small experts/layer for hand-checkable tests


def _brute_force_peak(layers, hw, budget_bytes, c):
    """Exact multiple-choice-knapsack optimum by exhaustive enumeration (only tractable for the
    small hand cases). Returns (best_total_value, best_combo) — the ground truth the production
    solver's exact DP must MATCH; D-268 (exact multiple choice knapsack DP) makes the published
    config the true integer peak."""
    n = hw.n_experts_per_layer
    S = int(budget_bytes // hw.expert_bytes)
    lids = sorted(layers)

    def V(L, m):
        return _sizing._layer_value(layers[L].H, n, hw.unit_saving_s, c, m)

    best = None
    for combo in itertools.product(range(n + 1), repeat=len(lids)):
        if sum(combo) > S:
            continue
        tot = sum(V(L, combo[i]) for i, L in enumerate(lids))
        if best is None or tot > best[0] + 1e-18:
            best = (tot, combo)
    return best


def _hw(k=1, E=1000, n=N, b_ram=10e9, b_hbm=800e9, t_fixed=0.0):
    return HardwareModel(top_k=k, expert_bytes=E, n_experts_per_layer=n,
                         b_ram_bytes_per_s=b_ram, b_hbm_bytes_per_s=b_hbm, t_fixed_s=t_fixed)


def _uniform_layer(layer):
    # every expert equally hot => H(m) = m/N (a flat CDF)
    return LayerHeatmap.from_counts(layer, {e: 1.0 for e in range(N)}, N)


def _peaked_layer(layer):
    # one very hot expert then a long cold tail => H(1) ~ 0.9
    counts = {0: 90.0}
    counts.update({e: 1.0 for e in range(1, N)})
    return LayerHeatmap.from_counts(layer, counts, N)


def _mostly_decline_peak(n=4):
    """A calculator input whose exact peak is layer 0 native-CPU + layers 1/2 intercept@m=1."""
    layers = {
        0: LayerHeatmap.from_counts(0, {e: 1.0 for e in range(n)}, n),
        1: LayerHeatmap.from_counts(1, {0: 90.0, 1: 1.0, 2: 1.0, 3: 1.0}, n),
        2: LayerHeatmap.from_counts(2, {0: 90.0, 1: 1.0, 2: 1.0, 3: 1.0}, n),
    }
    hw = HardwareModel(top_k=2, expert_bytes=1000, n_experts_per_layer=n,
                       b_ram_bytes_per_s=10e9, b_hbm_bytes_per_s=800e9)
    placement = solve(layers, hw, 2 * hw.expert_bytes, c=0.3 * hw.unit_saving_s)
    assert [(lp.layer, lp.m, lp.mode) for lp in placement.layers] == [
        (0, 0, "decline_cpu"), (1, 1, "intercept"), (2, 1, "intercept")]
    return placement, hw


def _live_swarm_template(full_model_path, shard_root, ipc_root):
    lane = "sizing-worker-lane"
    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": "toy_moe_pattern_b@q8_0",
            "load_mode": "live",
            "full_model_path": str(full_model_path),
            "shard_root": str(shard_root),
            "metadata": {
                "hidden_size": 64, "ffn_intermediate_size": 96, "activation_fn": "silu",
                "activation_dtype": "fp32", "weight_dtype_or_quant": "q8_0", "n_layers": 3,
                "n_routed_experts_per_layer": 4, "n_shared_experts_per_layer": 0,
                "router_top_k": 2, "moe_layers": [0, 1, 2],
            },
        },
        "boxes": [{
            "name": "sizing-box",
            "nodes": [
                {"name": "sizing-head", "role": "head"},
                {
                    "name": "sizing-worker", "role": "worker",
                    "transport": {
                        "management": f"ipc://{ipc_root}/management.sock",
                        "reop": f"ipc://{ipc_root}/reop.sock",
                        "preload": f"ipc://{ipc_root}/preload.sock",
                    },
                    "lanes": [{"name": lane, "backend": "pytorch_cpu", "num_threads": 2}],
                },
            ],
        }],
        "placement": {"rules": [
            {"layer": 0, "mode": "decline"},
            {"layer_range": [1, 2], "mode": "intercept",
             "experts": [{"expert_range": [0, 3], "lane": lane}]},
        ]},
        "operational": {"prefill_local": False},
    }


def test_cdf_monotone_and_endpoints():
    hm = _peaked_layer(0)
    assert hm.H(0) == 0.0
    assert hm.H(N) == 1.0
    # monotone non-decreasing
    vals = [hm.H(m) for m in range(N + 1)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
    # peaked: the single hottest expert captures most of the mass
    assert hm.H(1) > 0.85


def test_uniform_large_c_prefers_whole_resident_native():
    """Uniform CDFs + a large per-intercept c: partial coverage never pays (H(m)*us - c < 0 for the
    thin slices), so the budget goes to WHOLE-resident native-GPU layers — zero seam intercepts."""
    layers = {L: _uniform_layer(L) for L in range(6)}
    hw = _hw()
    us = hw.unit_saving_s
    c = 5 * us                     # c far exceeds any single layer's total saving-per-token
    budget = 3 * N * hw.expert_bytes   # room for exactly 3 whole layers
    p = solve(layers, hw, budget, c)
    assert p.n_intercept == 0, "no partial intercept should survive a large c on a uniform CDF"
    assert p.n_decline_gpu == 3, "the budget fills 3 whole-resident native-GPU layers"
    assert p.n_decline_cpu == 3
    # every placed layer is at full coverage (the m=512 boundary)
    for lp in p.layers:
        assert lp.m in (0, N)


def test_peaked_moderate_c_prefers_partial_coverage():
    """Peaked CDFs + a moderate c: covering the ONE hot expert captures ~0.9 of the saving for 1
    slot, so partial intercept wins over spending the whole budget completing a couple of layers."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw()
    us = hw.unit_saving_s
    # c below the value of covering the hot expert (H(1)*us) but the budget is tiny (a few slots)
    c = 0.3 * us
    budget = 3 * hw.expert_bytes     # only 3 expert slots total
    p = solve(layers, hw, budget, c)
    assert p.n_intercept >= 1, "thin high-value coverage of peaked layers should be chosen"
    # a chosen intercepted layer holds few experts but captures most of its mass
    inter = [lp for lp in p.layers if lp.mode == "intercept"]
    assert all(0 < lp.m < N for lp in inter)
    assert max(lp.value_s for lp in inter) > 0


def test_vanilla_ncmoe_is_a_degenerate_endpoint():
    """The m=512/m=0 endpoints reproduce a vanilla-ncmoe placement: with c effectively infinite the
    seam never engages, and a budget for K whole layers yields exactly K native-GPU + rest native-CPU
    (an -ncmoe config: K layers' experts on GPU, the rest on CPU, zero interception)."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw()
    c = 1e9                       # no intercept can ever pay
    budget = 2 * N * hw.expert_bytes   # exactly 2 whole layers
    p = solve(layers, hw, budget, c)
    assert p.n_intercept == 0
    assert p.n_decline_gpu == 2 and p.n_decline_cpu == 4
    modes = {lp.mode for lp in p.layers}
    assert modes <= {"decline_gpu", "decline_cpu"}, "an ncmoe placement is native-only, no seam"


def test_exact_dp_beats_uniform_on_heterogeneous_heatmap():
    """The exact DP concentrates VRAM on the peaked (high-marginal) layers; a uniform-n allocation
    (same m to every layer) captures strictly less saving on a heterogeneous heatmap."""
    # 3 sharply peaked layers + 3 flat layers
    layers = {}
    for L in range(3):
        layers[L] = _peaked_layer(L)
    for L in range(3, 6):
        layers[L] = _uniform_layer(L)
    hw = _hw()
    us = hw.unit_saving_s
    c = 0.2 * us
    budget = 6 * hw.expert_bytes        # 6 slots for 6 layers => uniform would give m=1 each
    p = solve(layers, hw, budget, c)
    dp_saving = p.total_saving_s

    # uniform-n baseline: m=1 for every layer (6 slots / 6 layers)
    uniform_saving = 0.0
    for L, hm in layers.items():
        v = hm.H(1) * us - c          # V(1) for an intercepted layer
        uniform_saving += v
    assert dp_saving > uniform_saving + 1e-15, "the exact DP must beat uniform-n on a heterogeneous heatmap"
    # The placement is the TRUE peak under D-268 (exact multiple choice knapsack DP): match the
    # brute-force optimum's VALUE exactly.
    best_val, _ = _brute_force_peak(layers, hw, budget, c)
    assert abs(dp_saving - best_val) < 1e-12, \
        f"solve must reach the exact peak: got {dp_saving}, brute {best_val}"
    # every peaked layer is covered (its one hot expert is the highest-value slot in the model).
    for lp in p.layers:
        if lp.layer < 3:
            assert lp.m >= 1, "each peaked layer's hot expert must be held"


def test_peak_moves_monotonically_with_c():
    """Higher c favors fewer, higher-coverage/native layers; lower c favors broad thin coverage —
    so the number of INTERCEPTED layers is non-increasing as c rises (the sensitivity story)."""
    layers = {L: _peaked_layer(L) for L in range(8)}
    hw = _hw()
    us = hw.unit_saving_s
    budget = 8 * hw.expert_bytes
    cs = [0.05 * us, 0.1 * us, 0.2 * us, 0.4 * us, 0.8 * us, 1.6 * us]
    rows = sensitivity(layers, hw, budget, cs)
    n_intercepts = [r["n_intercept"] for r in rows]
    assert all(b <= a for a, b in zip(n_intercepts, n_intercepts[1:])), \
        f"#intercept must be non-increasing in c, got {n_intercepts}"
    # total saving is also non-increasing in c (each intercept pays more)
    savings = [r["total_saving_s_per_tok"] for r in rows]
    assert all(b <= a + 1e-15 for a, b in zip(savings, savings[1:]))


def test_predicted_tok_s_and_c_local_vs_c_remote():
    """t_fixed => an absolute predicted tok/s; and a larger c_remote yields <= the saving of c_local
    (the same placement machinery, materially different coordination cost — gpt-sol's refinement)."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw(t_fixed=1e-3)          # 1 ms/token fixed
    us = hw.unit_saving_s
    budget = 6 * hw.expert_bytes
    c_local = 0.2 * us
    c_remote = 1.0 * us            # remote GbE costs materially more per intercept
    p_local = solve(layers, hw, budget, c_local)
    p_remote = solve(layers, hw, budget, c_remote)
    assert p_local.predicted_tok_s is not None and p_local.predicted_tok_s > 0
    assert p_local.total_saving_s >= p_remote.total_saving_s
    # the remote regime declines more layers (interception pays off less often)
    assert p_remote.n_intercept <= p_local.n_intercept


def test_swarm_placement_wires_decline():
    """The placement maps to swarm modes: declined layers => 'decline' (native, never intercepted);
    partial layers => 'intercept' with a per-layer anchor count. This IS the decline wiring."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw()
    us = hw.unit_saving_s
    p = solve(layers, hw, 3 * hw.expert_bytes, c=0.3 * us)
    sp = p.swarm_placement()
    # every declined layer is mode 'decline' and NOT in the intercept-anchor map
    for L, mode in sp["modes"].items():
        if mode == "decline":
            assert L not in sp["intercept_anchors"]
        else:
            assert mode == "intercept" and sp["intercept_anchors"][L] > 0
    # a fully-declined placement (huge c) yields zero intercepts (never intercept-and-lose)
    p2 = solve(layers, hw, 2 * N * hw.expert_bytes, c=1e9)
    sp2 = p2.swarm_placement()
    assert all(m == "decline" for m in sp2["modes"].values())
    assert sp2["intercept_anchors"] == {}


def test_realize_emits_the_swarm_plan_runner_consumes(tmp_path):
    """D-273 (calculator placement consumed through emitted live swarm yaml): modes travel through
    emitted swarm.yaml -> validation -> BuiltPlan, never run_kwargs."""
    import ff_swarm
    import yaml

    p, hw = _mostly_decline_peak()
    rc = p.realize(hw)
    template = _live_swarm_template("/x/source.gguf", "/x/shards", "/tmp/ff-sizing-unit")
    out = tmp_path / "realized-swarm.yaml"
    assert rc.emit_swarm_yaml(template, out) == str(out)
    loaded = ff_swarm.load_swarm(out)
    assert loaded.placement.layer_modes == {0: "decline", 1: "intercept", 2: "intercept"}
    assert rc.run_kwargs() == {"n_gpu_layers": 0}, (
        "placement modes do not masquerade as kwargs; only the explicit device suffix does")
    emitted = yaml.safe_load(out.read_text())
    decline = next(rule for rule in emitted["placement"]["rules"] if rule["layer"] == 0)
    assert decline == {"layer": 0, "mode": "decline"}, "decline drops worker ownership"
    for rule in emitted["placement"]["rules"]:
        if rule["layer"] in (1, 2):
            assert rule["mode"] == "intercept" and rule["experts"], "intercepts preserve assignments"


def test_realize_refuses_split_template_or_invented_intercept_assignment():
    """The consumption artifact is live-only and never invents ownership absent from its template."""
    p, hw = _mostly_decline_peak()
    rc = p.realize(hw)
    template = _live_swarm_template("/x/source.gguf", "/x/shards", "/tmp/ff-sizing-unit")
    split_template = {**template, "model": {**template["model"], "load_mode": "split",
                                             "head_path": "/x/head.gguf_ff"}}
    with pytest.raises(RealizabilityError, match="load_mode='live'"):
        rc.swarm_yaml(split_template)
    missing_assignment = {**template, "placement": {"rules": [
        {"layer_range": [0, 2], "mode": "decline"}]}}
    with pytest.raises(RealizabilityError, match="never invents worker ownership"):
        rc.swarm_yaml(missing_assignment)


def test_calculator_swarm_runs_canonical_intercepts_end_to_end(tmp_path, capfd, monkeypatch):
    """Canonical smoke: solve -> emitted live swarm -> bound package -> real ff run.

    Canonical packages cannot carry decline modes, so this runtime row uses the
    solver's all-intercept peak.  The unit rows above continue to prove decline
    realization independently.
    """
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    import ff_fixtures
    import yaml
    from ff.meta_package import create_meta_package
    from ff.runner import RunError, build_plan, run
    from ff.split import split

    repo = Path(__file__).resolve().parents[2]
    head_bin = repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "ff-head"
    if not head_bin.exists():
        pytest.skip("ff-head not built (canonical CI builds it before the Python suite)")

    art = tmp_path / "calculator-run"
    art.mkdir()
    source = ff_fixtures.generate_all(art / "fixtures")["toy_moe_pattern_b"]
    shard_root = art / "shards"
    shard_root.mkdir()
    ipc_root = Path(f"/tmp/ffsz-{os.getpid()}-{time.time_ns() % 1000000}")
    ipc_root.mkdir()
    template = _live_swarm_template(source, shard_root, ipc_root)
    template["placement"]["rules"] = [{
        "layer_range": [0, 2], "mode": "intercept",
        "experts": [{"expert_range": [0, 3], "lane": "sizing-worker-lane"}],
    }]

    # Emit the complete canonical head/bank first. The calculator owns the mode
    # selection; the runtime adapter below selects the package-bound split head.
    result = split(source=source, out_dir=shard_root)
    template["model"]["head_path"] = str(result.head_path)

    layers = {
        layer: LayerHeatmap.from_counts(
            layer, {0: 90.0, 1: 1.0, 2: 1.0, 3: 1.0}, 4)
        for layer in range(3)
    }
    hw = HardwareModel(top_k=2, expert_bytes=1000, n_experts_per_layer=4,
                       b_ram_bytes_per_s=10e9, b_hbm_bytes_per_s=800e9)
    p = solve(layers, hw, 3 * hw.expert_bytes, c=0.3 * hw.unit_saving_s)
    assert [(lp.layer, lp.m, lp.mode) for lp in p.layers] == [
        (0, 1, "intercept"), (1, 1, "intercept"), (2, 1, "intercept")]
    rc = p.realize(hw)
    realized_path = art / "realized-swarm.yaml"
    rc.emit_swarm_yaml(template, realized_path)
    deployment = yaml.safe_load(realized_path.read_text(encoding="utf-8"))
    deployment["model"]["load_mode"] = "split"
    realized_path.write_text(
        yaml.safe_dump(deployment, sort_keys=False, allow_unicode=True), encoding="utf-8")
    package = create_meta_package(
        manifest_path=result.manifest_path, config_path=realized_path,
        out_dir=art / "deployment-package")
    monkeypatch.setenv("FF_META_PACKAGE", str(package))
    worker_env = dict(os.environ)

    worker_log = (art / "worker.log").open("w+", encoding="utf-8")
    worker = subprocess.Popen(
        [sys.executable, "-m", "ff_worker.cli", "--from-swarm", str(realized_path),
         "--as", "sizing-worker"],
        cwd=str(repo / "python"), stdout=worker_log, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid, env=worker_env)
    try:
        deadline = time.monotonic() + 30
        plan = None
        last_error = None
        while time.monotonic() < deadline and worker.poll() is None:
            try:
                plan = build_plan(str(realized_path), describe_timeout_ms=250)
                break
            except RunError as exc:
                last_error = exc
                time.sleep(0.1)
        if plan is None:
            worker_log.flush()
            worker_log.seek(0)
            pytest.fail(f"worker did not become ready: {last_error}\n{worker_log.read()}")
        assert plan.modes == [(0, 2), (1, 2), (2, 2)]

        events = []
        assert run(str(realized_path), ff_head=str(head_bin), steps=4, ready_wait_ms=30000,
                   on_event=events.append, co_residency_policy="off", **rc.run_kwargs()) == 0
        captured = capfd.readouterr()
        assert events and {event.layer_idx for event in events} == {0, 1, 2}, (
            "the real run dispatched every canonical main-stack MoE layer")
        assert "TOK " in captured.out
    finally:
        try:
            os.killpg(os.getpgid(worker.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(worker.pid), signal.SIGKILL)
            worker.wait(timeout=10)
        worker_log.close()
        shutil.rmtree(ipc_root, ignore_errors=True)


def test_realize_rejects_heterogeneous_anchor_counts():
    """Fix #1 / D-269 (realizable decline wiring): v0 derives every layer's capacity from ONE global budget, so a placement whose
    intercept layers need DIFFERENT per-layer anchor counts is NOT realizable — realize() must raise
    LOUDLY (never silently apply a uniform budget that mis-sizes some layer)."""
    # two peaked layers of DIFFERENT sharpness => at a middling budget they take different m.
    n = 6
    hw = HardwareModel(top_k=1, expert_bytes=1000, n_experts_per_layer=n,
                       b_ram_bytes_per_s=10e9, b_hbm_bytes_per_s=800e9)
    layers = {0: LayerHeatmap.from_counts(0, {0: 50.0, 1: 40.0, 2: 5.0, 3: 3.0, 4: 1.0, 5: 1.0}, n),
              1: LayerHeatmap.from_counts(1, {0: 30.0, 1: 3.0, 2: 3.0, 3: 3.0, 4: 3.0, 5: 3.0}, n)}
    # find a c/budget that yields two intercept layers with different m (search a small grid).
    found = None
    for c_f in (0.05, 0.1, 0.15, 0.2, 0.3):
        for S in range(2, 2 * n):
            p = solve(layers, hw, S * hw.expert_bytes, c=c_f * hw.unit_saving_s)
            inter = [lp for lp in p.layers if lp.mode == "intercept"]
            if len(inter) == 2 and len({lp.m for lp in inter}) > 1:
                found = p
                break
        if found:
            break
    assert found is not None, "expected a heterogeneous-anchor placement to exist for this heatmap"
    with pytest.raises(RealizabilityError, match="heterogeneous per-layer anchor"):
        found.realize(hw)


def test_realize_ncmoe_rejects_non_prefix_cpu_decline():
    """Fix #1 / D-269 (realizable decline wiring): with cpu_home='ncmoe' the CPU-declined experts ride --n-cpu-moe, a block PREFIX
    0..P-1. A value-ordered decline set is generally NOT a prefix; realize() must refuse it loudly
    (the reviewer's exact concern) rather than mis-place. A prefix decline realizes cleanly."""
    n = N
    hw = _hw()
    # layer 0 very hot (gets held), layers 1..3 cold (declined to CPU) => decline set {1,2,3}: NON-prefix
    # (0 is intercepted/held), so --n-cpu-moe cannot express it.
    layers = {0: _peaked_layer(0)}
    for L in range(1, 4):
        layers[L] = LayerHeatmap.from_counts(L, {e: 1.0 for e in range(n)}, n)  # flat/cold
    # a large c so the flat layers are declined-to-CPU and the peaked one is intercepted at m=1.
    p = solve(layers, hw, 1 * hw.expert_bytes, c=0.3 * hw.unit_saving_s)
    cpu = sorted(lp.layer for lp in p.layers if lp.mode == "decline_cpu")
    assert cpu and cpu != list(range(len(cpu))), "test needs a NON-prefix CPU-decline set"
    with pytest.raises(RealizabilityError, match="not a contiguous 0..P-1 prefix"):
        p.realize(hw, cpu_home="ncmoe")
    # 'live' home realizes the SAME placement fine (per-layer decline via --live-placement).
    rc = p.realize(hw, cpu_home="live")
    assert rc.n_cpu_moe is None and rc.live_placement


def test_realize_rejects_non_suffix_gpu_decline_without_claiming_saving():
    """D-274 (GPU declines realizable only as llama cpp repeating layer suffix): the exact DP's
    equal-value whole layers tie to a prefix, which ngl cannot express."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw()
    p = solve(layers, hw, 2 * N * hw.expert_bytes, c=1e9)
    gpu = sorted(lp.layer for lp in p.layers if lp.mode == "decline_gpu")
    assert gpu == [0, 1] and gpu != list(range(gpu[0], 6))
    with pytest.raises(RealizabilityError, match="not the repeating-layer suffix.*no realized config or saving"):
        p.realize(hw, n_model_layers=6)


def test_realize_maps_gpu_suffix_to_real_ngl_semantics():
    """D-274 (GPU declines realizable only as llama cpp repeating layer suffix): suffix {4,5} maps
    to ngl=3 (two repeating layers PLUS llama.cpp's output layer)."""
    hw = _hw()
    us = hw.unit_saving_s
    layer_placements = [
        LayerPlacement(layer=L, m=(1 if L == 3 else N if L >= 4 else 0),
                       mode=("intercept" if L == 3 else "decline_gpu" if L >= 4 else "decline_cpu"),
                       coverage=(1 / N if L == 3 else 1.0 if L >= 4 else 0.0),
                       value_s=(0.5 * us if L == 3 else us if L >= 4 else 0.0))
        for L in range(6)
    ]
    p = Placement(
        layers=layer_placements, slots_used=2 * N + 1, slots_budget=2 * N + 1,
        c=0.1 * us, total_saving_s=sum(lp.value_s for lp in layer_placements),
        n_intercept=1, n_decline_gpu=2, n_decline_cpu=3,
        expert_time_s=1.0, predicted_tok_s=None)
    rc = p.realize(hw, n_model_layers=6)
    assert rc.decline_gpu_layers == [4, 5]
    assert rc.n_gpu_layers == 3
    assert rc.run_kwargs() == {"n_gpu_layers": 3}
    assert rc.realized_total_saving_s == p.total_saving_s


def test_realize_refuses_unprovisionable_all_decline_endpoint():
    """D-275 (cache auto parity relabelled real boundary) / D-264 (GPU offload seam boundary):
    all-decline has empty owned/ghost sets, so v0 realization refuses loudly."""
    layers = {L: _peaked_layer(L) for L in range(6)}
    hw = _hw()
    p = solve(layers, hw, 6 * N * hw.expert_bytes, c=1e9)     # all repeating layers native GPU
    assert p.n_intercept == 0
    with pytest.raises(RealizabilityError, match="all-decline endpoint.*at least one intercepted layer"):
        p.realize(hw)


def test_realize_mostly_decline_with_one_intercept_is_provisionable():
    """D-275 (cache auto parity relabelled real boundary): the real v0 boundary is mostly-decline
    with >=1 owned/intercepted layer."""
    layers = {0: _peaked_layer(0)}
    layers.update({L: _uniform_layer(L) for L in range(1, 6)})
    hw = _hw()
    p = solve(layers, hw, hw.expert_bytes, c=0.3 * hw.unit_saving_s)
    assert p.n_intercept == 1 and p.n_decline_cpu == 5 and p.n_decline_gpu == 0
    rc = p.realize(hw)
    assert rc.intercept_layers == [0]
    assert rc.decline_cpu_layers == [1, 2, 3, 4, 5]
    assert rc.swarm_modes == {0: "intercept", 1: "decline", 2: "decline",
                              3: "decline", 4: "decline", 5: "decline"}


def test_exact_dp_reaches_peak_reviewer_counterexample():
    """D-268 (exact multiple choice knapsack DP): the old whole-segment greedy took an atomic activation bundle and
    left budget IDLE below the peak. Reviewer's minimal counterexample: two 2-expert CDFs, a
    3-slot budget — the old code takes one layer's 0->2 (value 1.0) and idles a slot; (2,1) is
    feasible and worth more. The exact DP must reach the brute-force optimum, not 1.0."""
    n = 2
    hw = HardwareModel(top_k=1, expert_bytes=1000, n_experts_per_layer=n,
                       b_ram_bytes_per_s=10e9, b_hbm_bytes_per_s=800e9)
    # two layers with valid 2-expert CDFs (concave, sorted-descending), a moderate c.
    layers = {0: LayerHeatmap.from_counts(0, {0: 6.0, 1: 4.0}, n),
              1: LayerHeatmap.from_counts(1, {0: 7.0, 1: 3.0}, n)}
    c = 0.1 * hw.unit_saving_s
    budget = 3 * hw.expert_bytes                     # 3 slots, atomic bundles are 2 slots
    p = solve(layers, hw, budget, c)
    best_val, best_combo = _brute_force_peak(layers, hw, budget, c)
    assert abs(p.total_saving_s - best_val) < 1e-12, \
        f"the exact DP must reach the peak: solve {p.total_saving_s} vs brute {best_val} (combo {best_combo})"
    # the peak spends more than a single atomic bundle: leftover budget is not idled.
    assert p.slots_used >= 3 or p.slots_used == sum(best_combo)


def test_solver_matches_brute_force_on_randomized_heatmaps():
    """D-268 (exact multiple choice knapsack DP), generalized: over many randomized concave CDFs / budgets / c, the exact DP equals the
    brute-force optimum's VALUE. This is the proof the published config is the actual integer peak
    for the concave-per-layer value the real (sorted-descending) heatmaps always give."""
    import random
    rng = random.Random(20260719)
    n = 5
    for trial in range(200):
        nlayers = rng.randint(2, 4)
        layers = {}
        for L in range(nlayers):
            counts = {e: float(rng.randint(0, 30)) for e in range(n)}
            if sum(counts.values()) == 0:
                counts[0] = 1.0
            layers[L] = LayerHeatmap.from_counts(L, counts, n)
        hw = HardwareModel(top_k=1, expert_bytes=1000, n_experts_per_layer=n,
                           b_ram_bytes_per_s=10e9, b_hbm_bytes_per_s=rng.choice([200e9, 800e9]))
        S = rng.randint(1, nlayers * n)
        c = rng.choice([0.05, 0.2, 0.5, 1.0, 2.0]) * hw.unit_saving_s
        budget = S * hw.expert_bytes
        p = solve(layers, hw, budget, c)
        best_val, best_combo = _brute_force_peak(layers, hw, budget, c)
        assert p.total_saving_s <= best_val + 1e-12, "solve can never exceed the true optimum"
        assert abs(p.total_saving_s - best_val) < 1e-9, (
            f"trial {trial}: solve {p.total_saving_s} != brute {best_val} "
            f"(combo {best_combo}, S={S}, c/us={c/hw.unit_saving_s})")


def test_real_campaign_heatmap_dp_uses_the_budget():
    """D-268 (exact multiple choice knapsack DP) on the REAL c2 heatmap: at the reviewer's cell (c=2.5ms, ~1% budget) the exact DP
    must spend materially MORE of the budget than the old whole-segment greedy left idle, and
    never exceed it. (The reviewer showed 62/307 slots used pre-fix with layer 0 @ m=172 fitting.)"""
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "evidence",
                        "profiling-qwen397b", "campaign", "c2-heatmap.json")
    if not os.path.exists(path):
        pytest.skip("campaign heatmap not present")
    from ff_swarm.sizing import load_heatmap
    layers, meta = load_heatmap(path)
    hw = _hw(k=8, E=7 * 1024 * 1024, n=512, b_ram=20e9, b_hbm=700e9)
    budget = int(0.01 * 60 * 512 * hw.expert_bytes)   # ~1% budget, the reviewer's cell
    S = budget // hw.expert_bytes
    p = solve(layers, hw, budget, c=2.5e-3)
    assert p.slots_used <= p.slots_budget, "never over-commit the budget"
    # the exact DP must not idle a large fraction of the budget when positive-value slots remain.
    assert p.slots_used >= 0.9 * S, f"the exact DP should consume most of the budget: {p.slots_used}/{S}"


def test_real_campaign_heatmap_loads_and_solves():
    """The real 397B campaign heatmap loads, exposes real per-layer CDFs, and solves to a placement."""
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "evidence",
                        "profiling-qwen397b", "campaign", "c2-heatmap.json")
    if not os.path.exists(path):
        pytest.skip("campaign heatmap not present")
    from ff_swarm.sizing import load_heatmap
    layers, meta = load_heatmap(path)
    assert len(layers) == 60
    n = next(iter(layers.values())).n_experts
    assert n == 512
    # per-layer curves genuinely differ (not one global curve)
    h1_by_layer = [layers[L].H(8) for L in layers]
    assert max(h1_by_layer) - min(h1_by_layer) > 1e-6, "per-layer CDFs must differ"
    hw = _hw(k=8, E=7 * 1024 * 1024, n=512, b_ram=20e9, b_hbm=700e9)
    # a VRAM budget for ~10% coverage across the model
    budget = int(0.10 * 60 * 512 * hw.expert_bytes)
    p = solve(layers, hw, budget, c=2.0e-3)
    assert p.slots_used <= p.slots_budget
    assert p.n_intercept + p.n_decline_gpu + p.n_decline_cpu == 60
