"""ff44_gen — live-harness artifact generator for the C++<->Python round-trip (todo-9 / T8).

Standalone (runs outside pytest, driven by scripts/run_ff44_live.sh). Mirrors ff42_gen:
generate the pinned pattern-B toy, `ff split` it (head_ghost + shards), then render a
per-run swarm.yaml with endpoints rewritten to per-run tmpdir ipc:// paths + a flat
facts.txt the C++ Dispatcher reads (no YAML dependency in C++ — spec OQ3).

The existing ff_worker / ff_fixtures packages are READ-ONLY; this is an additive test-side
generator (spec: "New additive test-side generator scripts are permitted").

Wire dtype: the C++ MoE activation is the F32 residual stream, so the on-wire activation
dtype is fp32; the generated swarm's model.metadata.activation_dtype is set to "fp32" so
the Receiver's validator matches (this override is now redundant with the fp32 fixture
default, D-142 (swarm-emission default fp32), but kept explicit so this generator does
not silently depend on it). All
other metadata is rendered from the same FixtureSpec the GGUF header is.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml

import ff_fixtures
from ff_fixtures.spec import default_specs
from ff_fixtures.swarm import (
    PROFILE_SINGLE, PROFILE_SPLIT, build_swarm_dict,
)
from _split_helpers import do_split
from ff.meta_package import create_meta_package

WIRE_DTYPE = "fp32"   # the C++ residual-stream activation is F32 (arch)


def _rewrite_endpoints(swarm: dict, ipc_root: Path) -> dict:
    """Point every worker node's transport at short per-run ipc:// paths under ipc_root
    (the fixture default ipc:///tmp/ff/<node> is collision-prone; ipc path limit ~107B, so
    keep names short: <ipc_root>/<i><m|r|p>)."""
    idx = 0
    for box in swarm["boxes"]:
        for node in box["nodes"]:
            if node.get("role") != "worker":
                continue
            base = str(ipc_root)
            node["transport"] = {
                "management": f"ipc://{base}/{idx}m",
                "reop":       f"ipc://{base}/{idx}r",
                "preload":    f"ipc://{base}/{idx}p",
            }
            idx += 1
    swarm["model"]["metadata"]["activation_dtype"] = WIRE_DTYPE
    return swarm


def _worker_nodes(swarm: dict) -> list:
    out = []
    for box in swarm["boxes"]:
        for node in box["nodes"]:
            if node.get("role") == "worker":
                out.append(node)
    return out


def _owner_map(spec, profile: str, n_workers: int) -> dict:
    """(layer, expert) -> worker index (0-based, in node order). Single: all -> 0.
    Split: experts 0..half-1 -> 0, half..n-1 -> 1 (matches split_lane_expected_assignments)."""
    half = spec.n_experts // 2
    owners = {}
    for L in range(spec.n_layers):
        for e in range(spec.n_experts):
            if profile == PROFILE_SINGLE:
                owners[(L, e)] = 0
            else:
                owners[(L, e)] = 0 if e < half else 1
    return owners


REPO_ROOT = Path(__file__).resolve().parents[2]   # /path/to/speedwagon


def _write_facts(path: Path, *, head: Path, source: Path, spec, profile: str,
                 workers: list, owners: dict, swarm_path: Path,
                 meta_package: Path) -> None:
    lines = []
    lines.append(f"repo_root {REPO_ROOT}")
    lines.append(f"swarm_path {swarm_path}")
    lines.append(f"meta_package {meta_package}")
    lines.append(f"head_path {head}")
    lines.append(f"source_path {source}")
    lines.append(f"n_layers {spec.n_layers}")
    lines.append(f"hidden {spec.hidden}")
    lines.append(f"top_k {spec.top_k}")
    lines.append(f"n_experts {spec.n_experts}")
    lines.append(f"activation_dtype {WIRE_DTYPE}")
    for L in range(spec.n_layers):
        lines.append(f"layer_mode {L} intercept")
    for i, node in enumerate(workers):
        t = node["transport"]
        lines.append(f"receiver {i} {node['name']} {t['management']} {t['reop']} {t['preload']}")
    for (L, e), w in sorted(owners.items()):
        lines.append(f"owner {L} {e} {w}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(out: Path) -> None:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    ipc_root = out / "ipc"
    ipc_root.mkdir(parents=True, exist_ok=True)

    specs = default_specs()
    fx = out / "fixtures"
    paths = ff_fixtures.generate_all(fx)
    pb_src, pb_spec = paths["toy_moe_pattern_b"], specs["toy_moe_pattern_b"]

    # one ghost split -> head + full shard set (both profiles share the shards).
    _, _, head, out_dir = do_split(pb_spec, pb_src, out / "split", prefill_local=False)
    head_c = out / "head.gguf_ff"
    source_c = out / "toy_source.gguf"
    shutil.copyfile(head, head_c)
    shutil.copyfile(pb_src, source_c)

    for profile, tag in ((PROFILE_SINGLE, "single"), (PROFILE_SPLIT, "split")):
        swarm = build_swarm_dict(pb_spec, profile, full_model_path=str(source_c),
                                 head_path=str(head_c), shard_root=str(out_dir))
        intercept = dict(swarm["placement"]["rules"][1])
        intercept.pop("layer_range", None)
        intercept["layer_range"] = [0, pb_spec.n_layers - 1]
        swarm["placement"]["rules"] = [intercept]
        swarm = _rewrite_endpoints(swarm, ipc_root)
        pdir = out / tag
        pdir.mkdir(parents=True, exist_ok=True)
        sw_path = pdir / "swarm.yaml"
        sw_path.write_text(yaml.safe_dump(swarm, sort_keys=False, allow_unicode=True),
                           encoding="utf-8")
        package = create_meta_package(
            manifest_path=out_dir / "manifest.yaml", config_path=sw_path,
            out_dir=pdir / "deployment-package")
        workers = _worker_nodes(swarm)
        owners = _owner_map(pb_spec, profile, len(workers))
        _write_facts(pdir / "facts.txt", head=head_c, source=source_c, spec=pb_spec,
                     profile=profile, workers=workers, owners=owners, swarm_path=sw_path,
                     meta_package=package)
        # emit the worker node names so the shell harness can launch each --as <node>.
        (pdir / "nodes.txt").write_text(
            "\n".join(n["name"] for n in workers) + "\n", encoding="utf-8")

    print(f"[ff44_gen] wrote live artifacts to {out} (single + split profiles)")


def _main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    generate(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
