"""ff47_e2e_gen — E2E self-provisioning artifact generator (todo-11 / T10, Phase E).

Unlike ff44 (which emits single- and split-lane deployment profiles), this builds the
exact split-profile swarm.yaml consumed by ``ff run``, creates its canonical deployment
meta-package, and carries that package path through the worker/run harness.
Emits:

  <out>/swarm.yaml      the split-profile swarm (2 workers), short ipc endpoints, fp32
  <out>/head.gguf_ff    the canonical ghost head
  <out>/shards/         the complete canonical expert bank and manifest
  <out>/deployment-package/meta-package.yaml
  <out>/facts.txt       the injected-plan baseline leg (ff-head --facts)
  <out>/nodes.txt       worker node names (the harness launches one ff-worker each)
  <out>/meta-package.txt canonical package path for subprocess environment propagation
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml

import ff_fixtures
from _split_helpers import compat_split
from ff.meta_package import create_meta_package
from ff_fixtures.spec import default_specs
from ff_fixtures.swarm import PROFILE_SPLIT, build_swarm_dict

from ff44_gen import _owner_map, _rewrite_endpoints, _worker_nodes, _write_facts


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

    source_c = out / "toy_source.gguf"
    shutil.copyfile(pb_src, source_c)
    head_c = out / "head.gguf_ff"
    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Build the FINAL swarm (split profile, short ipc, fp32), write it, THEN split with it.
    swarm = build_swarm_dict(pb_spec, PROFILE_SPLIT, full_model_path=str(source_c),
                             head_path=str(head_c), shard_root=str(shard_dir))
    # Canonical heads ghost every routed MoE layer; deployment must intercept the
    # complete main-stack roster (same expert partition, now including layer 0).
    intercept = dict(swarm["placement"]["rules"][1])
    intercept.pop("layer_range", None)
    intercept["layer_range"] = [0, pb_spec.n_layers - 1]
    swarm["placement"]["rules"] = [intercept]
    swarm = _rewrite_endpoints(swarm, ipc_root)   # short ipc endpoints + activation_dtype fp32
    sw_path = out / "swarm.yaml"
    sw_path.write_text(yaml.safe_dump(swarm, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # split -> head's swarm_yaml_sha256 == sha256(sw_path bytes) (matches ff run's recompute).
    result = compat_split(swarm_path=sw_path, source=source_c, head_out=head_c,
                          out_dir=shard_dir, prefill_local=False)
    package = create_meta_package(
        manifest_path=result.manifest_path, config_path=sw_path,
        out_dir=out / "deployment-package")

    workers = _worker_nodes(swarm)
    owners = {(layer, expert): (0 if expert < pb_spec.n_experts // 2 else 1)
              for layer in range(pb_spec.n_layers)
              for expert in range(pb_spec.n_experts)}
    _write_facts(out / "facts.txt", head=head_c, source=source_c, spec=pb_spec,
                 profile=PROFILE_SPLIT, workers=workers, owners=owners, swarm_path=sw_path,
                 meta_package=package)
    facts = (out / "facts.txt").read_text(encoding="utf-8")
    (out / "facts.txt").write_text(
        facts.replace("layer_mode 0 decline", "layer_mode 0 intercept"), encoding="utf-8")
    (out / "nodes.txt").write_text("\n".join(n["name"] for n in workers) + "\n", encoding="utf-8")
    (out / "meta-package.txt").write_text(str(package) + "\n", encoding="utf-8")
    print(f"[ff47_e2e_gen] wrote E2E artifacts to {out} (split profile, {len(workers)} workers)")


def _main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    generate(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
