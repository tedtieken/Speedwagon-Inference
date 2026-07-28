"""ff42_gen — assemble the full group-4.2 artifact tree for ctest (test-plan §A1).

Standalone (runs outside pytest, driven by scripts/gen_ff42_artifacts.sh):
  1. generate the pinned ff_fixtures toys,
  2. `ff split` toy_moe_pattern_b twice (head_ghost + head_prefill_local, same
     shard set — the §5.6 two-head workflow) and toy_moe_shexp once (head_ghost),
  3. copy a raw source .gguf,
  4. run the ff42_negatives mutation engine for the rejection + adjacent fixtures.

Everything lands in one output dir handed to ctest via FF42_ARTIFACT_DIR. See
ffseam _sahltt/IMPLEMENTATION_DECISIONS.md D-041 (4.2 artifact harness).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

# tests/ on sys.path for the shared split helpers + the negatives engine.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ff_fixtures
from gguf import GGUFReader, GGUFWriter
from ff.split.gguf_io import copy_source_kvs
from ff_fixtures.spec import FixtureSpec, PATTERN_FUSED, default_specs
from _split_helpers import do_split
import ff42_negatives


def _write_legacy_prefill_head(source: Path, output: Path, arch: str, n_layers: int) -> None:
    """Construct a full legacy v2 head solely for permanent reader compatibility tests."""
    reader = GGUFReader(source)
    writer = GGUFWriter(output, arch)
    copy_source_kvs(reader, writer, arch)
    writer.add_uint32("speedwagon.schema_version", 2)
    writer.add_string("speedwagon.file_kind", "head_prefill_local")
    writer.add_uint32("speedwagon.n_layers", n_layers)
    writer.add_bool("speedwagon.head_built_with_prefill_local", True)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file(output)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def generate(out: Path) -> dict:
    out = Path(out)
    # Idempotent: wipe and regenerate (ff_fixtures pins make this deterministic;
    # `ff split` refuses to overwrite, so a clean slate is required each run).
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    specs = default_specs()

    fx = out / "fixtures"
    paths = ff_fixtures.generate_all(fx)

    # -- pattern_b: canonical head plus an explicit legacy full-head reader fixture --
    pb_src, pb_spec = paths["toy_moe_pattern_b"], specs["toy_moe_pattern_b"]
    _, _, head_ghost, _ = do_split(pb_spec, pb_src, out / "pb_ghost")

    # Stable names in the artifact root. The prefill head is test-only legacy data;
    # production canonical splitting never emits it.
    head_ghost_c   = out / "head_ghost.gguf_ff"
    head_prefill_c = out / "head_prefill_local.gguf_ff"
    source_c       = out / "toy_source.gguf"
    shutil.copyfile(head_ghost, head_ghost_c)
    _write_legacy_prefill_head(pb_src, head_prefill_c, pb_spec.arch, pb_spec.n_layers)
    shutil.copyfile(pb_src, source_c)

    # SI-043: a real, tiny, loadable qwen35moe source whose model metadata says
    # expert_used_count=8.  It is intentionally loaded unarmed by the C++
    # provision regression, reproducing the frontend target model after the
    # one-shot live override was consumed by common_fit_params' probe.
    q35_spec = FixtureSpec(
        id="toy_qwen35moe_top8", arch="qwen35moe", pattern=PATTERN_FUSED,
        n_layers=2, n_experts=8, top_k=8, hidden=64, n_ff_exp=96,
        n_head=2, n_kv_head=1, head_dim=32, vocab=64,
        expert_dtype="f16", n_shared=1, n_ff_shexp=96,
        seed=43, loadable=True, qwen35_full_attention_only=True,
    )
    q35_src = ff_fixtures.generate_fixture(q35_spec, fx)
    q35_c = out / "qwen35moe_top8_source.gguf"
    shutil.copyfile(q35_src, q35_c)

    # a REAL shard from the ghost split (for 4.2.10-shard-to-loader)
    shard_dir = out / "pb_ghost" / "out"
    shard = next(shard_dir.glob("model-layer-*-expert-*.gguf_ff"))
    shard_c = out / "real_shard.gguf_ff"
    shutil.copyfile(shard, shard_c)
    shard_gguf = out / "real_shard_renamed.gguf"  # extension-independent probe
    shutil.copyfile(shard, shard_gguf)

    # -- shexp head (qwen2moe) -------------------------------------------------
    sx_src, sx_spec = paths["toy_moe_shexp"], specs["toy_moe_shexp"]
    _, _, shexp_head, _ = do_split(sx_spec, sx_src, out / "sx_ghost", prefill_local=False)
    shexp_head_c = out / "head_ghost_shexp.gguf_ff"
    shutil.copyfile(shexp_head, shexp_head_c)

    # -- negatives + positive variants ----------------------------------------
    manifest = ff42_negatives.build_negatives(head_ghost_c, head_prefill_c,
                                              shexp_head_c, out)
    manifest.update(ff42_negatives.build_positive_variants(
        head_ghost_c, head_prefill_c, source_c, out))

    # positives / role-mismatch that the C++ side consumes by fixed name
    manifest["head_ghost"]        = (head_ghost_c.name, "")
    manifest["head_prefill_local"] = (head_prefill_c.name, "")
    manifest["head_ghost_shexp"]  = (shexp_head_c.name, "")
    manifest["toy_source"]        = (source_c.name, "")
    manifest["qwen35moe_top8_source"] = (q35_c.name, "")
    manifest["real_shard"]        = (shard_c.name, "file_kind_expert_shard")
    manifest["real_shard_renamed"] = (shard_gguf.name, "file_kind_expert_shard")

    lines = [f"{fid}\t{rel}\t{branch}" for fid, (rel, branch) in sorted(manifest.items())]
    (out / "negatives_manifest.tsv").write_text("\n".join(lines) + "\n")
    return manifest


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = generate(Path(a.out))
    print(f"[ff42_gen] wrote {len(m)} artifacts to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
