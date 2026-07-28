"""Tests for the toy-MoE GGUF fixture generator (todo-4 test-plan).

Primary source for every "the fixture declares X" claim is the written GGUF header,
read back with the fork-tree GGUFReader (lesson-10). Reader tensor ``.shape`` is in
GGUF ne-order (innermost dimension first) — the reverse of the numpy shape passed to
the writer — so expert-outermost-in-numpy means ``shape[-1] == n_expert`` here.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys

import pytest

import gguf

import ff_fixtures
from ff_fixtures import pins as pinmod
from ff_fixtures.spec import FixtureSpec, Q8_0_BLOCK_BYTES
from ff_fixtures.swarm import (
    PROFILE_SINGLE,
    PROFILE_SPLIT,
    build_swarm_dict,
    split_lane_expected_assignments,
    write_swarm_yaml,
    ACTIVATION_DTYPE,
    ACTIVATION_FN,
)

import ff_swarm

POSITIVE = ["toy_moe_pattern_a", "toy_moe_pattern_b", "toy_moe_shexp"]
ALL_IDS = ["toy_moe_pattern_a", "toy_moe_pattern_b", "toy_moe_shexp", "toy_moe_fused"]
REPO_ROOT = Path(__file__).resolve().parents[2]


# --- helpers ----------------------------------------------------------------


def _shape(t) -> tuple[int, ...]:
    return tuple(int(x) for x in t.shape)


def _by_name(reader) -> dict:
    return {t.name: t for t in reader.tensors}


def _field(reader, key):
    f = reader.get_field(key)
    return None if f is None else f.contents()


_EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps(?:\.\d+)?\.weight$")


def _moe_layers_from_header(reader) -> list[int]:
    layers = set()
    for t in reader.tensors:
        m = _EXPS_RE.match(t.name)
        if m:
            layers.add(int(m.group(1)))
    return sorted(layers)


def _routed_expert_type(reader, spec) -> str:
    """The ggml type tag of a routed expert tensor, as the swarm weight_dtype_or_quant."""
    if spec.pattern == "fused":
        name = "blk.0.ffn_gate_up_exps.weight"
    elif spec.pattern == "per_expert":
        name = "blk.0.ffn_gate_exps.0.weight"
    else:
        name = "blk.0.ffn_gate_exps.weight"
    return _by_name(reader)[name].tensor_type.name.lower()


# --- determinism & pins -----------------------------------------------------


def test_generation_byte_identical_across_processes(tmp_path):
    da, db = tmp_path / "A", tmp_path / "B"
    for d in (da, db):
        subprocess.run([sys.executable, "-m", "ff_fixtures", "--out", str(d)],
                       check=True, capture_output=True)
    for fid in ALL_IDS:
        assert pinmod.sha256_file(da / f"{fid}.gguf") == pinmod.sha256_file(db / f"{fid}.gguf"), \
            f"{fid} differs across separate processes"


def test_generated_files_match_committed_pins(all_fixtures):
    committed = pinmod.load_committed_pins()["fixtures"]
    for fid, path in all_fixtures.items():
        assert pinmod.sha256_file(path) == committed[fid]["sha256"], \
            f"{fid} SHA-256 drifted from committed pins.yaml (regenerate with --write-pins)"


def test_pins_record_toolchain():
    committed = pinmod.load_committed_pins()["toolchain"]
    assert committed == pinmod.toolchain()


# --- structural correctness (round-trip) ------------------------------------


def test_pattern_b_roundtrip(pattern_b, tmp_path):
    path, spec = pattern_b
    reader = gguf.GGUFReader(path)
    assert _field(reader, "general.architecture") == "qwen3moe"
    # §6 metadata values
    assert _field(reader, "qwen3moe.embedding_length") == spec.hidden
    assert _field(reader, "qwen3moe.expert_feed_forward_length") == spec.n_ff_exp
    assert _field(reader, "qwen3moe.block_count") == spec.n_layers
    assert _field(reader, "qwen3moe.expert_count") == spec.n_experts
    assert _field(reader, "qwen3moe.expert_used_count") == spec.top_k
    # expert tensors: 3D, expert outermost (numpy) == shape[-1] (ne), Q8_0
    tb = _by_name(reader)
    for bid in range(spec.n_layers):
        gate = tb[f"blk.{bid}.ffn_gate_exps.weight"]
        up = tb[f"blk.{bid}.ffn_up_exps.weight"]
        down = tb[f"blk.{bid}.ffn_down_exps.weight"]
        assert _shape(gate) == (spec.hidden, spec.n_ff_exp, spec.n_experts)
        assert _shape(up) == (spec.hidden, spec.n_ff_exp, spec.n_experts)
        assert _shape(down) == (spec.n_ff_exp, spec.hidden, spec.n_experts)
        for t in (gate, up, down):
            assert t.shape[-1] == spec.n_experts  # expert outermost in numpy order
            assert t.tensor_type == gguf.GGMLQuantizationType.Q8_0
    # every tensor's bytes equal the generator's arrays: regenerate and compare
    # tensor-by-tensor (type, shape, raw data) — stronger than a whole-file hash.
    regen = ff_fixtures.generate_fixture(spec, tmp_path / "regen")
    rb = _by_name(gguf.GGUFReader(regen))
    assert set(rb) == set(tb)
    for name, t in tb.items():
        assert t.tensor_type == rb[name].tensor_type
        assert _shape(t) == _shape(rb[name])
        assert t.data.tobytes() == rb[name].data.tobytes(), f"{name} data mismatch"


def test_pattern_a_per_expert_layout(pattern_a):
    path, spec = pattern_a
    reader = gguf.GGUFReader(path)
    names = set(_by_name(reader))
    for bid in range(spec.n_layers):
        for comp in ("gate", "up", "down"):
            per = [n for n in names
                   if re.match(rf"^blk\.{bid}\.ffn_{comp}_exps\.\d+\.weight$", n)]
            assert len(per) == spec.n_experts, f"blk.{bid} {comp}: {per}"
            for n in per:
                t = _by_name(reader)[n]
                assert len(t.shape) == 2, f"{n} not 2D"
                assert t.tensor_type == gguf.GGMLQuantizationType.F16
            # no packed name present
            assert f"blk.{bid}.ffn_{comp}_exps.weight" not in names


def test_pattern_b_slab_is_block_multiple(pattern_b):
    path, spec = pattern_b
    reader = gguf.GGUFReader(path)
    for t in reader.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.Q8_0 and "_exps" in t.name:
            per_expert = t.n_bytes // spec.n_experts
            assert t.n_bytes % spec.n_experts == 0, f"{t.name} bytes not divisible by n_experts"
            assert per_expert % Q8_0_BLOCK_BYTES == 0, \
                f"{t.name} per-expert slab {per_expert} not a multiple of {Q8_0_BLOCK_BYTES}"


def test_fused_fixture_shape(fused):
    path, spec = fused
    reader = gguf.GGUFReader(path)
    names = set(_by_name(reader))
    for bid in range(spec.n_layers):
        fu = _by_name(reader)[f"blk.{bid}.ffn_gate_up_exps.weight"]
        assert _shape(fu) == (spec.hidden, 2 * spec.n_ff_exp, spec.n_experts)
        # NO separate gate/up expert tensors
        assert f"blk.{bid}.ffn_gate_exps.weight" not in names
        assert f"blk.{bid}.ffn_up_exps.weight" not in names
        # separate down IS present
        assert f"blk.{bid}.ffn_down_exps.weight" in names


@pytest.mark.parametrize(
    ("fid", "expected_arch"),
    [
        ("toy_moe_pattern_b", "qwen3moe"),
        ("toy_moe_shexp", "qwen2moe"),
        ("toy_moe_fused", "qwen35moe"),
    ],
)
def test_router_top_k_metadata_for_supported_moe_architectures(
        all_fixtures, specs, fid, expected_arch):
    """The real GGUF key is architecture-scoped; its normalized meaning is one hparam."""
    spec = specs[fid]
    reader = gguf.GGUFReader(all_fixtures[fid])
    assert _field(reader, "general.architecture") == expected_arch
    assert _field(reader, f"{expected_arch}.expert_count") == spec.n_experts
    assert _field(reader, f"{expected_arch}.expert_used_count") == spec.top_k
    assert 0 < spec.top_k <= spec.n_experts


@pytest.mark.parametrize(("top_k", "match"), [(0, "top_k"), (5, "top_k")])
def test_router_top_k_zero_or_above_expert_count_is_invalid(specs, top_k, match):
    spec = replace(specs["toy_moe_pattern_b"], id=f"invalid_top_k_{top_k}", top_k=top_k)
    with pytest.raises(ValueError, match=match):
        spec.validate()


def test_si043_fork_patch_exports_and_provision_uses_canonical_top_k():
    """Keep the shipped patch and executable-side consumer on the same normalized API."""
    patch = (REPO_ROOT / "cpp/fork-patches/ff-fork.patch").read_text()
    provision = (REPO_ROOT / "cpp/ff/src/core/provision.cpp").read_text()
    assert "LLAMA_API int32_t llama_model_n_expert_used" in patch
    assert "llama_model_n_expert_used(m)" in provision
    facts_body = provision.split("ModelFacts assemble_facts", 1)[1].split("file_kind_of", 1)[0]
    assert ".expert_used_count" not in facts_body


def test_shexp_fixture_has_both_namespaces(shexp):
    path, spec = shexp
    reader = gguf.GGUFReader(path)
    names = set(_by_name(reader))
    for bid in range(spec.n_layers):
        # routed
        assert f"blk.{bid}.ffn_gate_exps.weight" in names
        assert f"blk.{bid}.ffn_down_exps.weight" in names
        # shared
        assert f"blk.{bid}.ffn_gate_inp_shexp.weight" in names
        assert f"blk.{bid}.ffn_gate_shexp.weight" in names
        assert f"blk.{bid}.ffn_up_shexp.weight" in names
        assert f"blk.{bid}.ffn_down_shexp.weight" in names


def _alignment(reader) -> int:
    a = _field(reader, "general.alignment")
    return int(a) if a else 32


def test_alignment_padding_exercised(pattern_a):
    path, _spec = pattern_a
    reader = gguf.GGUFReader(path)
    align = _alignment(reader)
    tensors = sorted(reader.tensors, key=lambda t: t.data_offset)
    padded = False
    for prev, cur in zip(tensors, tensors[1:]):
        naive_end = prev.data_offset + prev.n_bytes
        assert cur.data_offset % align == 0
        if cur.data_offset > naive_end:
            padded = True
    assert padded, "no tensor was padded — alignment padding not exercised"


@pytest.mark.parametrize("fid", ALL_IDS)
def test_offsets_aligned_all_fixtures(all_fixtures, fid):
    reader = gguf.GGUFReader(all_fixtures[fid])
    align = _alignment(reader)
    for t in reader.tensors:
        assert t.data_offset % align == 0, f"{fid}:{t.name} offset {t.data_offset} % {align} != 0"


# --- pairing with ff_swarm --------------------------------------------------


def _write_pair(spec, profile, tmp_path):
    dest = tmp_path / f"{spec.id}.{profile}.yaml"
    write_swarm_yaml(
        spec, profile, dest,
        full_model_path=f"/models/{spec.id}.gguf",
        head_path=f"/models/{spec.id}.gguf_ff",
        shard_root=f"/models/{spec.id}-shards/",
    )
    return dest


@pytest.mark.parametrize("fid", POSITIVE)
@pytest.mark.parametrize("profile", [PROFILE_SINGLE, PROFILE_SPLIT])
def test_paired_swarm_validates(specs, fid, profile, tmp_path):
    spec = specs[fid]
    dest = _write_pair(spec, profile, tmp_path)
    res = ff_swarm.load_swarm(dest)
    assert isinstance(res, ff_swarm.LoadResult)
    assert res.warnings == [], f"{fid}/{profile} warnings: {res.warnings}"


@pytest.mark.parametrize("fid", POSITIVE)
def test_swarm_metadata_matches_gguf_header(all_fixtures, specs, fid):
    spec = specs[fid]
    reader = gguf.GGUFReader(all_fixtures[fid])
    swarm = build_swarm_dict(spec, PROFILE_SINGLE, full_model_path="/m.gguf",
                             head_path="/m.gguf_ff", shard_root="/s/")
    meta = swarm["model"]["metadata"]
    arch = _field(reader, "general.architecture")
    # Header-derivable ff_split §9 cross-check fields must equal the swarm.yaml.
    assert meta["hidden_size"] == _field(reader, f"{arch}.embedding_length")
    assert meta["ffn_intermediate_size"] == _field(reader, f"{arch}.expert_feed_forward_length")
    assert meta["n_layers"] == _field(reader, f"{arch}.block_count")
    assert meta["n_routed_experts_per_layer"] == _field(reader, f"{arch}.expert_count")
    assert meta["router_top_k"] == _field(reader, f"{arch}.expert_used_count")
    shared = _field(reader, f"{arch}.expert_shared_count") or 0
    assert meta["n_shared_experts_per_layer"] == shared
    assert meta["moe_layers"] == _moe_layers_from_header(reader)
    assert meta["weight_dtype_or_quant"] == _routed_expert_type(reader, spec)
    # activation_fn / activation_dtype are arch-implicit — not stored in these toy
    # GGUF headers — so validated structurally by the swarm schema, not header
    # equality (lesson-10: only claim what the header declares).
    assert meta["activation_fn"] == ACTIVATION_FN
    assert meta["activation_dtype"] == ACTIVATION_DTYPE


@pytest.mark.parametrize("fid", POSITIVE)
def test_split_lane_covers_all_experts(specs, fid, tmp_path):
    spec = specs[fid]
    dest = _write_pair(spec, PROFILE_SPLIT, tmp_path)
    res = ff_swarm.load_swarm(dest)
    expected = split_lane_expected_assignments(spec)
    union = {}
    for w in (f"{spec.id}-worker-0", f"{spec.id}-worker-1"):
        for pair in ff_swarm.assignments_for_node(res, w):
            union[pair] = union.get(pair, 0) + 1
    assert set(union) == set(expected)
    assert all(c == 1 for c in union.values()), "an (layer, expert) covered by >1 lane"


# --- loader acceptance (b9867 loader path accepts it) -----------------------


def _llama_loads(cli, path) -> int:
    """Run stock llama-cli single-turn with stdin closed; return exit code.

    At b9868 llama-cli is conversation-only (raw completion moved to llama-completion,
    which ci.sh does not build), so the toy vocab has no working chat template and no
    token is emitted — but a load FAILURE exits non-zero before the chat loop while a
    successful load exits 0 via the single-turn EOF path. Exit 0 therefore genuinely
    proves the loader accepted the fixture (a corrupt/unloadable model exits 1). See
    lab-notes / IMPLEMENTATION_DECISIONS D-018 for the deviation from "generates 1
    token"; structural exit code only, never output text (lesson-1)."""
    proc = subprocess.run(
        [cli, "-m", str(path), "-p", "hi", "-n", "1", "-st", "-t", "2", "--no-warmup",
         "--seed", "1"],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=180,
    )
    return proc.returncode


def test_llama_cli_loads_pattern_b(llama_cli, pattern_b):
    path, _ = pattern_b
    assert _llama_loads(llama_cli, path) == 0


def test_llama_cli_loads_shexp(llama_cli, shexp):
    path, _ = shexp
    assert _llama_loads(llama_cli, path) == 0


# --- generator hygiene ------------------------------------------------------


def test_invalid_spec_rejected(tmp_path):
    bad = FixtureSpec(
        id="toy_bad", arch="qwen3moe", pattern="packed",
        n_layers=2, n_experts=4, top_k=2, hidden=50, n_ff_exp=96,
        n_head=2, n_kv_head=1, head_dim=25, vocab=64, expert_dtype="q8_0")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="hidden"):
        ff_fixtures.generate_fixture(bad, out)
    # nothing written on failure
    assert not out.exists() or list(out.iterdir()) == []


def test_cli_generates_named_subset(tmp_path):
    out = tmp_path / "only"
    subprocess.run([sys.executable, "-m", "ff_fixtures", "--out", str(out),
                    "--only", "toy_moe_pattern_b"], check=True, capture_output=True)
    files = sorted(p.name for p in out.iterdir())
    assert files == ["toy_moe_pattern_b.gguf"]
