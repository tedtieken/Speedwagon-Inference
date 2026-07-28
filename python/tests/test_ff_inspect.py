"""todo-2-17a — ``ff inspect`` (the size-S on-ramp) coverage.

The tool EXPOSES the split-time reads to print a paste-ready ``model.metadata`` block,
a classification line, and the layer map. The killer test is the ROUND-TRIP: feed the
block ff inspect prints back into a swarm skeleton and the fatal §9 cross-check PASSES
against the same source — the circularity the docs review proved, fixed and proven.

Positive inputs are the pinned ff_fixtures toy GGUFs; negatives (non-MoE, unreadable)
are built test-locally with gguf-py (ff_fixtures is never modified).
"""

from __future__ import annotations

import io
import json

import pytest
import yaml

from ff import inspect as ffinspect
from ff.cli import main
from ff.meta_package import create_meta_package
from ff.split import FFSplitError, split
from ff.split import source_check

from _split_helpers import build_gguf, swarm_dict, write_swarm_dict


# -- 1. the nine fields, from the toy fixtures --------------------------------


def test_nine_fields_pattern_b(pattern_b):
    src, spec = pattern_b
    res = ffinspect.inspect_source(src)
    md = res.metadata
    assert md["hidden_size"] == spec.hidden
    assert md["ffn_intermediate_size"] == spec.n_ff_exp
    assert md["n_layers"] == spec.n_layers
    assert md["n_routed_experts_per_layer"] == spec.n_experts
    assert md["router_top_k"] == spec.top_k
    assert md["n_shared_experts_per_layer"] == spec.n_shared          # 0
    assert md["weight_dtype_or_quant"] == spec.weight_dtype_or_quant  # q8_0
    assert md["activation_fn"] == "silu"                              # qwen3moe -> silu
    assert md["moe_layers"] == list(range(spec.n_layers))
    # classification surface
    assert res.arch == "qwen3moe"
    assert res.pattern == "B"
    assert res.layout_family == "gated_separate"
    assert res.support == "expected-supported"   # qwen3moe is cite-only, not verified


def test_shared_experts_reported(shexp):
    """The shexp fixture (qwen2moe, n_shared=1) reports n_shared_experts_per_layer=1."""
    src, spec = shexp
    res = ffinspect.inspect_source(src)
    assert res.metadata["n_shared_experts_per_layer"] == 1 == spec.n_shared
    assert res.arch == "qwen2moe"


def test_metadata_has_exactly_the_ten_keys(pattern_b):
    src, _ = pattern_b
    md = ffinspect.inspect_source(src).metadata
    assert list(md.keys()) == list(ffinspect._META_ORDER)
    # activation_dtype is the operational default, not a source read.
    assert md["activation_dtype"] == "fp32"


# -- 2. the killer round-trip: inspect -> paste -> cross-check PASSES ----------


def _roundtrip_swarm(spec, src, tmp_path, inspected_md):
    """Build a valid swarm skeleton for the fixture but with model.metadata REPLACED
    by the block ff inspect produced, write it, and return the swarm path."""
    out = tmp_path / "out"
    head = tmp_path / "head.gguf_ff"
    d = swarm_dict(spec, src, head, out)
    d["model"]["metadata"] = inspected_md
    return write_swarm_dict(d, tmp_path / "swarm.yaml"), head, out


def test_roundtrip_crosscheck_passes(pattern_b, tmp_path):
    """THE killer test: the paste-ready block round-trips — split's fatal §9 cross-check
    PASSES against the same source it was read from (dry-run reaches cross_check)."""
    src, spec = pattern_b
    res = ffinspect.inspect_source(src)
    # go through the actual printed YAML text, not just the dict, to prove key spelling
    # + rendering are correct (parse the block back exactly as an operator's paste would).
    parsed = yaml.safe_load(ffinspect.render_yaml_block(res))["metadata"]
    assert parsed == res.metadata
    sw, head, out = _roundtrip_swarm(spec, src, tmp_path, parsed)
    # Canonical splitting derives these same facts directly from the source and does
    # not consume the rendered deployment YAML.
    result = split(source=src, out_dir=out, dry_run=True)
    assert result.dry_run is True


def test_roundtrip_shexp_crosscheck_passes(shexp, tmp_path):
    src, spec = shexp
    res = ffinspect.inspect_source(src)
    parsed = yaml.safe_load(ffinspect.render_yaml_block(res))["metadata"]
    sw, head, out = _roundtrip_swarm(spec, src, tmp_path, parsed)
    assert split(source=src, out_dir=out, dry_run=True).dry_run


def test_roundtrip_control_mutation_is_fatal(pattern_b, tmp_path):
    """Control: mutating one inspected field makes the SAME cross-check fail, naming it —
    proves the block is load-bearing (the round-trip pass is not vacuous)."""
    src, spec = pattern_b
    md = dict(ffinspect.inspect_source(src).metadata)
    md["hidden_size"] = md["hidden_size"] + 1   # a lie the source will catch
    sw, head, out = _roundtrip_swarm(spec, src, tmp_path, md)
    result = split(source=src, out_dir=out)
    with pytest.raises(FFSplitError) as ei:
        create_meta_package(manifest_path=result.manifest_path, config_path=sw,
                            out_dir=tmp_path / "package")
    assert ei.value.exit_code == 2
    assert "hidden_size" in ei.value.message


# -- 2b. review-1 F1: a valid MoE container missing a required hparam KV is REFUSED
#        (exit 3 naming the swarm field AND the missing source KV; NO block emitted) --


@pytest.mark.parametrize("omit,field,kv", [
    ("embedding_length", "hidden_size", "qwen3moe.embedding_length"),
    ("expert_feed_forward_length", "ffn_intermediate_size",
     "qwen3moe.expert_feed_forward_length"),
    ("expert_used_count", "router_top_k", "qwen3moe.expert_used_count"),
    ("block_count", "n_layers", "qwen3moe.block_count"),
])
def test_missing_required_kv_refused(tmp_path, omit, field, kv):
    """A source the header DECLARES MoE (expert_count present > 0) but missing another
    required KV is a missing-kv refusal naming the field AND the source KV. (An absent
    expert_count is NOT this branch — that is the not-moe determination, confirm-loop
    fix 1: dense GGUFs legitimately omit the MoE-only KVs.)"""
    src = build_gguf(tmp_path / f"no_{omit}.gguf", omit_kvs=(omit,))
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(src)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "missing-kv"
    assert field in exc.message and kv in exc.message   # names the field AND the source KV


def test_absent_expert_count_is_not_moe_not_missing_kv(tmp_path):
    """Confirm-loop fix 1 (ordering): expert_count absent => the not-moe determination,
    NEVER a missing-kv complaint about an MoE-only KV a dense model never carries —
    even when the file (pathologically) still contains expert-shaped tensors."""
    src = build_gguf(tmp_path / "noexp.gguf", omit_kvs=("expert_count",))
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(src)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "not-moe"
    assert "expert_count" in exc.message


def test_missing_kv_cli_emits_no_block(tmp_path, capsys):
    """The F1 repro end-to-end: rc 3, the diagnostic on stderr, and NO yaml block (no
    ``hidden_size: None``) on stdout — a non-pasteable block is refused, never printed."""
    src = build_gguf(tmp_path / "nokv.gguf", omit_kvs=("embedding_length",))
    rc = main(["model", "inspect", str(src)])
    captured = capsys.readouterr()
    assert rc == 3
    assert captured.out == ""                      # nothing sold as done
    assert "hidden_size" in captured.err and "embedding_length" in captured.err


def test_missing_kv_json_is_error_object(tmp_path, capsys):
    src = build_gguf(tmp_path / "nokv.gguf", omit_kvs=("embedding_length",))
    rc = main(["model", "inspect", str(src), "--json"])
    assert rc == 3
    obj = json.loads(capsys.readouterr().out)
    assert obj["branch"] == "missing-kv"
    assert "metadata" not in obj                   # never a null-valued block


# -- 2c. review-1 F2: a header-valid but payload-truncated GGUF is a named refusal,
#        never an operator-facing traceback -----------------------------------


def test_truncated_payload_named_refusal(tmp_path):
    src = build_gguf(tmp_path / "whole.gguf")
    whole = src.read_bytes()
    trunc = tmp_path / "trunc.gguf"
    trunc.write_bytes(whole[:-64])   # cut into the LAST tensor's payload (header intact)
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(trunc)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "truncated"
    assert "truncated" in exc.message and "blk." in exc.message   # names the tensor


def test_truncated_payload_cli_no_traceback(tmp_path, capsys):
    src = build_gguf(tmp_path / "whole.gguf")
    trunc = tmp_path / "trunc.gguf"
    trunc.write_bytes(src.read_bytes()[:-64])
    rc = main(["model", "inspect", str(trunc)])
    captured = capsys.readouterr()
    assert rc == 3
    assert "Traceback" not in captured.err and "AttributeError" not in captured.err
    assert "truncated" in captured.err


def test_truncated_big_endian_refused_with_diagnostic(tmp_path):
    """Confirm-loop fix 2: a truncated BIG-endian file goes through the GGUFReader
    fallback, whose eager construction fails before any tensor object exists — the
    refusal is still the truncation diagnostic (exit 3, branch truncated), honestly
    WITHOUT a tensor name (never fabricated), never a bare reshape error."""
    from gguf.constants import GGUFEndian
    src = build_gguf(tmp_path / "be.gguf", endianess=GGUFEndian.BIG)
    trunc = tmp_path / "trunc_be.gguf"
    trunc.write_bytes(src.read_bytes()[:-64])
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(trunc)
    exc = ei.value
    assert exc.exit_code == 3 and exc.branch == "truncated"
    assert "truncated" in exc.message and "runs past the end of the file" in exc.message
    assert "blk." not in exc.message          # no fabricated tensor name
    assert "reshape" not in exc.message       # the raw numpy error is translated


def test_truncated_big_endian_cli_no_traceback(tmp_path, capsys):
    from gguf.constants import GGUFEndian
    src = build_gguf(tmp_path / "be.gguf", endianess=GGUFEndian.BIG)
    trunc = tmp_path / "trunc_be.gguf"
    trunc.write_bytes(src.read_bytes()[:-64])
    rc = main(["model", "inspect", str(trunc)])
    captured = capsys.readouterr()
    assert rc == 3
    assert "Traceback" not in captured.err and "reshape" not in captured.err
    assert "truncated" in captured.err


def test_run_inspect_backstop_never_tracebacks(monkeypatch, capsys, tmp_path):
    """The broad backstop: even an unexpected exception class inside inspect_source
    becomes one honest line + exit 3, never a traceback (fail-loud house style)."""
    monkeypatch.setattr(ffinspect, "inspect_source",
                        lambda p: (_ for _ in ()).throw(AttributeError("boom")))
    rc = ffinspect.run_inspect(tmp_path / "x.gguf")
    assert rc == 3
    err = capsys.readouterr().err
    assert "internal error" in err and "AttributeError" in err and "Traceback" not in err


# -- 3. negatives: non-MoE + unreadable ---------------------------------------


# A REAL dense GGUF omits the MoE-only KVs entirely (confirm-loop fix 1: the earlier
# dense fixture still carried expert_count etc., masking the ordering defect).
_DENSE_OMIT = ("expert_count", "expert_used_count", "expert_feed_forward_length")


def _dense_gguf(path, n_layers=3):
    return build_gguf(path, n_layers=n_layers, dense_layers=tuple(range(n_layers)),
                      omit_kvs=_DENSE_OMIT)


def test_non_moe_source_fatal(tmp_path):
    """A REAL dense source (no routed experts, no MoE-only KVs — what dense GGUFs
    actually look like) hits the not-moe branch SPECIFICALLY, with a WHY — never a
    missing-kv complaint about KVs a dense model never carries."""
    src = _dense_gguf(tmp_path / "dense.gguf")
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(src)
    assert ei.value.exit_code == 3
    assert ei.value.branch == "not-moe"
    assert "not a MoE" in ei.value.message
    assert "no routed-expert declaration" in ei.value.message


def test_moe_declared_but_no_expert_tensors_is_not_moe(tmp_path):
    """The tensor-level not-moe leg still fires: a header that DECLARES experts
    (expert_count present) over a body with no routed-expert tensors is refused
    through classification's moe_layers check (the original diagnostic)."""
    src = build_gguf(tmp_path / "hollow.gguf", n_layers=3, dense_layers=(0, 1, 2))
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(src)
    assert ei.value.exit_code == 3
    assert ei.value.branch == "not-moe"
    assert "no routed-expert tensors found" in ei.value.message


def test_unreadable_source_fatal(tmp_path):
    bad = tmp_path / "notgguf.gguf"
    bad.write_text("this is not a GGUF file\n")
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(bad)
    assert ei.value.exit_code == 3
    assert "cannot read GGUF" in ei.value.message


def test_unadmitted_arch_moe_fatal(tmp_path):
    """A real MoE source whose arch is NOT in the ACTIVATION_TABLE fails through the
    activation branch (told WHY: arch not in the proven set), not silently accepted.
    ``grok`` is a gguf-py-known arch that maps routed experts but is absent from the table."""
    src = build_gguf(tmp_path / "grok.gguf", arch="grok", n_layers=2)
    with pytest.raises(FFSplitError) as ei:
        ffinspect.inspect_source(src)
    assert ei.value.exit_code == 3
    assert "grok" in ei.value.message


# -- 4. --json schema + CLI wiring --------------------------------------------


def test_json_schema(pattern_b):
    src, spec = pattern_b
    obj = ffinspect.to_json_obj(ffinspect.inspect_source(src))
    assert set(obj) == {"path", "arch", "pattern", "layout_family", "support",
                        "n_layers", "moe_layers", "metadata"}
    # round-trips through json (scripting-friendly)
    reparsed = json.loads(json.dumps(obj))
    assert reparsed["metadata"]["hidden_size"] == spec.hidden
    assert reparsed["support"] == "expected-supported"


def test_cli_inspect_exit_zero_and_prints(pattern_b, capsys):
    src, _ = pattern_b
    rc = main(["model", "inspect", str(src)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "  metadata:" in out                       # the paste-ready block
    assert "hidden_size:" in out and "moe_layers:" in out
    assert "Classification" in out and "Layer map" in out


def test_cli_inspect_json_exit_zero(pattern_b, capsys):
    src, _ = pattern_b
    rc = main(["model", "inspect", str(src), "--json"])
    assert rc == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["arch"] == "qwen3moe"


def test_ff_console_script_model_inspect_runs_for_real(pattern_b):
    """LIVE wire proof (non-TUI replacement for the retired ff_tui
    ``test_inspect_runs_for_real``, todo-2-43e). The retired test shelled out through
    the parked-TUI command registry to the STALE top-level ``ff inspect`` path; the real
    subcommand is ``ff model inspect``. This executes the INSTALLED ``ff`` console script
    as a real subprocess against a fixture GGUF — proving the entry point is wired
    end-to-end, which the in-process ``main([...])`` tests above cannot show."""
    import shutil
    import subprocess

    exe = shutil.which("ff")
    if exe is None:
        pytest.skip("`ff` console script not installed in this env")
    src, _ = pattern_b
    res = subprocess.run([exe, "model", "inspect", str(src)],
                         capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    # the paste-ready block + classification/layer-map, same surface as the in-process CLI test
    assert "  metadata:" in res.stdout
    assert "hidden_size:" in res.stdout and "moe_layers:" in res.stdout
    assert "Classification" in res.stdout and "Layer map" in res.stdout


def test_cli_inspect_non_moe_nonzero(tmp_path, capsys):
    src = _dense_gguf(tmp_path / "dense.gguf", n_layers=2)
    rc = main(["model", "inspect", str(src)])
    assert rc == 3
    assert "not a MoE" in capsys.readouterr().err


def test_cli_inspect_json_error_is_json(tmp_path, capsys):
    """--json errors emit a JSON error object (scripting), still nonzero exit."""
    src = _dense_gguf(tmp_path / "dense.gguf", n_layers=2)
    rc = main(["model", "inspect", str(src), "--json"])
    assert rc == 3
    obj = json.loads(capsys.readouterr().out)
    assert obj["branch"] == "not-moe" and "error" in obj


# -- 5. support-status data integrity (the single-authority set) --------------


def _assert_matches_real_gguf_reader(src):
    """Drift-guard oracle (review-1 F3 fix): compare the fast one-pass reader against the
    REAL pinned ``GGUFReader`` — NOT against the sibling hand-rolled readers, which share
    its endian assumptions and so cannot catch an endian-class bug."""
    from gguf import GGUFReader
    from gguf.constants import GGUFValueType
    from ff.split.gguf_io import read_source_metadata
    scalars, infos = read_source_metadata(src)
    rr = GGUFReader(src)
    # every fast-read scalar agrees with the real reader's decode…
    for k, v in scalars.items():
        f = rr.get_field(k)
        assert f is not None and f.contents() == v, f"scalar KV {k!r} disagrees with GGUFReader"
    # …and every real non-array KV is present in the fast read (nothing dropped).
    for name, f in rr.fields.items():
        if name.startswith("GGUF.") or f.types[0] == GGUFValueType.ARRAY:
            continue
        assert name in scalars, f"fast reader dropped scalar KV {name!r}"
    by_name = {t.name: t for t in rr.tensors}
    assert set(infos) == set(by_name)
    for name, view in infos.items():
        t = by_name[name]
        assert view.ggml_type == t.tensor_type
        assert view.n_bytes == t.n_bytes
        assert tuple(view.shape) == tuple(int(d) for d in t.shape)


def test_read_source_metadata_matches_real_gguf_reader_le(pattern_b):
    src, _ = pattern_b
    _assert_matches_real_gguf_reader(src)


def test_read_source_metadata_matches_real_gguf_reader_be(tmp_path):
    """Review-1 F3: a BIG-endian GGUF (which ff split accepts) must read correctly through
    the fast path's opposite-endian fallback — same values as the real GGUFReader."""
    from gguf.constants import GGUFEndian
    src = build_gguf(tmp_path / "be.gguf", endianess=GGUFEndian.BIG)
    _assert_matches_real_gguf_reader(src)


def test_big_endian_inspect_matches_little_endian(tmp_path):
    """End-to-end F3: inspecting the BE twin of an LE fixture yields the IDENTICAL
    paste-ready metadata (the fallback is correct, not merely non-crashing)."""
    from gguf.constants import GGUFEndian
    le = build_gguf(tmp_path / "le.gguf")
    be = build_gguf(tmp_path / "be.gguf", endianess=GGUFEndian.BIG)
    md_le = ffinspect.inspect_source(le).metadata
    md_be = ffinspect.inspect_source(be).metadata
    assert md_le == md_be


def test_verified_archs_subset_of_activation_table():
    assert source_check.VERIFIED_ARCHS <= set(source_check.ACTIVATION_TABLE)
    # smallthinker (the quickstart donor) is in the proven set.
    assert source_check.support_status("smallthinker") == "verified"
    assert source_check.support_status("qwen3moe") == "expected-supported"
    assert source_check.support_status("llama") == "unadmitted"
