"""Phase A — 4.6.y describe-sourced mtp re-validation + SI-003 sha basis + wiring liveness."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

import ff_swarm
from ff_swarm import MTP_SCOPE_PHRASE

from ff.builder import BuilderValidationError, compute_swarm_sha256, validate_session

from test_ff45_helpers import canonical, canonical_swarm_dict


def _mtp_swarm_dict():
    """A swarm whose placement targets block index 3 (an MTP block when n_layers=3)."""
    d = canonical_swarm_dict()
    # replace the intercept rule to target layer 3 (declared MTP), leaving 0..2 covered.
    d["placement"]["rules"] = [
        {"layer_range": [0, 2], "mode": "decline"},
        {"layer": 3, "mode": "intercept",
         "experts": [{"expert_range": [0, 3], "lane": d["boxes"][0]["nodes"][1]["lanes"][0]["name"]}]},
    ]
    return d


# --- 4.6.y describe-sourced mtp re-validation (WIRED ff_swarm.validate) -------

def test_mtp_placement_rejected_via_describe_sourced_mtp():
    d = _mtp_swarm_dict()
    with pytest.raises(ff_swarm.SwarmValidationError) as e:
        ff_swarm.validate(d, mtp_layers=[3])   # describe-sourced mtp injected (H6 hook)
    codes = {i.code for i in e.value.issues}
    assert "E_MTP_PLACEMENT" in codes
    assert MTP_SCOPE_PHRASE in str(e.value)   # "MTP execution is post-v0"


def test_unknown_layer_error_distinct_no_scope_phrase():
    d = _mtp_swarm_dict()
    # WITHOUT the mtp injection, block 3 is simply unknown (no MTP scope phrase).
    with pytest.raises(ff_swarm.SwarmValidationError) as e:
        ff_swarm.validate(d, mtp_layers=[])
    codes = {i.code for i in e.value.issues}
    assert "E_LAYER_UNKNOWN" in codes
    assert MTP_SCOPE_PHRASE not in str(e.value)


def test_builder_wires_describe_mtp_revalidation(monkeypatch):
    """Wiring-liveness (PN-6 / lesson-20): validate_session must CALL ff_swarm.validate with
    the describe-sourced mtp when describe reports it. Spy on the call."""
    loaded, responses, head_meta, swarm_dict = canonical()
    # describe reports mtp_layers=[3] on both receivers; head_meta also carries [3] so the
    # scalar cross-check agrees, isolating the re-validation call.
    for n in responses:
        responses[n]["model_metadata"]["mtp_layers"] = [3]
    from ff.builder import HeadMeta
    head_meta = HeadMeta(file_kind="head_ghost", swarm_yaml_sha256_hex=None,
                         n_layers=3, mtp_layers=(3,))

    called = {}
    import ff.builder.validate as V
    real = V.ff_swarm.validate

    def spy(data, *, mtp_layers=None):
        called["mtp"] = list(mtp_layers or [])
        return real(data, mtp_layers=mtp_layers)

    monkeypatch.setattr(V.ff_swarm, "validate", spy)
    validate_session(loaded, head_meta, responses, n_ubatch=64,
                     swarm_data=copy.deepcopy(swarm_dict))
    assert called.get("mtp") == [3], "Builder must re-validate with describe-sourced mtp"


# --- SI-003: sha basis is the swarm.yaml file bytes; content_id NEVER consulted --

def test_built_plan_sha_is_file_bytes_sha256(tmp_path):
    import yaml
    d = canonical_swarm_dict()
    p = tmp_path / "swarm.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    assert compute_swarm_sha256(p) == hashlib.sha256(p.read_bytes()).digest()
    # a comment/whitespace edit changes the sha (content_id is NOT the basis).
    p.write_text(p.read_text() + "\n# a trailing comment\n", encoding="utf-8")
    assert compute_swarm_sha256(p) == hashlib.sha256(p.read_bytes()).digest()


def test_builder_never_reads_content_id():
    """The Builder path must not read/validate/propagate manifest.content_id (Ruling 2).
    Checks actual CODE access (attribute / subscript), ignoring docstring mentions."""
    import ast
    import ff.builder.describe as D
    import ff.builder.validate as V

    class _Guard(ast.NodeVisitor):
        def visit_Attribute(self, node):
            assert node.attr != "content_id", "reads .content_id"
            self.generic_visit(node)

        def visit_Subscript(self, node):
            s = node.slice
            if isinstance(s, ast.Constant) and s.value == "content_id":
                raise AssertionError("subscripts ['content_id']")
            self.generic_visit(node)

    for mod in (V, D):
        _Guard().visit(ast.parse(Path(mod.__file__).read_text()))

