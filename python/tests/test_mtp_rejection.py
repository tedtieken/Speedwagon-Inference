"""upstream 4.6.y (MTP placement rejection, schema leg via injected mtp_layers)."""

from __future__ import annotations

import pytest

from ff_swarm import (
    MTP_SCOPE_PHRASE,
    SwarmValidationError,
    E_LAYER_COVERAGE,
    E_LAYER_UNKNOWN,
    E_MTP_PLACEMENT,
    validate,
)

from _helpers import LANE, base

# A valid base covering [0,48); layer 48 is the declared MTP block index.
INTERCEPT_48 = {"layer": 48, "mode": "intercept", "experts": [{"expert_range": [0, 127], "lane": LANE}]}
DECLINE_48 = {"layer": 48, "mode": "decline"}
DENSE_48 = {"layer": 48, "mode": "dense"}


def _mtp_issue(d, mtp):
    with pytest.raises(SwarmValidationError) as ei:
        validate(d, mtp_layers=mtp)
    return ei.value


def test_intercept_on_declared_mtp_index_rejected():
    d = base()
    d["placement"]["rules"].append(INTERCEPT_48)
    err = _mtp_issue(d, [48])
    mtp = [i for i in err.issues if i.code == E_MTP_PLACEMENT]
    assert mtp, "expected E_MTP_PLACEMENT"
    assert any(MTP_SCOPE_PHRASE in i.message for i in mtp)


def test_decline_on_declared_mtp_index_rejected():
    d = base()
    d["placement"]["rules"].append(DECLINE_48)
    err = _mtp_issue(d, [48])
    mtp = [i for i in err.issues if i.code == E_MTP_PLACEMENT]
    assert mtp
    assert any(MTP_SCOPE_PHRASE in i.message for i in mtp)


def test_undeclared_out_of_range_is_unknown_layer():
    d = base()
    d["placement"]["rules"].append(INTERCEPT_48)
    err = _mtp_issue(d, None)
    codes = [i.code for i in err.issues]
    assert E_LAYER_UNKNOWN in codes
    assert E_MTP_PLACEMENT not in codes
    assert all(MTP_SCOPE_PHRASE not in i.message for i in err.issues)


def test_mtp_and_unknown_error_texts_distinct():
    d = base()
    d["placement"]["rules"].append(INTERCEPT_48)
    mtp_err = _mtp_issue(d, [48])
    unknown_err = _mtp_issue(d, None)
    mtp_msg = next(i.message for i in mtp_err.issues if i.code == E_MTP_PLACEMENT)
    unknown_msg = next(i.message for i in unknown_err.issues if i.code == E_LAYER_UNKNOWN)
    assert MTP_SCOPE_PHRASE in mtp_msg
    assert MTP_SCOPE_PHRASE not in unknown_msg
    assert mtp_msg != unknown_msg


def test_dense_on_declared_mtp_index_rejected_without_scope_phrase():
    # Edge E2: spec is silent on dense-on-MTP; reject with a dedicated non-scope
    # error so the normative phrase is not diluted.
    d = base()
    d["placement"]["rules"].append(DENSE_48)
    err = _mtp_issue(d, [48])
    codes = [i.code for i in err.issues]
    assert E_MTP_PLACEMENT not in codes
    assert E_LAYER_UNKNOWN in codes
    assert all(MTP_SCOPE_PHRASE not in i.message for i in err.issues)
    assert any("MTP block index 48" in i.message for i in err.issues)


def test_mtp_indices_do_not_affect_main_coverage():
    # base already covers [0,48) exactly; the MTP-targeting rule must fail ONLY
    # with the MTP issue — no spurious layer-coverage error.
    d = base()
    d["placement"]["rules"].append(INTERCEPT_48)
    err = _mtp_issue(d, [48])
    codes = [i.code for i in err.issues]
    assert E_MTP_PLACEMENT in codes
    assert E_LAYER_COVERAGE not in codes
