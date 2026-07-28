"""upstream 4.6.4 (transport bind/connect validation)."""

from __future__ import annotations

import pytest

from ff_swarm import (
    SwarmValidationError,
    E_CONNECT_WILDCARD,
    E_ENDPOINT,
    E_WORKER_SHAPE,
    W_SCALAR_TCP,
    validate,
)

from _helpers import base, clone

WORKER = 1  # index of the-reference-workstation-worker in boxes[0].nodes


def _transport(d):
    return d["boxes"][0]["nodes"][WORKER]["transport"]


def _codes(exc):
    return [i.code for i in exc.value.issues]


def _raises(d):
    with pytest.raises(SwarmValidationError) as ei:
        validate(d)
    return ei


def test_scalar_ipc_accepted():
    res = validate(base())
    reop = res.swarm.boxes[0].nodes[WORKER].transport.reop
    assert reop.bind == reop.connect


def test_object_form_accepted():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://*:5556", "connect": "tcp://expert-box.example:5556"}
    res = validate(d)
    reop = res.swarm.boxes[0].nodes[WORKER].transport.reop
    assert reop.bind == "tcp://*:5556"
    assert reop.connect == "tcp://expert-box.example:5556"


def test_bind_wildcard_star_ok():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://*:5556", "connect": "tcp://10.0.0.1:5556"}
    validate(d)  # no raise


def test_bind_wildcard_zeros_ok():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://0.0.0.0:5556", "connect": "tcp://10.0.0.1:5556"}
    validate(d)  # no raise


def test_connect_wildcard_star_fatal():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://*:5556", "connect": "tcp://*:5556"}
    ei = _raises(d)
    assert E_CONNECT_WILDCARD in _codes(ei)
    assert any(i.code == E_CONNECT_WILDCARD and i.path.endswith(".connect") for i in ei.value.issues)


def test_connect_wildcard_zeros_fatal():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://*:5556", "connect": "tcp://0.0.0.0:5556"}
    ei = _raises(d)
    assert E_CONNECT_WILDCARD in _codes(ei)


def test_missing_scheme_rejected():
    d = base()
    _transport(d)["reop"] = "5556"
    ei = _raises(d)
    assert E_ENDPOINT in _codes(ei)


def test_bad_port_rejected():
    for bad in ("tcp://host:0", "tcp://host:70000", "tcp://host:abc"):
        d = base()
        _transport(d)["reop"] = {"bind": "tcp://*:5556", "connect": bad}
        ei = _raises(d)
        assert E_ENDPOINT in _codes(ei), bad


def test_garbage_uri_rejected():
    d = base()
    _transport(d)["reop"] = "not a uri"
    ei = _raises(d)
    assert E_ENDPOINT in _codes(ei)


def test_unknown_scheme_rejected():
    d = base()
    _transport(d)["reop"] = "inproc://foo"
    ei = _raises(d)
    assert E_ENDPOINT in _codes(ei)


def test_object_missing_bind_or_connect_rejected():
    d = base()
    _transport(d)["reop"] = {"bind": "tcp://*:5556"}
    ei = _raises(d)
    assert E_ENDPOINT in _codes(ei)


def test_scalar_tcp_warns():
    d = base()
    _transport(d)["reop"] = "tcp://expert-box.example:5556"
    res = validate(d)  # valid, but with a warning
    assert any(w.code == W_SCALAR_TCP for w in res.warnings)


def test_worker_missing_one_endpoint_fails():
    d = base()
    del _transport(d)["preload"]
    ei = _raises(d)
    assert E_WORKER_SHAPE in _codes(ei)
