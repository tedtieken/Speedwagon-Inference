"""The T9-bound pure predicates (logic halves of 4.6.6 / 4.6.x)."""

from __future__ import annotations

import pytest

from ff_swarm import SwarmValidationError
from ff_swarm.checks import check_batch_size_coherence, check_prefill_local_file_kind


@pytest.mark.parametrize(
    "prefill_local,file_kind,ok",
    [
        (True, "head_prefill_local", True),
        (True, "head_ghost", False),
        (False, "head_ghost", True),
        (False, "head_prefill_local", True),
    ],
)
def test_file_kind_matrix(prefill_local, file_kind, ok):
    if ok:
        check_prefill_local_file_kind(prefill_local, file_kind)  # no raise
    else:
        with pytest.raises(SwarmValidationError) as ei:
            check_prefill_local_file_kind(prefill_local, file_kind)
        msg = str(ei.value)
        assert str(prefill_local) in msg or "prefill_local" in msg
        assert file_kind in msg  # both values named (diagnosability)


def test_batch_coherence_exceeds_fails():
    with pytest.raises(SwarmValidationError) as ei:
        check_batch_size_coherence(
            512, 256, n_ubatch_source="engine --ubatch", max_tokens_source="operational")
    msg = str(ei.value)
    assert "512" in msg and "256" in msg
    assert "engine --ubatch" in msg and "operational" in msg


def test_batch_coherence_equal_and_below_pass():
    check_batch_size_coherence(256, 256, n_ubatch_source="e", max_tokens_source="o")
    check_batch_size_coherence(128, 256, n_ubatch_source="e", max_tokens_source="o")
