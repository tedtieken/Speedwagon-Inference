"""Pure runtime-cross-check predicates that T9 (the Builder) wires with runtime
inputs. Shipped and unit-tested here (the logic halves of tests 4.6.6 / 4.6.x);
the runtime data channels (GGUF ``file_kind``, engine ``n_ubatch``) arrive in T9.

These are the schema-level logic only — no filesystem or GGUF I/O here.
"""

from __future__ import annotations

from .errors import E_BATCH_COHERENCE, E_PREFILL_FILEKIND, SwarmIssue, SwarmValidationError

# The head file kind that carries full local expert weights usable during prefill.
_PREFILL_LOCAL_FILE_KIND = "head_prefill_local"


def check_prefill_local_file_kind(prefill_local: bool, file_kind: str) -> None:
    """4.6.6 logic (swarm_yaml §7 / head_path requirements by mode).

    Fatal iff ``prefill_local=True`` and ``file_kind != 'head_prefill_local'`` —
    prefill against local weights needs a head file that actually carries them.
    ``head_prefill_local`` is accepted under ``prefill_local=False`` too (full
    weights, merely unused during decode). The error names BOTH values
    (diagnosability — §7's third bullet).
    """
    if prefill_local and file_kind != _PREFILL_LOCAL_FILE_KIND:
        raise SwarmValidationError([SwarmIssue(
            E_PREFILL_FILEKIND, "operational.prefill_local",
            f"prefill_local={prefill_local} requires a head file of kind "
            f"{_PREFILL_LOCAL_FILE_KIND!r}, but the head file is {file_kind!r}")])


def check_batch_size_coherence(
    n_ubatch: int,
    max_tokens_per_request: int,
    *,
    n_ubatch_source: str,
    max_tokens_source: str,
) -> None:
    """4.6.x logic (swarm_yaml §7 "Batch-size coherence").

    Fatal iff ``n_ubatch > max_tokens_per_request`` (the Dispatcher never splits
    requests, so validation time is the only friendly failure point). The error
    names both values AND both sources.
    """
    if n_ubatch > max_tokens_per_request:
        raise SwarmValidationError([SwarmIssue(
            E_BATCH_COHERENCE, "operational.max_tokens_per_request",
            f"n_ubatch={n_ubatch} (from {n_ubatch_source}) exceeds "
            f"max_tokens_per_request={max_tokens_per_request} (from {max_tokens_source})")])
