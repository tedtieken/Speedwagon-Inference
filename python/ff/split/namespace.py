"""GGUF metadata namespace resolution — dual-read window (SI-056).

The GGUF metadata namespace was renamed ``frankenfence.*`` -> ``speedwagon.*``
(human ruling 2026-07-25; ``speedwagon.`` is the good-citizen vendor prefix in the
shared GGUF key registry, whereas ``ff``/``ffn`` is upstream's generic
feed-forward vocabulary).

Contract (write-new / read-both-INTERNAL):

* **Writers emit ONLY the new namespace** (``speedwagon.``). See ``writers.py`` /
  the ``FF`` constant. A regression test pins that no writer ever emits a legacy
  key.
* **Readers accept BOTH namespaces**, preferring ``speedwagon.`` and falling back
  to ``frankenfence.``. A single artifact must use exactly ONE namespace — mixing
  the two is fatal (the one-namespace-per-artifact rule, detected from the head).
  ``RESTAMP NOTHING``: every existing artifact set keeps its legacy keys and must
  keep loading through this dual reader.

TODO(v0.2): retire the legacy (``frankenfence.``) namespace reader once every
in-use artifact set has been re-cut on ``speedwagon.`` keys. Tracked by SI-056 and
the D-337 (metadata namespace dual-read window) retirement plan.
"""

from __future__ import annotations

from typing import Iterable

NS_NEW = "speedwagon."
NS_OLD = "frankenfence."          # TODO(v0.2): retire legacy-namespace reader (SI-056)
NAMESPACES = (NS_NEW, NS_OLD)


class NamespaceError(ValueError):
    """An artifact mixes the new and legacy metadata namespaces (one-per-artifact)."""


def is_ns_key(key: str) -> bool:
    """True iff ``key`` belongs to either metadata namespace (new or legacy)."""
    return key.startswith(NS_NEW) or key.startswith(NS_OLD)


def detect_namespace(keys: Iterable[str]) -> str:
    """Return the single metadata-namespace prefix used by ``keys``.

    ``keys`` is any iterable of KV key strings. Returns ``NS_NEW`` when no
    namespaced key is present at all (a fresh/empty header is treated as the new
    namespace). Raises :class:`NamespaceError` when BOTH namespaces appear — that
    is the fail-loud one-namespace-per-artifact rule; a mixed artifact must never
    pass silently.
    """
    keys = list(keys)
    has_new = any(k.startswith(NS_NEW) for k in keys)
    has_old = any(k.startswith(NS_OLD) for k in keys)
    if has_new and has_old:
        raise NamespaceError(
            f"artifact carries BOTH '{NS_NEW}' and '{NS_OLD}' metadata namespaces; "
            f"a canonical artifact must use exactly one namespace "
            f"(one-namespace-per-artifact rule; mixing is fatal)")
    return NS_OLD if has_old else NS_NEW
