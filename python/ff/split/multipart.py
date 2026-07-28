"""Multi-part GGUF source support (D-254 (multi-part source ingestion + staged eviction)).

At 397B scale the standard GGUF distribution format is the ``llama-gguf-split``
multi-part set (``<stem>-00001-of-00007.gguf`` …): each part is a well-formed GGUF
carrying ``split.no`` / ``split.count`` / ``split.tensors.count`` KVs, part 1 carries
the full model KV section, and tensors are distributed across parts at tensor
boundaries (never split mid-tensor). The stock ``GGUFReader`` reads exactly ONE file,
so ``ff model split`` / ``ff model inspect`` on part 1 silently see a truncated model (SI-038 —
the qwen397b campaign's Stage-2 finding: 9 of 60 layers visible).

This module adds:

* :func:`find_parts` — detect + validate the complete part set from any one part path.
* :class:`MultiPartReader` — a ``GGUFReader``-shaped union façade over the ordered
  parts: ``.tensors`` is the concatenation in part order; ``.fields`` / ``.get_field``
  / ``.alignment`` come from part 1 with the ``split.*`` KVs STRIPPED (derived
  artifacts must never claim to be split files); ``part_index`` maps a tensor to its
  owning part; ``release_part`` closes a part's mmap and optionally unlinks it — the
  staged-eviction hook that lets a 2×model-size split fit a smaller working tier
  (run.py ``evict_consumed_parts``).

The façade exposes exactly the surface ``run.py``'s pipeline consumes (classify /
plan / source_check / writers all take ``reader.tensors`` + ``reader.get_field`` +
``reader.fields`` + ``reader.alignment``); nothing downstream changes shape.
"""

from __future__ import annotations

import re
from pathlib import Path

from gguf import GGUFReader
from gguf.constants import Keys

from .errors import EXIT_SOURCE, FFSplitError

# llama-gguf-split naming: <stem>-NNNNN-of-MMMMM.gguf (1-based file numbering).
_PART_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")

# split.* KVs are per-part structure, never model facts — stripped from the façade so
# copy_source_kvs can't bake them into head/shards (a head claiming split.count=7
# would send the C++ loader hunting for 6 nonexistent siblings).
SPLIT_KEYS = frozenset({
    Keys.Split.LLM_KV_SPLIT_NO,
    Keys.Split.LLM_KV_SPLIT_COUNT,
    Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT,
})

# gguf-py's GGUFReader synthesizes three structural entries in ``.fields`` for EVERY
# GGUF (the file header, not model KVs): version, tensor_count, kv_count. They carry
# no model facts and are present on every part, so a per-part KV allowlist must admit
# them (verified against real llama-gguf-split output at b9867).
_HEADER_FIELDS = frozenset({"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"})

# The EXACT KV set the upstream splitter writes on a tail part (part index > 0):
# only the structural header + split.* KVs. The full model KV section is copied into
# part 1 alone — ``gguf_set_kv(ctx_out, ctx_gguf)`` is guarded by ``if (i_split == 0)``
# in tools/gguf-split/gguf-split.cpp:234-240; tail splits get only LLM_KV_SPLIT_{NO,
# COUNT,TENSORS_COUNT}. This is the validated precondition that makes the downstream
# part-1-only namespace/KV checks (canonical.py) structurally sound for every accepted
# input: a tail part physically cannot carry a model KV (e.g. a namespace marker) that
# the part-1-only read would miss.
_TAIL_PART_ALLOWED_KEYS = _HEADER_FIELDS | SPLIT_KEYS


def find_parts(source_path):
    """Return the ordered, complete list of part paths if ``source_path`` names a
    member of a multi-part set, else ``None`` (single-file source — the unchanged
    path). An INCOMPLETE set is fatal (exit 3): a silent partial split is exactly
    the truncated-model failure this module exists to close."""
    source_path = Path(source_path)
    m = _PART_RE.match(source_path.name)
    if m is None:
        return None
    count = int(m.group("count"))
    if count <= 1:
        return None
    stem = m.group("stem")
    parts = [source_path.parent / f"{stem}-{i:05d}-of-{count:05d}.gguf"
             for i in range(1, count + 1)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise FFSplitError(
            EXIT_SOURCE,
            f"multi-part source incomplete: {source_path.name} declares {count} parts; "
            f"missing {missing}", branch="source-parse")
    return parts


class MultiPartReader:
    """A ``GGUFReader``-shaped union façade over an ordered multi-part GGUF set."""

    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]
        self._readers = []
        for p in self.paths:
            try:
                self._readers.append(GGUFReader(p))
            except Exception as exc:  # noqa: BLE001 — mapped to the §8 source-parse exit
                raise FFSplitError(EXIT_SOURCE, f"cannot parse source GGUF part {p}: {exc}",
                                   branch="source-parse") from exc

        # Per-part split.* validation: every part must declare the same count == the
        # set size, with monotonically increasing split.no (llama-gguf-split writes
        # 0-based; accept any consistent base to stay convention-tolerant).
        nos = []
        for i, r in enumerate(self._readers):
            no_f = r.get_field(Keys.Split.LLM_KV_SPLIT_NO)
            cnt_f = r.get_field(Keys.Split.LLM_KV_SPLIT_COUNT)
            if no_f is None or cnt_f is None:
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"{self.paths[i].name}: missing split.no/split.count KVs — not a "
                    f"multi-part member despite the -of- filename", branch="source-parse")
            if int(cnt_f.contents()) != len(self._readers):
                raise FFSplitError(
                    EXIT_SOURCE,
                    f"{self.paths[i].name}: split.count={int(cnt_f.contents())} != "
                    f"{len(self._readers)} files present", branch="source-parse")
            # Structural precondition: enforce the upstream first-part-only KV layout.
            # A tail part (file index > 0) may carry ONLY the header + split.* KVs. Any
            # other KV — a model fact, an artifact/namespace marker — means the full KV
            # section did not live on part 1 alone, so the downstream part-1-only checks
            # would be reading an incomplete view. Reject loud rather than launder it.
            if i > 0:
                stray = sorted(set(r.fields) - _TAIL_PART_ALLOWED_KEYS)
                if stray:
                    raise FFSplitError(
                        EXIT_SOURCE,
                        f"{self.paths[i].name}: tail part carries non-split KV(s) {stray}; "
                        f"the upstream gguf-split convention writes the full model KV "
                        f"section on part 1 only, so a model/namespace KV on a later part "
                        f"would launder past the part-1-only source checks",
                        branch="multipart-kv-on-tail-part")
            nos.append(int(no_f.contents()))
        if nos != list(range(nos[0], nos[0] + len(nos))):
            raise FFSplitError(EXIT_SOURCE,
                               f"multi-part set out of order: split.no sequence {nos}",
                               branch="source-parse")

        r0 = self._readers[0]
        self.fields = {k: v for k, v in r0.fields.items() if k not in SPLIT_KEYS}
        self.alignment = r0.alignment

        self.tensors = []
        self._part_of: dict[str, int] = {}
        for i, r in enumerate(self._readers):
            for t in r.tensors:
                if t.name in self._part_of:
                    raise FFSplitError(
                        EXIT_SOURCE,
                        f"duplicate tensor {t.name!r} across parts "
                        f"{self.paths[self._part_of[t.name]].name} and {self.paths[i].name}",
                        branch="source-parse")
                self._part_of[t.name] = i
                self.tensors.append(t)

    # -- GGUFReader surface ---------------------------------------------------
    def get_field(self, key):
        return self.fields.get(key)

    # -- multi-part extras ----------------------------------------------------
    @property
    def n_parts(self) -> int:
        return len(self.paths)

    def part_index(self, tensor_name: str) -> int:
        return self._part_of[tensor_name]

    def release_part(self, i: int, *, unlink: bool = False) -> None:
        """Close part ``i``'s mmap (and optionally delete the file). The CALLER
        owns the safety argument: every tensor of part ``i`` must already be fully
        consumed — any later ``.data`` touch on an evicted part is a hard fault by
        design (loud, never silently wrong)."""
        r = self._readers[i]
        if r is None:
            return
        self._readers[i] = None
        try:
            mm = getattr(r.data, "_mmap", None)
            if mm is not None:
                mm.close()
        except (BufferError, ValueError):
            # Live exported views keep the map open; the unlink below still frees
            # the disk space once the process exits (POSIX unlinked-open semantics).
            pass
        if unlink:
            self.paths[i].unlink(missing_ok=True)

    def released(self, i: int) -> bool:
        return self._readers[i] is None
