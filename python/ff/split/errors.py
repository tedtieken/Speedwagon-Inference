"""ff-split error type + exit-code branch helpers.

Every failure in the library raises ``FFSplitError(exit_code, message)``; the CLI
maps ``.exit_code`` straight to the process exit code. Messages always NAME the
offending field / tensor / file (ff_split_v0_v8 §9 closing rule) and carry a
short branch-identifying fragment so tests can assert *which* rejection branch
fired (lesson-13) without coupling to full literal text (lesson-1,
D-012 (swarm.yaml validation implementation) precedent).

Exit-code assignments (hld §3 P7, transcribing ff_split §8 + the branches §8
leaves unassigned):

  0  success
  1  invalid arguments / missing required inputs / bad --head-out extension
  2  swarm.yaml validation failure (raised by ff_swarm, mapped by the CLI)
  3  source GGUF parse failure OR metadata mismatch OR classification failure
     (fused, unrecognized-MoE, unsupported-arch, coverage counts)
  4  quant block alignment failure (Pattern B contiguity/slab)
  5  output write / rename failure
  6  refused to overwrite (incl. stale staging without --force)
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_ARGS = 1
EXIT_SWARM = 2
EXIT_SOURCE = 3
EXIT_ALIGN = 4
EXIT_WRITE = 5
EXIT_OVERWRITE = 6


class FFSplitError(Exception):
    """A fatal ff-split condition carrying its process exit code.

    ``message`` is the human-facing, offender-naming line; ``exit_code`` is the
    §8 code the CLI returns. ``branch`` is an optional short tag (kept in the
    message too) that tests key off to prove they exercised the intended
    rejection path.
    """

    def __init__(self, exit_code: int, message: str, *, branch: str | None = None):
        super().__init__(message)
        self.exit_code = exit_code
        self.message = message
        self.branch = branch
