"""Atomic staging + manifest-last commit (ff_split_v0_v8 §10; hld §6.6).

split_id-scoped staging directories, a verify pass over the staged bytes, then a
global commit whose rename order is head -> shards -> **manifest LAST**. The
manifest's presence at its final path is the sole downstream completion signal
(§10): a crash before commit leaves ``<out>`` untouched; a crash mid-commit
leaves the manifest absent.

The pin test ``test_manifest_renamed_last`` wraps ``os.rename`` to record the
commit order; ``commit_split`` is a module-level seam the staging-scoping test
monkeypatches to snapshot the pre-commit state (nothing at final paths yet).
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

from .errors import EXIT_OVERWRITE, EXIT_WRITE, FFSplitError

STAGING_PREFIX = ".ff-split-staging."


@dataclass
class StagingPaths:
    staging_dir: Path            # <out>/.ff-split-staging.<split_id>/ (shards + manifest)
    head_staging: Path           # <head_out>.ff-split-staging.<split_id>
    manifest_staging: Path       # staging_dir/manifest.yaml
    sidecar_staging: Path        # staging_dir/manifest.yaml.sha256 (--checksum-manifest)


def stage_paths(out_dir: Path, head_out: Path, split_id: str) -> StagingPaths:
    staging_dir = out_dir / f"{STAGING_PREFIX}{split_id}"
    head_staging = head_out.with_name(head_out.name + f"{STAGING_PREFIX}{split_id}")
    return StagingPaths(staging_dir, head_staging, staging_dir / "manifest.yaml",
                        staging_dir / "manifest.yaml.sha256")


def find_stale_staging(out_dir: Path, head_out: Path) -> list:
    """All pre-existing staging residue for this out dir / head path."""
    stale = list(glob.glob(str(out_dir / f"{STAGING_PREFIX}*")))
    stale += list(glob.glob(str(head_out.parent / (head_out.name + f"{STAGING_PREFIX}*"))))
    return sorted(stale)


def preflight_overwrite(out_dir: Path, head_out: Path, manifest_final: Path,
                        sidecar_final: Path, *, force: bool) -> None:
    """Refuse to clobber (exit 6) unless --force. Covers existing final artifacts
    (head, manifest, and the checksum sidecar) and stale staging residue (spec
    OQ3's decided behavior). The sidecar is an output artifact (§3.3): a stale one
    left by a prior/crashed run is NOT overwritten by a rename when the current run
    omits --checksum-manifest, so --force must unlink it explicitly — otherwise it
    would sit next to a fresh manifest with a mismatching hash (a manufactured
    corruption signal)."""
    import shutil
    stale = find_stale_staging(out_dir, head_out)
    if not force:
        clashes = [str(p) for p in (head_out, manifest_final, sidecar_final) if p.exists()]
        if clashes:
            raise FFSplitError(EXIT_OVERWRITE,
                               f"refusing to overwrite existing outputs {clashes} without --force",
                               branch="overwrite")
        if stale:
            raise FFSplitError(EXIT_OVERWRITE,
                               f"stale staging dirs present {stale}; rerun with --force to clean",
                               branch="overwrite")
    else:
        for p in stale:
            path = Path(p)
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        sidecar_final.unlink(missing_ok=True)


def commit_split(paths: StagingPaths, head_final: Path, shard_moves: list,
                 manifest_final: Path, *, sidecar_move: tuple | None = None,
                 stale_remove: list | None = None) -> None:
    """Rename staged artifacts to final paths: head, then every shard (in the
    given deterministic order), then the optional checksum sidecar, then the
    manifest LAST. Each os.rename is atomic within a filesystem. On any OSError
    the caller maps to exit 5; whatever was renamed stays, and the manifest is
    absent unless every prior rename succeeded.

    The sidecar (``manifest.yaml.sha256``) is committed immediately BEFORE the
    manifest so the manifest remains the sole completion signal (§10): a crash
    between the two leaves the sidecar but no manifest, which downstream reads as
    incomplete/absent — never as a committed manifest without its sidecar.
    """
    os.rename(paths.head_staging, head_final)
    for staged, final in shard_moves:
        os.rename(staged, final)
    for stale in stale_remove or ():
        Path(stale).unlink(missing_ok=True)
    if sidecar_move is not None:
        os.rename(*sidecar_move)
    os.rename(paths.manifest_staging, manifest_final)
    try:
        os.rmdir(paths.staging_dir)
    except OSError:
        pass  # non-empty (e.g. left-behind on partial) — leave for inspection


def as_write_error(exc: Exception) -> FFSplitError:
    return FFSplitError(EXIT_WRITE, f"output write/rename failure: {exc}", branch="write")
