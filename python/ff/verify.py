"""`ff verify` — the seam-invisibility byte-exact oracle (todo-2-35 redefinition).

Per the human seed ruling (`seed.md`), `ff verify` is the **oracle**: it proves the seam is
INVISIBLE — the distributed (ff) token stream equals a genuine-stock llama.cpp reference stream
**byte-for-byte**. This is DISTINCT from `ff model verify-split` (canonical object integrity/source
completeness) and
from `ff doctor` (which now owns the old Builder-validation preflight, todo-2-35 L1).

**Comparison convention (D-014 (token-hash serialization), verbatim from `tests/integration/compare_oracle.py`).** The unit
of comparison is each prompt's `tokens.txt`: ASCII decimal token IDs, one per line, `\n`-
terminated; the witness is the sha256 over those exact bytes. MATCH iff the sha256 of the
distributed run equals the sha256 of the reference. Byte-exact — the seam adds nothing.

**Reference provenance is a human decision (call sheet CS-7).** The reversible default built
here: the operator supplies BOTH a `--reference-dir` (a genuine-stock reference: per-prompt
`<name>/tokens.txt`) AND a `--run-dir` (the distributed run, produced by `ff run`/`ff cli`
`--tokens-out`). `ff verify` byte-compares them. Auto-driving the distributed session and
spawning/generating the stock reference in-process are richer modes deferred to the ruling; the
supplied-dirs mode reuses the exact same token-hash witness and is fully honest.

Exit codes: 0 = every prompt byte-exact MATCH (seam invisible); 1 = any divergence (first
divergence reported, never a silent pass); 3 = missing/unreadable reference or run input.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path


class VerifyError(Exception):
    """A fatal `ff verify` failure; ``exit_code`` is the process exit status."""

    def __init__(self, message: str, *, exit_code: int = 1):
        self.exit_code = exit_code
        super().__init__(message)


# --- D-014 (token-hash serialization) byte convention (== compare_oracle.d014_bytes) -----

def d014_bytes(ids: list[int]) -> bytes:
    """Token-hash (D-014 (token-hash serialization)) bytes: ASCII decimal token IDs, one per line, ``\\n``-terminated."""
    return ("".join(f"{i}\n" for i in ids)).encode("ascii")


def sha_ids(ids: list[int]) -> str:
    return hashlib.sha256(d014_bytes(ids)).hexdigest()


def _read_ids(path: Path) -> list[int]:
    # M9: a malformed tokens.txt must surface as a clean VerifyError (no raw ValueError traceback).
    try:
        return [int(x) for x in path.read_text(encoding="ascii").split()]
    except (ValueError, UnicodeDecodeError) as e:
        raise VerifyError(f"malformed token file {path}: expected whitespace-separated integer "
                          f"token ids ({e})", exit_code=3) from e


def first_divergence(a: list[int], b: list[int]):
    """Index of the first differing token, or (on a shared prefix) the shorter length, or
    None when the two streams are identical. Same semantics as compare_oracle.first_divergence."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


@dataclass
class PromptResult:
    name: str
    match: bool
    run_sha256: str
    ref_sha256: str
    run_len: int
    ref_len: int
    first_div: int | None = None
    ref_tok: int | None = None
    run_tok: int | None = None


@dataclass
class VerifyReport:
    config: str
    reference_dir: str
    run_dir: str
    prompts: list[PromptResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.prompts) and all(p.match for p in self.prompts)

    def to_dict(self) -> dict:
        return {
            "verify_schema_version": 1,
            "overall": "pass" if self.ok else "fail",
            "seam_invisible": self.ok,
            "config": self.config,
            "reference_dir": self.reference_dir,
            "run_dir": self.run_dir,
            "prompts": [
                {
                    "name": p.name, "match": p.match,
                    "run_sha256": p.run_sha256, "ref_sha256": p.ref_sha256,
                    "run_len": p.run_len, "ref_len": p.ref_len,
                    "first_div": p.first_div, "ref_tok": p.ref_tok, "run_tok": p.run_tok,
                }
                for p in self.prompts
            ],
        }


def _prompt_names(reference_dir: Path, run_dir: Path, prompts: str | None) -> list[str]:
    if prompts:
        import yaml
        manifest = yaml.safe_load(Path(prompts).read_text(encoding="utf-8"))
        if isinstance(manifest, dict) and "prompts" in manifest:
            return [p["name"] for p in manifest["prompts"]]
        if isinstance(manifest, list):
            return [p["name"] if isinstance(p, dict) else str(p) for p in manifest]
        raise VerifyError(f"prompts manifest {prompts!r} is not a list or {{prompts: [...]}}",
                          exit_code=3)
    # else: the per-prompt subdirs that carry tokens.txt. B2 (false-green oracle): a byte-exact
    # oracle MUST NOT silently drop a prompt that is present on one side but missing on the other
    # (e.g. a worker crash mid-batch leaves the run-dir short) — the intersection would then let the
    # survivors report 100% PASS while evidence vanished. Require SYMMETRIC sets: any asymmetry is a
    # hard failure. Callers who genuinely want a subset name it explicitly via --prompts.
    ref_names = {d.name for d in reference_dir.iterdir()
                 if d.is_dir() and (d / "tokens.txt").exists()}
    run_names = {d.name for d in run_dir.iterdir()
                 if d.is_dir() and (d / "tokens.txt").exists()}
    if not (ref_names or run_names):
        raise VerifyError(
            f"no comparable prompts: no <name>/tokens.txt present in either {reference_dir} or "
            f"{run_dir} (pass --prompts to name them explicitly)", exit_code=3)
    ref_only = sorted(ref_names - run_names)
    run_only = sorted(run_names - ref_names)
    if ref_only or run_only:
        parts = []
        if run_only:
            parts.append(f"reference is missing prompt(s) present in the run: {run_only}")
        if ref_only:
            parts.append(f"the run is missing prompt(s) present in the reference: {ref_only} "
                         f"(a dropped prompt — e.g. a worker crash mid-batch — must fail, not "
                         f"silently pass)")
        raise VerifyError(
            "reference and run prompt sets differ; refusing to compare a subset: "
            + "; ".join(parts) + " (pass --prompts to compare an explicit subset)", exit_code=3)
    return sorted(ref_names)


def verify_oracle(config: str, *, reference_dir: str, run_dir: str,
                  prompts: str | None = None) -> VerifyReport:
    """Byte-exact seam-invisibility compare of a distributed run vs a genuine-stock reference.

    ``config`` is loaded (fail-loud) for context/identity; it is NOT builder-validated against
    live workers here (that is `ff doctor`). Raises VerifyError(exit_code=3) on a missing or
    unreadable reference/run input, VerifyError on a broken swarm.yaml.
    """
    ref_dir = Path(reference_dir)
    r_dir = Path(run_dir)
    if not ref_dir.is_dir():
        raise VerifyError(f"reference dir not found: {reference_dir}", exit_code=3)
    if not r_dir.is_dir():
        raise VerifyError(f"run dir not found: {run_dir}", exit_code=3)

    # Fail loud on a broken swarm.yaml (the config identifies what is under test).
    try:
        import ff_swarm
        ff_swarm.load_swarm(str(config))
    except Exception as e:  # noqa: BLE001 — SwarmValidationError or a missing/broken file
        raise VerifyError(f"swarm.yaml {config!r} is invalid: {e}", exit_code=3) from e

    names = _prompt_names(ref_dir, r_dir, prompts)
    report = VerifyReport(config=str(config), reference_dir=str(ref_dir), run_dir=str(r_dir))
    for name in names:
        ref_tok_path = ref_dir / name / "tokens.txt"
        run_tok_path = r_dir / name / "tokens.txt"
        if not ref_tok_path.exists():
            raise VerifyError(f"reference tokens missing for prompt {name!r}: {ref_tok_path}",
                              exit_code=3)
        if not run_tok_path.exists():
            raise VerifyError(f"distributed-run tokens missing for prompt {name!r}: "
                              f"{run_tok_path} (produce it with `ff cli/run --tokens-out`)",
                              exit_code=3)
        ref_ids = _read_ids(ref_tok_path)
        run_ids = _read_ids(run_tok_path)
        ref_sha, run_sha = sha_ids(ref_ids), sha_ids(run_ids)
        match = ref_sha == run_sha
        pr = PromptResult(name=name, match=match, run_sha256=run_sha, ref_sha256=ref_sha,
                          run_len=len(run_ids), ref_len=len(ref_ids))
        if not match:
            pos = first_divergence(ref_ids, run_ids)
            pr.first_div = pos
            if pos is not None:
                pr.ref_tok = ref_ids[pos] if pos < len(ref_ids) else None
                pr.run_tok = run_ids[pos] if pos < len(run_ids) else None
        report.prompts.append(pr)
    return report


def render_report(report: VerifyReport, *, as_json: bool, stream=None) -> None:
    stream = stream if stream is not None else sys.stderr
    if as_json:
        json.dump(report.to_dict(), sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    for p in report.prompts:
        if p.match:
            print(f"  [MATCH]     {p.name:16s} {p.run_sha256[:12]} ({p.run_len} tokens)",
                  file=stream)
        else:
            where = (f"first divergence at position {p.first_div} "
                     f"(ref={p.ref_tok} run={p.run_tok})" if p.first_div is not None
                     else f"length {p.run_len} != {p.ref_len}")
            print(f"  [DIVERGENT] {p.name:16s} {where}", file=stream)
    if report.ok:
        print(f"ff verify: OK — seam invisible; {len(report.prompts)} prompt(s) byte-exact "
              f"vs the stock reference", file=stream)
    else:
        n_bad = sum(1 for p in report.prompts if not p.match)
        print(f"ff verify: DIVERGENT — {n_bad}/{len(report.prompts)} prompt(s) differ from the "
              f"stock reference (the seam is NOT invisible for those; escalate, never pass)",
              file=stream)
