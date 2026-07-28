"""Hash-pin manifest for the default fixture set (hld D1).

Rather than commit ~1 MB of binaries that could drift from the generator, we commit
``pins.yaml`` (~100 B/fixture): fixture id -> seed + per-file SHA-256, plus the
gguf-py and numpy versions actually imported. Determinism (hld D4) makes this
equivalent to committing bytes.

Pin-update protocol: an intentional generator/dep change regenerates pins in the same
commit with a lab-note stating why (auditable drift). The pin test compares fresh
generation against these committed hashes — never against itself — so it can fail
(lesson-7; can-fail proof recorded in lab-notes).
"""

from __future__ import annotations

import hashlib
import os
from importlib import metadata as _md

import yaml

PINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pins.yaml")


def _pkg_version(name: str) -> str:
    try:
        return _md.version(name)
    except Exception:  # pragma: no cover - defensive
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")


def toolchain() -> dict:
    """The gguf-py + numpy versions actually imported (structural pin guard)."""
    return {"gguf_py_version": _pkg_version("gguf"), "numpy_version": _pkg_version("numpy")}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pins(out_dir) -> dict:
    """Generate the full default set into ``out_dir`` and return the pins mapping."""
    from .generate import generate_all
    from .spec import default_specs

    paths = generate_all(out_dir)
    specs = default_specs()
    fixtures = {}
    for fid in sorted(paths):
        fixtures[fid] = {
            "seed": specs[fid].seed,
            "sha256": sha256_file(paths[fid]),
        }
    return {"toolchain": toolchain(), "fixtures": fixtures}


def load_committed_pins() -> dict:
    with open(PINS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_pins(pins: dict, path=PINS_PATH) -> None:
    header = (
        "# Auto-generated hash pins for the default toy-MoE GGUF fixtures (hld D1).\n"
        "# Regenerate with:  uv run python -m ff_fixtures --write-pins\n"
        "# An intentional generator/dep change regenerates this in the SAME commit\n"
        "# with a lab-note (auditable drift). The pin test compares fresh generation\n"
        "# to these hashes, so it can fail (lesson-7 can-fail proof in lab-notes).\n"
        "# NOTE: toy_moe_pattern_a is gguf-py-level only — no per-expert load path at\n"
        "# b9867 (recorded limitation, hld §9).\n"
    )
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        yaml.safe_dump(pins, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
