"""CLI: ``python -m ff_fixtures`` — generate toy-MoE GGUF fixtures.

Consumed by T4/T5/T6 ctest and by humans (hld §7). Examples:

    uv run python -m ff_fixtures --out DIR                 # full default set
    uv run python -m ff_fixtures --out DIR --only toy_moe_pattern_b
    uv run python -m ff_fixtures --write-pins              # refresh committed pins.yaml
"""

from __future__ import annotations

import argparse
import sys

from .generate import generate_all, generate_fixture
from .pins import PINS_PATH, compute_pins, write_pins
from .spec import default_specs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ff_fixtures", description=__doc__)
    parser.add_argument("--out", help="output directory for generated .gguf fixtures")
    parser.add_argument("--only", help="generate only this fixture id (see --list)")
    parser.add_argument("--list", action="store_true", help="list fixture ids and exit")
    parser.add_argument("--write-pins", action="store_true",
                        help="regenerate the committed pins.yaml (into a temp dir)")
    args = parser.parse_args(argv)

    specs = default_specs()

    if args.list:
        for fid in sorted(specs):
            s = specs[fid]
            print(f"{fid}\tarch={s.arch}\tpattern={s.pattern}\tloadable={s.loadable}")
        return 0

    if args.write_pins:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pins = compute_pins(tmp)
        write_pins(pins)
        print(f"wrote {PINS_PATH}")
        return 0

    if not args.out:
        parser.error("one of --out, --list, or --write-pins is required")

    if args.only:
        if args.only not in specs:
            parser.error(f"unknown fixture id {args.only!r}; known: {sorted(specs)}")
        path = generate_fixture(specs[args.only], args.out)
        print(str(path))
    else:
        for fid, path in sorted(generate_all(args.out).items()):
            print(f"{fid}\t{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
