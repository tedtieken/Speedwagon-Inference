"""ff_fixtures — deterministic toy-MoE GGUF fixture generator (T3, todo-4).

Test infrastructure, NOT runtime API. Nothing in ff/ff_swarm/ff_worker/ff_backends
imports this; it may import ff_swarm (to self-validate emitted swarm.yamls) — the
dependency arrow still points inward (hld §7). Fifth flat package of the frankenfence
distribution (D-010 amendment 2026-07-04, hld D2).

Produces structurally-real, tiny GGUF source models (Pattern A / Pattern B /
shared-expert / fused-negative) plus paired swarm.yamls, so test groups 4.1-4.7 run
in the dev container without the 21 GB target model.

Public surface:

    default_specs() -> dict[str, FixtureSpec]
    generate_fixture(spec, out_dir, *, seed=None) -> Path
    generate_all(out_dir) -> dict[str, Path]
    build_swarm_dict / write_swarm_yaml / PROFILES
    pins: compute_pins / load_committed_pins / sha256_file / toolchain
"""

from __future__ import annotations

from . import pins
from .generate import generate_all, generate_fixture
from .spec import (
    DEFAULT_SPECS,
    PATTERN_FUSED,
    PATTERN_PACKED,
    PATTERN_PER_EXPERT,
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMS,
    FixtureSpec,
    default_specs,
)
from .swarm import (
    PROFILE_SINGLE,
    PROFILE_SPLIT,
    PROFILES,
    build_swarm_dict,
    split_lane_expected_assignments,
    write_swarm_yaml,
)

__all__ = [
    "FixtureSpec",
    "default_specs",
    "DEFAULT_SPECS",
    "generate_fixture",
    "generate_all",
    "build_swarm_dict",
    "write_swarm_yaml",
    "split_lane_expected_assignments",
    "PROFILES",
    "PROFILE_SINGLE",
    "PROFILE_SPLIT",
    "PATTERN_PACKED",
    "PATTERN_PER_EXPERT",
    "PATTERN_FUSED",
    "Q8_0_BLOCK_ELEMS",
    "Q8_0_BLOCK_BYTES",
    "pins",
]
