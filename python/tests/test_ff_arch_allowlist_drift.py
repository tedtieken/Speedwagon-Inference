"""todo-2-20g gap-fix-2 (R5): the 8-arch MoE allowlist DRIFT LOCK.

The ff-split-admitted MoE architecture set is triplicated across three source files in two
languages:

  1. python/ff/split/source_check.py   ACTIVATION_TABLE keys      (the splitter's support gate)
  2. cpp/ff/src/profile/kggml.cpp       kNeutralArches[]           (the reuse arch->neutral map)
  3. cpp/ff/src/ghost/classify.cpp      is_routed_expert_tensor_name allowlist (ghost classifier)

They MUST be identical: a new arch entered in one but not the others is a silent
inconsistency (the splitter would emit shards the reuse dispatch fails loud on, or vice
versa). The reviewer flagged the triplication had no cross-language lock; this test is that
lock and FAILS RED on any drift (extra, missing, or renamed arch in any of the three).

This complements the classify-equiv C++/python golden harness (which crosses python<->C++ on
*classification behavior*); this crosses them on the *allowlist membership* itself.
"""

from __future__ import annotations

import re
from pathlib import Path

from ff.split.source_check import ACTIVATION_TABLE, STORAGE_ONLY_ARCHS

_REPO = Path(__file__).resolve().parents[2]
_KGGML = _REPO / "cpp" / "ff" / "src" / "profile" / "kggml.cpp"
_CLASSIFY = _REPO / "cpp" / "ff" / "src" / "ghost" / "classify.cpp"


def _kneutral_arches() -> list[str]:
    """Extract the string literals of the kNeutralArches[] array in kggml.cpp."""
    txt = _KGGML.read_text()
    m = re.search(r"kNeutralArches\[\]\s*=\s*\{(.*?)\}", txt, re.DOTALL)
    assert m, "kNeutralArches[] array not found in kggml.cpp"
    return re.findall(r'"([^"]+)"', m.group(1))


def _classify_allowlist() -> list[str]:
    """Extract the arch literals of the is_routed_expert_tensor_name allowlist in classify.cpp."""
    txt = _CLASSIFY.read_text()
    start = txt.index("is_routed_expert_tensor_name")
    # the allowlist is the `if (arch != "..." && ...) return false;` chain right after.
    body = txt[start:start + 800]
    guard = re.search(r"if\s*\((arch\s*!=.*?)\)\s*\{", body, re.DOTALL)
    assert guard, "is_routed_expert_tensor_name allowlist guard not found in classify.cpp"
    return re.findall(r'arch\s*!=\s*"([^"]+)"', guard.group(1))


def test_arch_allowlist_identical_across_python_and_cpp():
    py = set(ACTIVATION_TABLE.keys())
    kneutral = _kneutral_arches()
    classify = _classify_allowlist()

    # No source-internal duplication (a duplicate would mask a real omission).
    assert len(kneutral) == len(set(kneutral)), f"kNeutralArches has duplicates: {kneutral}"
    assert len(classify) == len(set(classify)), f"classify allowlist has duplicates: {classify}"

    kneutral_s, classify_s = set(kneutral), set(classify)

    # The canonical 9-arch SERVE set (fail RED if this changes without all three moving
    # together). This is the set the C++ worker can both LOAD and COMPUTE.
    # kimi-linear (K3/SiTU) joined the serve set in SI-059 once LLM_FFN_SITU landed in
    # ff_build_moe_ffn (D-SI-059-1); STORAGE_ONLY_ARCHS is now empty.
    expected = {
        "qwen3moe", "qwen2moe", "qwen35moe", "deepseek2",
        "smallthinker", "olmoe", "gpt-oss", "nemotron_h_moe",
        "kimi-linear",
    }

    # SI-059: STORAGE_ONLY_ARCHS (e.g. kimi-linear/SiTU) are split-admitted but NOT serve-
    # admitted — deliberately present in the Python ACTIVATION_TABLE (the split is activation-
    # agnostic) yet ABSENT from the two C++ serve-side allowlists (no b9867 kernel). The drift
    # lock therefore compares the SERVE set: ACTIVATION_TABLE keys MINUS the storage-only set
    # must equal the C++ allowlists, which must equal the canonical 8-arch serve set. This
    # keeps the three serve sets rigidly locked while allowing a storage-only arch to exist.
    py_serve = py - STORAGE_ONLY_ARCHS
    assert py_serve == expected, (
        f"source_check.ACTIVATION_TABLE serve set (table minus STORAGE_ONLY_ARCHS) drifted "
        f"from the canonical 8-arch set: extra={py_serve - expected} missing={expected - py_serve}"
    )
    assert kneutral_s == expected, (
        f"kggml.cpp kNeutralArches drifted: extra={kneutral_s - expected} missing={expected - kneutral_s}"
    )
    assert classify_s == expected, (
        f"classify.cpp allowlist drifted: extra={classify_s - expected} missing={expected - classify_s}"
    )

    # The three SERVE sets agree with each other directly (the drift lock proper). A storage-
    # only arch must never leak into the C++ serve-side allowlists.
    assert py_serve == kneutral_s == classify_s, (
        f"arch serve-allowlist DRIFT: python_serve={sorted(py_serve)} "
        f"kNeutralArches={sorted(kneutral_s)} classify={sorted(classify_s)}"
    )
    assert not (STORAGE_ONLY_ARCHS & kneutral_s), (
        f"storage-only arch(es) leaked into kggml.cpp kNeutralArches: "
        f"{sorted(STORAGE_ONLY_ARCHS & kneutral_s)} (serving not wired — SI-059)"
    )
    assert not (STORAGE_ONLY_ARCHS & classify_s), (
        f"storage-only arch(es) leaked into classify.cpp allowlist: "
        f"{sorted(STORAGE_ONLY_ARCHS & classify_s)} (serving not wired — SI-059)"
    )
