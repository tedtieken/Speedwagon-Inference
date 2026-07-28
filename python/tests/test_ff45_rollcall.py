"""Roll-call A (BINDING, lesson-15): the group-4.5 test-plan matrix is mechanically pinned.

test-plan §4.5 enumerates the named tests for every row 4.5.1..4.5.10. This meta-check
collects the ``test_`` function names actually defined across the Phase-A group-4.5 files and
asserts the pinned roll-call is a subset — so a silently dropped or renamed row fails here
(the exact failure that let two 4.5.8 names get re-purposed to body-parse tests last round).

Renames are permitted only via the explicit ``RENAMES`` map; a silent rename fails.
"""

from __future__ import annotations

import ast
from pathlib import Path

# The group-4.5 test files this roll-call governs.
FILES = ["test_ff45_parse.py", "test_ff45_builder.py"]

# test-plan §4.5, transcribed verbatim (row -> the named tests that must exist).
PINNED = {
    "4.5.1": ["test_describe_roundtrip_field_equality"],
    "4.5.2": ["test_builder_accepts_valid_session"],
    "4.5.3": ["test_worker_box_name_mismatch_fatal"],
    "4.5.4": ["test_coverage_missing_expert_fatal", "test_coverage_extra_expert_fatal",
              "test_coverage_duplicate_ownership_fatal"],
    "4.5.5": ["test_yaml_anchor_alias_rejected", "test_yaml_custom_tag_rejected",
              "test_body_over_1mib_rejected", "test_top_level_scalar_rejected",
              "test_top_level_list_rejected"],
    "4.5.6": ["test_unknown_fields_ignored_logged", "test_missing_required_field_fatal",
              "test_wrong_type_required_field_fatal"],
    "4.5.7": ["test_cross_receiver_hidden_size_mismatch_fatal",
              "test_weight_dtype_mismatch_warns_not_fatal"],
    "4.5.8": ["test_describe_error_frame_surfaced_with_identity",
              "test_error_frame_not_parsed_as_yaml",
              "test_malformed_utf8_error_no_secondary_exception"],
    "4.5.9": ["test_mtp_absent_valid", "test_mtp_empty_valid", "test_mtp_sorted_disjoint_valid",
              "test_mtp_overlapping_layers_fatal", "test_mtp_unsorted_or_dup_fatal",
              "test_moe_index_declared_mtp_valid", "test_moe_index_undeclared_fatal_names_both"],
    "4.5.10": ["test_mtp_absent_everywhere_ok", "test_mtp_present_identical_ok",
               "test_mtp_present_on_some_fatal", "test_mtp_present_different_fatal"],
}

# Explicit rename map (pinned_name -> shipped_name). Empty: nothing renamed this round.
RENAMES: dict = {}


def _collected() -> set:
    here = Path(__file__).resolve().parent
    names: set = set()
    for fname in FILES:
        tree = ast.parse((here / fname).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                names.add(node.name)
    return names


def test_group_45_rollcall_complete():
    collected = _collected()
    missing = []
    for row, tests in PINNED.items():
        for t in tests:
            shipped = RENAMES.get(t, t)
            if shipped not in collected:
                missing.append(f"{row}:{t}" + (f" (renamed {shipped})" if shipped != t else ""))
    assert not missing, (
        "roll-call A incomplete — these test-plan §4.5 rows have no matching test "
        f"(add it, or map it in RENAMES): {missing}")


def test_rename_map_is_live():
    """Every RENAMES value must resolve to a real collected test (the map only ever shrinks;
    a stale entry is a silent-rename smell)."""
    collected = _collected()
    stale = sorted(v for v in RENAMES.values() if v not in collected)
    assert not stale, f"RENAMES points at non-existent tests: {stale}"
