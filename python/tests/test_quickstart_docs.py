"""Mechanical release-quickstart checks.

These tests intentionally check documented spellings and package/build surfaces rather
than executing a model-sized stranger run.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
# quickstart-restructure (2026-07-24): the docs split into two files. `quickstart.md` is the
# short, command-first entry; `full-start.md` is the full every-check walkthrough (renamed from
# the old long quickstart). The content assertions that guarded todo-2-40 / todo-2-45 live where
# that content now lives — full-start.md — while quickstart.md gets new brief load-bearing asserts.
QUICKSTART = ROOT / "docs" / "quickstart.md"
FULLSTART = ROOT / "docs" / "full-start.md"
TROUBLESHOOTING = ROOT / "docs" / "troubleshooting.md"
README = ROOT / "README.md"
PYPROJECT = ROOT / "python" / "pyproject.toml"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _local_links(md: Path):
    """Yield (target, resolved_path) for every relative (non-URL) markdown link in `md`."""
    for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", _text(md)):
        if "://" in target or target.startswith("mailto:"):
            continue
        path_part = target.split("#", 1)[0]
        if path_part:
            yield target, (md.parent / path_part).resolve()


# Canonical browser branding asserted by the full-start verification step (todo-2-40).
CANONICAL_BRANDING = "Speedwagon v0.1 powered by llama.cpp"


def test_fullstart_verifies_v01_branding_and_llama_chat_404_probe():
    """Binds todo-2-40's two walkthrough edits so a silent revert reds this test:

    1. The served root (`/`) is grep-checked for the canonical Speedwagon v0.1 branding.
    2. The removed vendored `/llama-chat/` UI is probed and asserted to return 404.
    """
    text = _text(FULLSTART)

    # Edit 1 — canonical branding grep on the served index. Reverting/removing the grep line
    # (or drifting the string) reds this assertion; the string is also load-bearing for the
    # webui-branding suite, so the two surfaces stay lockstepped.
    assert f"grep -F '{CANONICAL_BRANDING}'" in text, (
        "quickstart no longer greps the served UI for the canonical "
        f"{CANONICAL_BRANDING!r} branding"
    )

    # Edit 2 — the /llama-chat/ 404 probe. Mentioning the path is not enough: the step must
    # assert the route is *gone* (http_code == 404). Deleting the probe reds this.
    assert "http://127.0.0.1:8985/llama-chat/" in text, (
        "quickstart no longer probes the removed /llama-chat/ route"
    )
    probe = re.search(
        r'test\s+"\$\(curl[^)]*http://127\.0\.0\.1:8985/llama-chat/\)"\s*=\s*404',
        text,
        re.DOTALL,
    )
    assert probe is not None, (
        "full-start /llama-chat/ step no longer asserts a 404 status code for the removed route"
    )


def test_fullstart_uses_real_clone_and_current_commands():
    text = _text(FULLSTART)
    required = (
        "https://github.com/tedtieken/frankenfence-seam.git",
        "origin/sahltt-dev",
        "ff model inspect",
        "ff model split",
        "ff model verify-split",
        "ff yaml scaffold",
        "ff yaml validate",
        "ff worker diagnose-bindings",
        "ff worker \\",
        "ff wip model create-meta-package",
        "ff swarm describe",
        "ff wip doctor",
        "ff run cli",
        "ff run serve",
        "ff run chat",
        "/v1/chat/completions",
    )
    for spelling in required:
        assert spelling in text, f"full-start omits {spelling!r}"

    # ff-worker is documented only as a compatibility name, never invoked.
    assert not re.search(r"(?:^|\s)ff-worker\s+--", text)
    assert "compatibility shim" in text


def test_fullstart_builds_every_native_package_target_without_ui_fetch():
    text = _text(FULLSTART)
    for target in (
        "ff-head",
        "ffkggml",
        "llama-tokenize",
        "_ff_llama-cli",
        "_ff_llama-server",
    ):
        assert target in text

    # todo-2-43f: single configure. The portable cache pins the embedded UI off, so
    # llama-ui provisions offline (empty asset table) and _ff_llama-server is a
    # first-configure target -- no separate `--target llama-ui` prebuild, no second configure.
    configures = [m.start() for m in re.finditer(
        r'cmake -S "\$REPO/cpp/ff_llama\.cpp"', text)]
    assert len(configures) == 1, "full-start must configure the fork exactly once"
    server_build = text.index('_ff_llama-server', configures[0])
    assert configures[0] < server_build
    assert "--target llama-ui" not in text, "no standalone llama-ui prebuild step"
    assert "-DLLAMA_BUILD_UI=OFF" in text
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in text


def test_fullstart_has_only_two_explicit_operator_edits_and_no_metadata_placeholders():
    text = _text(FULLSTART)
    edit_lines = [line for line in text.splitlines() if "# EDIT" in line]
    assert len(edit_lines) == 2
    assert "SOURCE_DIR=" in edit_lines[0]
    assert "WORK_ROOT=" in edit_lines[1]

    mechanically_filled = "\n".join(
        line for line in text.splitlines() if "# EDIT" not in line
    )
    for stale in (
        "<this-repo>",
        "<from ff model inspect>",
        "/abs/path/",
        "<last main-stack MoE layer>",
        "<last expert id>",
    ):
        assert stale not in mechanically_filled
    assert not re.search(r"(?:hidden_size|router_top_k|moe_layers):\s*<", text)


def test_fullstart_documents_canonical_binding_and_mtp_asymmetry():
    text = _text(FULLSTART)
    assert "SOURCE-COMPLETE OK [CANONICAL/SOURCE-COMPLETE]" in text
    assert 'export FF_META_PACKAGE=%q' in text
    assert 'test -f "$FF_META_PACKAGE"' in text
    assert "Qwen3.5 base-only" in text
    assert "no MTP sibling" in text
    assert "Qwen3.6 embedded source" in text
    assert "MTP placement or worker routing\nis rejected" in text
    assert "v0 does not execute MTP" in text


def test_doc_local_links_resolve_and_readme_points_to_quickstart():
    # Both shipped operator docs must have every relative link resolve inside the tree
    # (the release assembler's docs link check enforces the same on the assembled copy).
    for md in (QUICKSTART, FULLSTART):
        for target, resolved in _local_links(md):
            assert resolved.exists(), f"{md.name} -> {target}"

    readme = _text(README)
    assert "[quickstart](docs/quickstart.md)" in readme
    assert "ff worker" in readme


def test_new_quickstart_is_brief_command_first_and_delegates_to_full_start():
    """quickstart-restructure: the new short quickstart must stay dramatically smaller than the
    full walkthrough, carry the load-bearing entry lines, and hand off to full-start / the robots
    README for anything deeper. These are the NEW brief assertions that replace the content
    assertions moved to full-start.md."""
    text = _text(QUICKSTART)
    q_lines = len(text.splitlines())
    f_lines = len(_text(FULLSTART).splitlines())
    # Binds the human's "these need to be far smaller" verdict without being brittle about an
    # exact size: the short form must be at least ~3x smaller than the full walkthrough.
    assert q_lines * 3 < f_lines, (
        f"quickstart.md ({q_lines} lines) is not markedly smaller than full-start.md ({f_lines})"
    )

    # uv prerequisite (the honest install line; uv provisions Python itself).
    assert "uv" in text
    assert "astral.sh/uv/install.sh" in text
    assert "Python 3.12" in text

    # The verify and run commands are present (the fewest-commands path today).
    assert "ff model verify-split" in text
    assert "ff yaml scaffold" in text
    assert "ff run cli" in text
    # No invented direct-model surface: the config-first form is what the CLI supports today.
    assert "--config swarm.yaml" in text

    # Delegation pointers: full-start (linked, ships in docs/) and the robots README (referenced
    # by name — it lives at the repo root of the clone, so a plain textual pointer, not a link).
    assert "[full-start.md](full-start.md)" in text
    assert "README-FOR-ROBOTS.md" in text


def test_linked_troubleshooting_uses_current_public_command_names():
    text = _text(TROUBLESHOOTING)
    assert "ff worker --from-swarm" in text
    assert "ff wip doctor --config" in text
    assert "ff run serve --config" in text
    assert "ff verify" not in text
    assert not re.search(r"(?:^|\s)ff-worker\s+--", text)
    assert "ff run --ack-timeout-ms" not in text


def test_python_package_keeps_ff_primary_and_worker_compatibility_entry_points():
    package = tomllib.loads(_text(PYPROJECT))
    scripts = package["project"]["scripts"]
    assert scripts["ff"] == "ff.cli:main"
    assert scripts["ff-worker"] == "ff_worker.cli:main"
    assert "ff" in package["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
