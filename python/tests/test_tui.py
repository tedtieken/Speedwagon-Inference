"""todo-2-26 — Speedwagon TUI tests.

The highest-value tests here are the TRUCK GEOMETRY assertions (§9: "alignment
bugs strobe under animation — this is the highest-value test in the project") and
the KEYFRAME snapshots (each rendered frame compared to a committed golden under
tests/evidence/todo-2-26/keyframes/). The rest cover the CLI-first command
registry (LIVE vs STUB_2_32), the mock-telemetry shape, the §8 degradation
ladder, glyphs, and a headless drive of the textual App.

No fork edits; no `ff` internals imported — the TUI shells out to `ff`.
"""

from __future__ import annotations

import asyncio
import pathlib

import pytest

from ff_tui import animation, commands, glyphs, render, rich_render, theme, truck, voice
from ff_tui.commands import Wiring
from ff_tui.telemetry import MockTelemetry, NodeStat, Snapshot

KEYFRAMES = pathlib.Path(__file__).parent.parent.parent / "tests" / "evidence" / "todo-2-26" / "keyframes"


@pytest.fixture(autouse=True)
def _deterministic_terminal_environment(monkeypatch):
    """App capability pins stay deterministic while hard opt-outs remain testable."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FF_TUI_COLOR", raising=False)
    monkeypatch.delenv("FF_TUI_REDUCED_MOTION", raising=False)
    monkeypatch.setenv("TERM", "xterm")


def _golden(name: str) -> str:
    return (KEYFRAMES / name).read_text().rstrip("\n")


def _norm(s: str) -> str:
    """Normalize trailing blank lines — a keyframe with empty bottom rows (early
    power-up) is compared to its golden without the trailing-newline difference."""
    return s.rstrip("\n")


def _reference_snap() -> Snapshot:
    return Snapshot(
        tokps=612.0,
        tokps_window=[480, 510, 545, 575, 590, 605, 598, 608, 612],
        nodes=[
            NodeStat("node-1", 0.81, 10.3),
            NodeStat("node-2", 0.74, 9.8),
            NodeStat("node-3", 0.22, 31.0, state="dead", eightysixed=True),
        ],
        seq_published=612,
        drops=0,
        seq_gaps=0,
        depots_on_line=2,
    )


def _style_at(text, offset: int) -> str:
    for span in reversed(text.spans):
        if span.start <= offset < span.end:
            return str(span.style)
    return ""


# ---- §9 truck geometry (highest-value) ------------------------------------

def test_truck_dimensions():
    g = truck.geometry()
    assert g["width"] == truck.WIDTH == 85
    assert g["height"] == truck.HEIGHT == 15


def test_axle_hub_fender_centres_align():
    """The rear+front wheels must line up: axle centre == spoke hub == fender
    centre, in the SAME two columns. A one-column drift here strobes at 30fps."""
    g = truck.geometry()
    assert g["axle_centres"] == g["spoke_hubs"] == [19, 64]
    fc = g["fender_corners_row10"]
    assert len(fc) == 4
    assert [(fc[0] + fc[1]) / 2, (fc[2] + fc[3]) / 2] == [19.0, 64.0]


def test_label_positions_are_the_reveal():
    """The typed lettering (§6 A1) lands exactly where the truck art holds it —
    that alignment IS the reveal, so it is asserted, not eyeballed."""
    g = truck.geometry()
    assert g["speedwagon_door_row"] == 8
    assert g["expert_tagline_row"] == 6
    assert "SPEEDWAGON." in truck.CANONICAL[8]
    assert "EXPERT PARALLEL INFERENCE" in truck.CANONICAL[6]
    # A1 is a black screen: only the text appears, at the exact settled coords.
    door_frame, bed_frame = render.lettering_frames()
    door_lines = door_frame.split("\n")
    bed_lines = bed_frame.split("\n")
    assert door_lines[g["speedwagon_door_row"]].index("SPEEDWAGON.") == g["speedwagon_door_col"]
    assert bed_lines[g["expert_tagline_row"]].index("EXPERT PARALLEL INFERENCE") == 10
    assert "|" not in door_frame


def test_section_of_bands():
    assert truck.section_of(6, 10) == "bed"
    assert truck.section_of(4, 45) == "cab"
    assert truck.section_of(4, 60) == "hood"
    assert truck.section_of(4, 80) == "grille"
    assert truck.section_of(12, 19) == "wheels"
    assert truck.section_of(9, 19) == "wheels"  # upper fender arc
    assert truck.section_of(14, 10) == "ground"


def test_lamp_and_grille_share_the_powerup_section():
    cells = truck.render_cells()
    assert cells[4][69].element == "lamp"
    assert cells[4][69].section == "grille"
    assert cells[4][73].element == "grille"
    assert cells[4][73].section == "grille"


# ---- keyframe snapshots (§6) ----------------------------------------------

def test_truck_full_matches_golden():
    assert _norm(truck.render()) == _golden("truck_full.txt")


@pytest.mark.parametrize("i", range(6))
def test_powerup_frames_match_golden(i):
    assert _norm(render.powerup_frames()[i]) == _golden(f"powerup_{i}.txt")


def test_powerup_is_cumulative():
    """§6 A2: sections flick on IN ORDER, cumulative — each frame is a superset
    of the previous (never un-lights)."""
    frames = truck.powerup_frames()
    for a, b in zip(frames, frames[1:]):
        lit_a = {(r, c) for r, row in enumerate(a.splitlines())
                 for c, ch in enumerate(row) if ch != " "}
        lit_b = {(r, c) for r, row in enumerate(b.splitlines())
                 for c, ch in enumerate(row) if ch != " "}
        assert lit_a <= lit_b


def test_launch_shear_matches_golden():
    assert _norm(render.launch_frame()) == _golden("launch_shear.txt")


def test_shear_lifts_cab_keeps_bed():
    """§5.3: the launch shear moves cab/hood/grille up one row; bed, wheels,
    fenders, ground stay put."""
    flat = truck.render().splitlines()
    sheared = render.launch_frame().splitlines()
    # ground row (14) is identical (unsheared)
    assert flat[14] == sheared[14]
    # the SPEEDWAGON door text moved up one row (was row 8 → now visible at row 7)
    assert "SPEEDWAGON." in sheared[7]


@pytest.mark.parametrize("i", range(6))
def test_driveoff_frames_match_golden(i):
    assert _norm(render.driveoff_frames()[i]) == _golden(f"driveoff_{i}.txt")


def test_driveoff_moves_right_monotonically():
    """§5.2: whole-cell rightward motion — the truck's left edge only advances."""
    def left_edge(frame):
        for line in frame.splitlines():
            s = line.rstrip()
            if s:
                return len(line) - len(line.lstrip())
        return 0
    edges = [left_edge(f) for f in render.driveoff_frames()]
    assert edges == sorted(edges)
    assert edges[-1] > edges[0]


# ---- full named §6 timeline (~9s) -----------------------------------------

def test_animation_stage_order_durations_and_frame_budget():
    plan = animation.build_plan(_reference_snap())
    observed = []
    for frame in plan:
        if not observed or observed[-1] != frame.stage:
            observed.append(frame.stage)
    assert tuple(observed) == animation.STAGE_ORDER
    totals = animation.duration_by_stage(plan)
    for stage, target in animation.STAGE_DURATIONS.items():
        assert totals[stage] == pytest.approx(target)
    assert sum(frame.duration for frame in plan) == pytest.approx(8.8)
    assert animation.TOTAL_DURATION == pytest.approx(8.8)
    assert len(plan) > 100  # regression guard: never collapse back to ~16 flat frames


def test_a1_intermediate_typing_positions_and_intervals():
    frames = [f for f in animation.build_plan(_reference_snap())
              if f.stage is animation.Stage.A1_LETTERING]
    door5 = next(f for f in frames if f.lettering and f.lettering.door == "SPEED")
    bed12 = next(f for f in frames if f.lettering and f.lettering.bed == "EXPERT PARAL")
    assert door5.duration == animation.DOOR_CHAR_INTERVAL
    assert bed12.duration == animation.BED_CHAR_INTERVAL
    assert _norm(animation.plain_text(door5)) == _golden("typing_door_5.txt")
    assert _norm(animation.plain_text(bed12)) == _golden("typing_bed_12.txt")
    door_line = animation.plain_text(door5).split("\n")[8]
    assert door_line.index("SPEED") == truck.geometry()["speedwagon_door_col"]
    if door5.lettering.cursor_visible:
        assert door_line[truck.geometry()["speedwagon_door_col"] + 5] == glyphs.CURSOR


def test_a2_overlaps_scripted_flickers_in_section_order():
    frames = [f for f in animation.build_plan(_reference_snap())
              if f.stage is animation.Stage.A2_POWERUP]
    assert frames[0].truck.lit_sections == frozenset({"bed"})
    assert "SPEEDWAGON." in animation.plain_text(frames[0])  # A1 lettering persists
    assert frames[1].truck.dark_sections == frozenset({"bed"})
    # Cab begins 110ms after bed while bed is still in its local flicker script.
    elapsed = 0.0
    cab_start = None
    for frame in frames:
        if frame.truck and "cab" in frame.truck.visible_sections:
            cab_start = elapsed
            break
        elapsed += frame.duration
    assert cab_start == pytest.approx(animation.POWERUP_SECTION_GAP)
    assert frames[-1].truck.lit_sections == frozenset(truck.SECTION_ORDER)
    assert not frames[-1].truck.dark_sections
    assert {frame.truck.beam_brightness for frame in frames} == {1.0, .70}


def test_a3_has_shudder_three_puffs_idle_bounce_and_flames():
    frames = [f for f in animation.build_plan(_reference_snap())
              if f.stage is animation.Stage.A3_ENGINE_CATCH]
    assert sum(f.truck.effect_element == "puff" and f.truck.effect is not None
               for f in frames) == 3
    assert {-1, 0, 1} <= {f.truck.vertical_offset for f in frames}
    idle = [f for f in frames if f.truck.effect_element.startswith("flame:")]
    assert len(idle) == round(animation.IDLE_DURATION / animation.IDLE_FLAME_INTERVAL)
    puff = next(f for f in frames if f.truck.effect_element == "puff" and f.truck.effect)
    idle_bounce = next(f for f in idle if f.truck.vertical_offset == -1)
    assert _norm(animation.plain_text(puff)) == _golden("engine_shudder_puff.txt")
    assert _norm(animation.plain_text(idle_bounce)) == _golden("engine_idle_bounce.txt")


def test_a4_spins_wheels_doubles_flame_and_drives_fully_clear():
    frames = [f for f in animation.build_plan(_reference_snap())
              if f.stage is animation.Stage.A4_LAUNCH]
    truck_frames = [f for f in frames if f.truck is not None]
    assert {f.truck.wheel_frame for f in truck_frames} == {0, 1}
    assert all(f.truck.shear for f in truck_frames)
    spin = next(f for f in truck_frames
                if f.truck.wheel_frame == 1 and f.truck.x_offset == 0)
    assert _norm(animation.plain_text(spin)) == _golden("launch_flame_spin.txt")
    assert max(f.truck.x_offset for f in truck_frames) >= truck.WIDTH * 2
    assert animation.plain_text(truck_frames[-1]).strip() == ""
    assert frames[-1].kind == "blank"


def test_breaker_stutter_counter_bar_head_and_note_last():
    frames = [f for f in animation.build_plan(_reference_snap())
              if f.stage is animation.Stage.B_BREAKER]
    assert [f.duration for f in frames[:4]] == pytest.approx([.08, .11, .06, .14])
    assert [f.brightness for f in frames[:4]] == [1.0, .12, 1.0, .12]
    moving = next(f for f in frames[4:]
                  if glyphs.BAR_HEAD in animation.plain_text(f))
    moving_text = animation.plain_text(moving)
    assert voice.EIGHTYSIX not in moving_text
    assert _norm(moving_text) == _golden("breaker_bar_head.txt")
    note_frames = [i for i, f in enumerate(frames) if voice.EIGHTYSIX in animation.plain_text(f)]
    assert note_frames == [len(frames) - 1]
    assert frames[-1].main.tokps == 612


def test_breaker_only_suffix_is_available_for_reconnect():
    plan = animation.build_plan(_reference_snap(), start_at=animation.Stage.B_BREAKER)
    assert {frame.stage for frame in plan} == {animation.Stage.B_BREAKER}
    assert sum(frame.duration for frame in plan) == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("phase", "expected"),
    [(0.0, 1.0), (0.85, .25), (0.915, 1.0), (0.95, .50), (1.0, 1.0)],
)
def test_buzzy_w_brightness_is_pure_and_periodic(phase, expected):
    elapsed = phase * animation.BUZZ_PERIOD
    assert animation.buzz_brightness(elapsed) == expected
    assert animation.buzz_brightness(elapsed + animation.BUZZ_PERIOD) == expected


def test_headlight_beam_has_independent_1150ms_two_tier_pulse():
    assert animation.beam_brightness(0.0) == 1.0
    assert animation.beam_brightness(animation.BEAM_PULSE_PERIOD * .6) == .70
    assert animation.beam_brightness(animation.BEAM_PULSE_PERIOD) == 1.0
    full = rich_render.truck_text(
        animation.TruckState(beam_brightness=1.0), theme.Cap.TRUECOLOR)
    dim = rich_render.truck_text(
        animation.TruckState(beam_brightness=.70), theme.Cap.TRUECOLOR)
    beam_offset = full.plain.index("=====>")
    assert _style_at(full, beam_offset) == "#ffd23f"
    assert _style_at(dim, beam_offset) == theme.brightness("sign", theme.Cap.TRUECOLOR, .70)


# ---- main screen (§7) facts-first ------------------------------------------

def test_main_screen_matches_golden():
    tel = MockTelemetry(seed=7)
    snap = None
    for _ in range(12):
        snap = tel.snapshot()
    assert _norm(render.main_screen(snap)) == _golden("main_screen.txt")


def test_main_screen_facts_first_bit_last():
    """§4: a themed label never obscures the number/unit/id. The 86'd node row
    still carries its id, bar, load%, and latency BEFORE the '— 86'D' bit."""
    tel = MockTelemetry(seed=7)
    snap = None
    for _ in range(12):
        snap = tel.snapshot()
    text = render.main_screen(snap)
    assert voice.SPECIALS_HEADER in text
    assert voice.PIPELINE_FOOTER in text
    assert "tok/s" in text
    for line in text.splitlines():
        if voice.EIGHTYSIX in line:
            # facts precede the bit: node id + a bar + a latency number, then 86'D
            assert "node-" in line
            assert "ms" in line
            assert line.index("node-") < line.index(voice.EIGHTYSIX)


# ---- CLI-first command registry -------------------------------------------

def test_inspect_is_live():
    assert commands.get("inspect").wiring is Wiring.LIVE


@pytest.mark.parametrize("cid", ["run", "serve", "chat", "cli", "worker"])
def test_frontends_are_stubbed_pending_2_32(cid):
    cmd = commands.get(cid)
    assert cmd.wiring is Wiring.STUB_2_32
    # the CLI-first law: the command is still SHOWN, with the marker.
    disp = cmd.display()
    assert disp.startswith("$ ff " + cid)
    assert commands.STUB_MARKER in disp


def test_run_refuses_to_execute_a_stub():
    """A stubbed frontend is never silently 'run' — run() returns ran=False and
    the marker (fail-loud honesty), so the TUI shows the command without pretending."""
    res = commands.run("run")
    assert res.ran is False
    assert commands.STUB_MARKER in res.stderr


def test_shipped_commands_show_without_marker():
    for cid in ("split", "split-verify", "verify"):
        assert commands.STUB_MARKER not in commands.get(cid).display()


def test_ports_are_the_resolved_defaults():
    assert (commands.PORT_CHAT, commands.PORT_API, commands.PORT_MGMT) == (8985, 8967, 8915)


# NOTE (todo-2-43e): the retired `test_inspect_runs_for_real` lived here. It shelled
# out through the parked-TUI `ff_tui.commands` registry to the STALE `ff inspect` path
# (the real subcommand is `ff model inspect`), so it failed independently of TUI parking.
# Its unique value — a real subprocess proof that the installed `ff` console script is
# wired end-to-end — moved to the non-TUI CLI suite as
# tests/test_ff_inspect.py::test_ff_console_script_model_inspect_runs_for_real.


# ---- telemetry shape -------------------------------------------------------

def test_telemetry_deterministic_under_seed():
    a = MockTelemetry(seed=3).snapshot()
    b = MockTelemetry(seed=3).snapshot()
    assert a.tokps == b.tokps
    assert [n.load for n in a.nodes] == [n.load for n in b.nodes]


def test_telemetry_86_threshold_drives_state():
    """The mock always exercises the unhealthy path: a node over the latency
    threshold is 86'd and marked dead."""
    tel = MockTelemetry(seed=1)
    saw_86 = False
    for _ in range(200):
        snap = tel.snapshot()
        for n in snap.nodes:
            assert n.eightysixed == (n.latency_ms > MockTelemetry.LATENCY_86_MS)
            if n.eightysixed:
                assert n.state == "dead"
                saw_86 = True
    assert saw_86


# ---- §8 degradation ladder + glyphs ---------------------------------------

@pytest.mark.parametrize("cap", list(theme.Cap))
def test_resolve_every_token_every_cap(cap):
    for token in theme.PALETTE:
        theme.resolve(token, cap)  # must not raise
    # MONO yields empty strings (plain rendering)
    if cap is theme.Cap.MONO:
        assert theme.resolve("tube", cap) == ""


def test_resolve_unknown_token_fails_loud():
    with pytest.raises(KeyError):
        theme.resolve("chartreuse", theme.Cap.TRUECOLOR)


@pytest.mark.parametrize(
    ("env", "isatty", "expected"),
    [
        ({"TERM": "xterm", "NO_COLOR": "1"}, True, theme.Cap.MONO),
        ({"TERM": "dumb", "FF_TUI_COLOR": "truecolor"}, True, theme.Cap.MONO),
        ({"TERM": "", "COLORTERM": "truecolor"}, True, theme.Cap.MONO),
        ({"TERM": "xterm", "FF_TUI_COLOR": "256"}, True, theme.Cap.XTERM256),
        ({"TERM": "xterm", "COLORTERM": "truecolor"}, False, theme.Cap.TRUECOLOR),
        ({"TERM": "xterm-kitty"}, False, theme.Cap.TRUECOLOR),
        ({"TERM": "xterm-256color"}, False, theme.Cap.XTERM256),
        ({"TERM": "xterm-256color"}, True, theme.Cap.TRUECOLOR),
        ({"TERM": "xterm"}, True, theme.Cap.TRUECOLOR),
        ({"TERM": "vt100"}, False, theme.Cap.ANSI16),
    ],
)
def test_detect_cap_precedence_and_optimistic_interactive_default(env, isatty, expected):
    assert theme.detect_cap(environ=env, isatty=isatty) is expected


def test_invalid_force_capability_fails_loud():
    with pytest.raises(ValueError, match="FF_TUI_COLOR"):
        theme.detect_cap("sparkles", environ={"TERM": "xterm"}, isatty=True)


def test_app_capability_pin_cannot_override_hard_mono(monkeypatch):
    from ff_tui.app import SpeedwagonApp

    monkeypatch.setenv("NO_COLOR", "1")
    assert SpeedwagonApp(capability=theme.Cap.TRUECOLOR).capability is theme.Cap.MONO
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "dumb")
    assert SpeedwagonApp(capability=theme.Cap.TRUECOLOR).capability is theme.Cap.MONO


def test_ansi_flame_ramp_collapses_to_one_colour():
    assert len({theme.flame(i, theme.Cap.ANSI16) for i in range(5)}) == 1


@pytest.mark.parametrize(
    ("cap", "required", "forbidden"),
    [
        (theme.Cap.TRUECOLOR,
         {"#d98a3f", "#8a5f36", "#ff7a2f", "#ffd23f", "#3fe8ff", "#5a5f70"},
         set()),
        (theme.Cap.XTERM256,
         {"color(172)", "color(137)", "color(208)", "color(220)", "color(87)"},
         {"#d98a3f"}),
        (theme.Cap.ANSI16,
         {"yellow", "bright_yellow", "bright_cyan", "bright_black"},
         {"#d98a3f", "color(172)"}),
        (theme.Cap.MONO, set(), {"#d98a3f", "color(172)", "yellow"}),
    ],
)
def test_coloured_truck_uses_per_element_spans_at_every_cap(cap, required, forbidden):
    text = rich_render.truck_text(animation.TruckState(), cap)
    styles = {str(span.style) for span in text.spans}
    assert required <= styles
    assert not (styles & forbidden)
    if cap is theme.Cap.MONO:
        assert not styles
    assert text.plain == truck.render()


def test_status_colours_bars_and_86_note_not_whole_rows():
    text = rich_render.main_screen_text(_reference_snap(), theme.Cap.TRUECOLOR)
    healthy = text.plain.index("████████░░")
    unhealthy_row = text.plain.index("node-3")
    unhealthy_bar = text.plain.index("██░░░░░░░░", unhealthy_row)
    note = text.plain.index(voice.EIGHTYSIX_DASH, unhealthy_row)
    assert _style_at(text, healthy) == "#3fe8ff"
    assert _style_at(text, unhealthy_row) == "#5a5f70"
    assert _style_at(text, unhealthy_bar) == "#ff4d2e"
    assert _style_at(text, note) == "#ff4d2e"


def test_sparkline_newest_cell_is_hottest():
    text = rich_render.main_screen_text(_reference_snap(), theme.Cap.TRUECOLOR)
    spark = glyphs.sparkline(_reference_snap().tokps_window)
    start = text.plain.index(spark)
    assert _style_at(text, start) == theme.flame(4, theme.Cap.TRUECOLOR)
    assert _style_at(text, start + len(spark) - 1) == theme.flame(0, theme.Cap.TRUECOLOR)


def test_plain_checklist_uses_all_real_stage_labels_and_ascii_markers():
    pending = render.plain_checklist(0)
    done = render.plain_checklist(len(voice.CHECKLIST))
    for label, _real_stage in voice.CHECKLIST:
        assert label in pending
    assert pending.count("[.]") == len(voice.CHECKLIST)
    assert done.count("[check]") == len(voice.CHECKLIST)


def test_bar_and_sparkline_glyphs():
    assert glyphs.bar(0.0, 10) == glyphs.BAR_EMPTY * 10
    assert glyphs.bar(1.0, 10) == glyphs.BAR_FULL * 10
    assert glyphs.bar(0.5, 10).count(glyphs.BAR_FULL) == 5
    assert glyphs.BAR_HEAD in glyphs.bar(0.5, 10, animating_head=True)
    sl = glyphs.sparkline([1, 2, 3, 9])
    assert sl[-1] == glyphs.SPARK[-1]  # newest+hottest is the tallest step
    assert all(c in glyphs.SPARK for c in sl)


# ---- headless App drive ----------------------------------------------------

def test_app_final_state_without_animation():
    """§5.8: the finished main screen is reachable WITHOUT running animation
    code — skip_loading pushes MenuScreen directly."""
    from ff_tui.app import SpeedwagonApp, MenuScreen, WizardScreen, StatusScreen

    async def drive():
        app = SpeedwagonApp(skip_loading=True, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert type(app.screen).__name__ == "MenuScreen"
            app.push_screen(WizardScreen())
            await pilot.pause()
            assert type(app.screen).__name__ == "WizardScreen"
            await pilot.press("n", "n", "p")
            await pilot.pause()
            app.pop_screen()
            await pilot.pause()
            app.push_screen(StatusScreen())
            await pilot.pause()
            assert type(app.screen).__name__ == "StatusScreen"

    asyncio.run(drive())


def test_loading_screen_is_skippable():
    """§5.8: a keypress cancels the loading sequence and jumps to the menu."""
    from ff_tui.app import SpeedwagonApp

    async def drive():
        app = SpeedwagonApp(skip_loading=False, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert type(app.screen).__name__ == "LoadingScreen"
            await pilot.press("space")  # any key skips (§5.8)
            await pilot.pause()
            assert type(app.screen).__name__ == "MenuScreen"

    asyncio.run(drive())


def test_exported_truecolor_svg_contains_the_real_palette():
    """Empirical integration proof: Textual's compositor preserves our RGB spans."""
    from ff_tui.app import LoadingScreen, SpeedwagonApp, StatusScreen

    async def drive():
        app = SpeedwagonApp(skip_loading=True, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu_svg = app.export_screenshot().lower()
            for colour in ("#ff7a2f", "#ffd23f", "#3fe8ff"):
                assert colour in menu_svg
            app.push_screen(StatusScreen())
            await pilot.pause()
            status_svg = app.export_screenshot().lower()
            for colour in ("#ff7a2f", "#ffd23f", "#3fe8ff", "#ff4d2e",
                           "#5a5f70", "#232634"):
                assert colour in status_svg
            truck_frame = animation.TimedFrame(
                animation.Stage.A3_ENGINE_CATCH, 30.0, "truck",
                truck=animation.TruckState(),
            )
            app.switch_screen(LoadingScreen(frames=[truck_frame]))
            await pilot.pause()
            truck_svg = app.export_screenshot().lower()
            for colour in ("#ff7a2f", "#ffd23f", "#3fe8ff", "#d98a3f",
                           "#8a5f36", "#5a5f70", "#232634"):
                assert colour in truck_svg

    asyncio.run(drive())


@pytest.mark.parametrize(
    ("cap", "svg_marker"),
    [
        (theme.Cap.TRUECOLOR, "#ff7a2f"),
        (theme.Cap.XTERM256, "#ff8700"),
        (theme.Cap.ANSI16, "#d08442"),
        (theme.Cap.MONO, None),
    ],
)
def test_app_level_rendering_matrix_changes_with_forced_capability(
    cap, svg_marker,
):
    from ff_tui.app import SpeedwagonApp, StatusScreen

    async def drive():
        app = SpeedwagonApp(skip_loading=True, capability=cap)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.push_screen(StatusScreen())
            await pilot.pause()
            assert app.capability is cap
            rendered = app.screen.query_one("#status").render()
            styles = {str(span.style) for span in rendered.spans}
            svg = app.export_screenshot().lower()
            if cap is theme.Cap.MONO:
                assert not styles
                semantic_hex = {swatch.hex for swatch in theme.PALETTE.values()}
                semantic_hex |= {swatch.hex for swatch in theme.FLAME}
                assert not any(colour in svg for colour in semantic_hex)
                assert "#08080d" not in svg  # MONO CSS uses terminal default
            else:
                assert styles
                assert svg_marker in svg

    asyncio.run(drive())


def test_buzzy_w_timer_is_independent_of_loading_timer():
    from ff_tui.app import SpeedwagonApp

    async def drive():
        app = SpeedwagonApp(skip_loading=False, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app._buzz_timer is not None
            assert app.screen._sequence_timer is not None
            assert app._buzz_timer is not app.screen._sequence_timer

    asyncio.run(drive())


@pytest.mark.parametrize("stage", animation.STAGE_ORDER)
def test_any_key_interrupts_every_named_stage(stage):
    from ff_tui.app import LoadingScreen, MenuScreen, SpeedwagonApp

    async def drive():
        app = SpeedwagonApp(skip_loading=True, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            frame = animation.TimedFrame(stage, 30.0, "blank")
            app.switch_screen(LoadingScreen(frames=[frame]))
            await pilot.pause()
            assert app.screen._frames[0].stage == stage
            await pilot.press("x")
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)

    asyncio.run(drive())


def test_skip_and_reduced_motion_never_build_animation(monkeypatch):
    from ff_tui.app import MenuScreen, SpeedwagonApp

    def forbidden(*_args, **_kwargs):
        raise AssertionError("animation plan must not be built")

    monkeypatch.setattr(animation, "build_plan", forbidden)

    async def drive(skip_loading, reduced_motion):
        app = SpeedwagonApp(
            skip_loading=skip_loading,
            reduced_motion=reduced_motion,
            capability=theme.Cap.TRUECOLOR,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, MenuScreen)
            if reduced_motion:
                assert app._buzz_timer is None

    asyncio.run(drive(True, False))
    asyncio.run(drive(False, True))


def test_reduced_motion_environment_toggle_is_honoured(monkeypatch):
    from ff_tui.app import MenuScreen, SpeedwagonApp

    monkeypatch.setenv("FF_TUI_REDUCED_MOTION", "1")

    async def drive():
        app = SpeedwagonApp(capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app.reduced_motion is True
            assert isinstance(app.screen, MenuScreen)
            assert app._buzz_timer is None

    asyncio.run(drive())


def test_no_color_and_narrow_terminals_take_plain_loading_path(monkeypatch):
    from ff_tui.app import SpeedwagonApp

    async def no_color_drive():
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setenv("TERM", "xterm")
        app = SpeedwagonApp(skip_loading=False)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app.capability is theme.Cap.MONO
            assert app.screen._frames[0].stage == "plain checklist"
            assert "[.]" in app.screen.query_one("#art").render().plain
            assert app._buzz_timer is None

    async def narrow_drive():
        app = SpeedwagonApp(skip_loading=False, capability=theme.Cap.TRUECOLOR)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert app.screen._frames[0].stage == "plain checklist"

    asyncio.run(no_color_drive())
    monkeypatch.delenv("NO_COLOR", raising=False)
    asyncio.run(narrow_drive())
