"""Verify the bundled Tk runtime and the packaged GUI-to-CLI round trip."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import time
import tkinter as tk

from f1_ai import __version__, desktop
from f1_ai.gui import Window


def check_home(parent):
    """Exercise both languages and the new UI states with invented data only."""
    from f1_ai.quick_start import Home, language

    screen = tk.Toplevel(parent)
    screen.attributes("-alpha", 0.0)
    app = Home(screen, scan=False)
    try:
        if sys.platform == "win32" and not app.drops:
            raise RuntimeError("The desktop cannot receive ZIP drops")
        screen.geometry("900x600")
        screen.update()
        app.view.buttons["log"].invoke()
        log = app.history.window
        log.dialog.attributes("-alpha", 0.0)
        if log.save_text.cget("state") != "disabled":
            raise RuntimeError("Cannot export an empty log")
        log.dialog.destroy()
        button = app.view.buttons["start"]
        if app.lang != "en" or button.cget("text") != "Calculate and apply all":
            raise RuntimeError("The first launch must open in English")
        if app.view.buttons["language"].cget("text") != "RU":
            raise RuntimeError("The first launch must offer Russian")
        app.view.buttons["language"].invoke()
        app.history.problem("validate", "layout", ValueError("Synthetic gate"))
        app.view.buttons["log"].invoke()
        log = app.history.window
        log.dialog.attributes("-alpha", 0.0)
        log.filters["critical"].invoke()
        screen.update()
        if "ROUTES" not in log.text.get("1.0", "end") or not log.ru:
            raise RuntimeError("Localised error detail is missing")
        log.filters["warning"].invoke()
        if "ROUTES" in log.text.get("1.0", "end"):
            raise RuntimeError("Severity filter did not hide the error")
        log.dialog.destroy()
        if language() != "ru" or app.view.buttons["language"].cget("text") != "EN":
            raise RuntimeError("The Russian preference was not saved")
        if (
            button.cget("text")
            != "\u0420\u0430\u0441\u0441\u0447\u0438\u0442\u0430\u0442\u044c \u0438 \u043f\u0440\u0438\u043c\u0435\u043d\u0438\u0442\u044c \u0432\u0441\u0451"
            or button.cget("state") != "disabled"
        ):
            raise RuntimeError("The empty home screen is not guarded")
        app.view.buttons["language"].invoke()
        if button.cget("text") != "Calculate and apply all" or language() != "en":
            raise RuntimeError("The language switch did not update the action")
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            match = SimpleNamespace(compatible=True, root=temp / "test-game", build=SimpleNamespace(version="test"))
            app._detected(0, (match, match), None)
            app.package = temp / "track.zip"
            app.package.write_bytes(b"synthetic")
            route = dict(points_m=[[0, 0, 0], [60, 0, 0], [120, 1, 100], [5, 2, 80]])
            preview = dict(track="test", status="Passed", package_sha256="b" * 64, plot=route, length_m=340.0)
            app._finish("validate", desktop.Result(0, preview))
            if app.ready or app.game:
                raise RuntimeError("The home screen chose between ambiguous installations")
            app._detected(0, (match,), None)
            if not app.ready or app.output.name != "track_AI.zip":
                raise RuntimeError("Cannot start the guided calculation")
            app._finish("apply", desktop.Result(130, {"status": "Cancelled"}))
            log = app.show_log()
            log.dialog.attributes("-alpha", 0.0)
            if "CANCELLED" not in log.text.get("1.0", "end"):
                raise RuntimeError("Cancelled run was lost")
            log.menu.invoke(1)
            if log.current["data"]["operation"] != "validate":
                raise RuntimeError("Could not open the preceding check")
            log.dialog.destroy()
            if app.saved or app.output.exists() or not app.ready:
                raise RuntimeError("Cancellation changed output or prevented a retry")
            app._finish("apply", desktop.Result(2, dict(status="Failed", error_type="ChangedSource")))
            if app.ready or app.issue[0] != "changed":
                raise RuntimeError("A stale input was kept active")
            app._finish("validate", desktop.Result(0, preview))
            result = dict(
                status="Passed",
                trajectory=dict(
                    applied=True,
                    archive_readback=True,
                    laps=dict(delta_s=-0.01),
                    gate_validation=dict(gates_shifted=3),
                ),
                plot=route,
                vehicles={},
                export=dict(source_unchanged=True, verification_only=False, size_bytes=4),
            )
            app._finish("apply", desktop.Result(0, result))
            if app.saved:
                raise RuntimeError("A missing result was displayed as saved")
            app.output.write_bytes(b"test")
            unconfirmed = dict(result, trajectory=dict(result["trajectory"], archive_readback=False))
            app._finish("apply", desktop.Result(0, unconfirmed))
            if app.saved:
                raise RuntimeError("The home screen trusted an unverified output")
            for invalid in (
                dict(result, export=dict(result["export"], verification_only=True)),
                dict(result, settings=dict(driver_guidance="driver-guidance/1")),
                dict(result, pit_correction=dict(accepted=True, applied=True, archive_readback=False)),
            ):
                app._finish("apply", desktop.Result(0, invalid))
                if app.saved:
                    raise RuntimeError("The home screen trusted a missing receipt")
            app._finish("apply", desktop.Result(0, result))
            if not app.saved or app.ready:
                raise RuntimeError("The home screen did not show the checked copy")
            app.view.buttons["new"].invoke()
            if app.ready or app.package is not None or not app.game or app.report:
                raise RuntimeError("Start over did not keep just the installation")
        return {"drop": app.drops, "languages": 2, "first_run": "en"}
    finally:
        app.close()


def check_result(parent):
    """Use a corner near the seam and a pit warning at the first sample."""
    from f1_ai.gui import RESULT_TITLE

    line = [[0, 0, 0], [200, 0, 0], [300, 0, 150], [0, 0, 130]]
    cue = dict(gear="", modifier="0.9", start_m=720., apex_kph=84.)
    display = dict(prompts=[dict(cue, position_m=[0, 0, 17])], lines_m=[line])
    plot = dict(points_m=line, pit_points_m=line[1:], pit_faults=[0], guidance=display,
                brake_points=[dict(position_m=line[0], id=8, gate=6)])
    aid = dict(after=dict(main_drl=1, gear=1), gears=[dict(cue, brake_ids=[8], apex_m=4.)],
               archive_readback=True, layer=dict(present=True))
    part = dict(first_sample=0, last_sample=0, pit_centre=1, count=1, start_m=0., end_m=0.)
    axis = dict(samples=3, axis_faults=dict(count=1, groups=[[1, 1]], central=0),
                body=dict(wall_bad=0, floor_bad=0, wheel_bad=0), trackspace_bad=0, pit_centre_bad=1,
                zero_pose=dict(wheel=dict(central=0), body=dict(central=0)))
    pit = dict(status="Rejected", locations=dict(sections=[part]), vehicles=1, axis=axis,
               settings=dict(steering="DONOR", shoulder="PAVED", tier=dict(total_lateral_m=.25, total_yaw_deg=4)),
               checks=dict(axis=False, steering=True), curvature=dict(minimum_radius_m=20., required_radius_m=15.))
    part["breakdown"] = dict(on_line=1, reserve_only=0, tracking_only=0)
    pit["diagnosis"] = dict(priority="review", steering="clear", **part["breakdown"])
    pit["settings"]["body_reserve_m"] = .3
    plot["pit_on_line"] = [0]
    record = dict(operation="apply", status="Passed", plot=plot, pit_clearance=pit, guidance=aid,
                  trajectory=dict(original_m=line, candidate_m=line, applied=True),
                  export=dict(verification_only=False, changed_resources=3, unchanged_fragments=15, sha256="d"*64))
    for lang in ("ru", "en"):
        screen = tk.Toplevel(parent)
        screen.attributes("-alpha", 0.0)
        try:
            app = Window(screen, lang=lang, guided=desktop.Result(0, record))
            app.show_guided()
            screen.geometry("1000x665")
            screen.update()
            if app.track.pit_on_line != {0}:
                raise RuntimeError("The nominal pit sample at the first gate was lost")
            app.panel.rows[0].invoke()
            screen.update()
            if app.operation != "result" or app.track.issue_index != 0 or app.paths.winfo_ismapped():
                raise RuntimeError("The guided map did not isolate the saved result")
            app.panel.tabs[1][1].invoke()
            app.panel.rows[0].invoke()
            screen.update()
            if len(app.track.focused["points"]) != 2 or not app.show_cues.get():
                raise RuntimeError("The prompt did not focus its own braking reference")
            app.focus_button.invoke()
            if app.panel.mode != "pit":
                raise RuntimeError("Pit navigation did not restore the affected section")
            app.mode.set(desktop.ACTIONS["export"].title)
            app.change_mode()
            if app.panel or "write_package" not in app.controls:
                raise RuntimeError("Cannot return to the original-line calculation")
            app.mode.set(RESULT_TITLE)
            app.change_mode()
            if app.report is not record or app.job is not None or app.controls:
                raise RuntimeError("Reopening the result ran or modified a calculation")
        finally:
            screen.destroy()


def check():
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda kind, value, trace: errors.append(str(value))
    try:
        key = "LOCALAPPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"
        previous = os.environ.get(key)
        with tempfile.TemporaryDirectory() as profile:
            os.environ[key] = profile
            try:
                home = check_home(root)
                check_result(root)
                home["map_review"] = True
            finally:
                if previous is None:
                    del os.environ[key]
                else:
                    os.environ[key] = previous
        app = Window(root)
        for action in desktop.ACTIONS.values():
            app.mode.set(action.title)
            app.change_mode()
            root.update_idletasks()
        app.start("benchmark")
        if app.job is None:
            raise RuntimeError(app.status.get())
        deadline = time.monotonic() + 90
        while app.job is not None:
            root.update()
            if time.monotonic() > deadline:
                app.cancel()
                raise RuntimeError("The desktop CLI check timed out")
            time.sleep(0.025)
        app.show_log()
        log = app.history.window
        log.dialog.attributes("-alpha", 0.0)
        if log.current["data"]["status"] != "Passed" or not log.text.get("1.0", "end").strip():
            raise RuntimeError("Missing advanced desktop history")
        log.dialog.destroy()
        data = app.report or {}
        if (
            errors
            or data.get("generator") != __version__
            or data.get("status") != "Passed"
            or not data.get("cases")
        ):
            raise RuntimeError("Desktop benchmark did not complete successfully")
        if len(app.table.get_children()) < len(data["cases"]):
            raise RuntimeError("Incomplete benchmark results in the desktop")
        print(
            json.dumps(
                dict(
                    tk=root.tk.call("info", "patchlevel"),
                    actions=len(desktop.ACTIONS),
                    home=home,
                    cases=len(data["cases"]),
                    revision=data.get("revision"),
                    status="Passed",
                )
            )
        )
    finally:
        root.destroy()


if __name__ == "__main__":
    check()
