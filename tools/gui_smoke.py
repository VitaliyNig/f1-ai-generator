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
        app.lang = "ru"
        app.draw()
        button = app.view.buttons["start"]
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
        return {"drop": app.drops, "languages": 2}
    finally:
        app.close()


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
