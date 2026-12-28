"""Verify the bundled Tk runtime and the packaged GUI-to-CLI round trip."""

import json
import time
import tkinter as tk

from f1_ai import __version__, desktop
from f1_ai.gui import Window


def check():
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda kind, value, trace: errors.append(str(value))
    try:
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
