"""Bounded in-memory session history. No automatic files or network requests."""

from datetime import datetime
from pathlib import Path

from . import __version__, run_log


class History:
    """Share recent runs between the guided screen and advanced tools.

    Store short log records rather than retaining entire track and solver reports.
    An active entry can be inspected without interrupting the calculation.
    """

    def __init__(self):
        self.items = []
        self.serial = 0
        self.window = None

    def begin(self, operation, *, package=None, game=None):
        data = dict(operation=operation, generator=__version__, status="Running", events=[])
        if package:
            data["track"] = Path(package).name
        item = dict(data=data, game=game or None, time=datetime.now().astimezone().isoformat(timespec="seconds"))
        self.items.insert(0, item)
        del self.items[12:]
        self.serial += 1
        return item

    def progress(self, item, event):
        if item and event.get("event") == "progress":
            item["data"]["events"].append(event)
            self.serial += 1

    def finish(self, item, result):
        data = item["data"]
        result.setdefault("operation", data["operation"])
        result.setdefault("status", "Passed")
        if not result.get("events") and data["events"]:
            result["events"] = data["events"]
        if "run_log" not in result:
            run_log.attach(result)
        for key in ("track", "generator", "revision", "core", "api", "elapsed_s", "operation",
                    "error_type", "build", "status", "run_log"):
            if key in result:
                data[key] = result[key]
        data.pop("events", None)
        self.serial += 1

    def problem(self, operation, stage, error, **paths):
        item = self.begin(operation, **paths)
        result = dict(operation=operation, status="Failed", error=str(error))
        if isinstance(error, Exception):
            result["error_type"] = type(error).__name__
        self.finish(item, run_log.attach(result, stage=stage))

    @staticmethod
    def snapshot(item):
        data = item["data"]
        if "run_log" not in data:
            data = run_log.attach(dict(data))
        return dict(data, recorded_at=item["time"])

    def show(self, parent, ru):
        from .log_window import LogWindow

        if self.window and self.window.dialog.winfo_exists():
            if self.window.ru == ru and self.window.dialog.master == parent:
                self.window.dialog.lift()
                self.window.select(0)
                return self.window
            self.window.dialog.destroy()
        self.window = LogWindow(parent, self, ru)
        return self.window
