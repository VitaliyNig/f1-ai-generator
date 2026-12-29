"""Progress, cancellation and local diagnostic records. No network access."""

import json
import math
import re
import time
import zipfile

from .files import new_file
from . import run_log


class Cancelled(InterruptedError):
    """The caller requested cancellation before output publication."""


class JobLog:
    """One log per invocation. Publication is the final cancellation point."""

    def __init__(self, *, stream=None, signal=None):
        self.started = time.perf_counter()
        self.stream = stream
        self.signal = signal
        self.publishing = False
        self.events = []
        self.stage = "setup"
        self.partial = {}

    @property
    def elapsed(self):
        return time.perf_counter() - self.started

    def check(self):
        if not self.publishing and self.signal is not None:
            if self.signal.exists() or self.signal.is_symlink():
                raise Cancelled("Cancelled before publication")

    def __call__(self, done, total, label, *, stage=None, vehicle=None):
        self.check()
        if vehicle is None and "/" in label and self.stage in ("fleet", "ers", "corners", "setup", "analysis",
                                                                "strategy", "brakes", "vp", "surface", "package", "write"):
            if re.fullmatch(r"[a-z0-9_]+/[a-z0-9_]+", label):
                stage, vehicle = "fleet", label
        self.stage = stage or run_log.LABELS.get(label, self.stage)
        if label in ("Publishing verified fragments", "Publishing verified package"):
            self.publishing = True
        item = dict(
            event="progress",
            stage=self.stage,
            elapsed_s=round(self.elapsed, 6),
            label=str(label)[:160],
            done=int(done),
            total=int(total),
            publishing=self.publishing,
        )
        if vehicle:
            item["vehicle"] = vehicle
        self.events.append(item)
        if self.stream is not None:
            try:
                print(json.dumps(item, allow_nan=False), file=self.stream, flush=True)
            except (OSError, ValueError):
                # Closing a log consumer must not change the result of a running job.
                self.stream = None


def checkpoint(progress, stage, *, vehicle=None, report=None):
    """Extra checkpoints for the built-in logger. Preserve library callback signatures."""
    if not isinstance(progress, JobLog):
        return
    if report is not None:
        progress.partial = report
    last = progress.events[-1] if vehicle and progress.events else {}
    progress(last.get("done", 0), last.get("total", 0), vehicle or run_log.stage_name(stage),
             stage=stage, vehicle=vehicle)


def _number(value):
    return type(value) in (float, int) and 0 <= value < 1e15 and math.isfinite(value)


def shareable(data):
    """Positive list only. Treat all input strings and imported reports as untrusted."""
    info = {}
    choices = {
        "operation": (
            "games",
            "models",
            "detect",
            "discover",
            "apply",
            "inspect",
            "validate",
            "optimize",
            "profiles",
            "generate",
            "strategy",
            "trajectory",
            "benchmark",
            "compare",
            "export",
            "telemetry",
            "experiment",
            "native-reference",
            "pit-audit",
            "qualifying",
        ),
        "status": ("Passed", "Failed", "Rejected", "Review", "Inconclusive", "Cancelled", "Running"),
        "error_type": (
            "Cancelled",
            "KeyboardInterrupt",
            "ChangedSource",
            "WorkerError",
            "UsageError",
            "NotImplementedError",
            "ValueError",
            "FileExistsError",
            "FileNotFoundError",
            "PermissionError",
            "RuntimeError",
            "BadZipFile",
            "KeyError",
            "TypeError",
            "OSError",
            "OverflowError",
            "MemoryError",
            "ImportError",
            "ModuleNotFoundError",
        ),
    }
    for key, options in choices.items():
        if data.get(key) in options:
            info[key] = data[key]
    version = r"\d{1,4}(?:\.\d{1,4}){1,3}(?:(?:a|b|rc)\d{1,3})?"
    for key, pattern in (("generator", version), ("core", version), ("revision", "[a-f0-9]{40}")):
        if isinstance(data.get(key), str) and re.fullmatch(pattern, data[key], flags=re.ASCII):
            info[key] = data[key]
    for key in ("api", "elapsed_s"):
        if _number(data.get(key)):
            info[key] = data[key]
    # The executable fingerprint identifies an installation version, not a local track.
    build = data.get("build", {})
    if isinstance(build, str):
        build = data
    if isinstance(build, dict):
        if build.get("game") == "f1_25":
            info["game"] = "f1_25"
        for field in ("version", "adapter"):
            if isinstance(build.get(field), str) and re.fullmatch(version, build[field], flags=re.ASCII):
                info["game_version" if field == "version" else field] = build[field]
        if isinstance(build.get("build"), str) and re.fullmatch("[a-f0-9]{64}", build["build"]):
            info["build"] = build["build"]
    for field, summary in (
        ("profiles", "profile_count"),
        ("vehicles", "vehicle_count"),
        ("warnings", "warning_count"),
        ("missing", "missing_count"),
        ("resource_changes", "change_count"),
        ("events", "event_count"),
    ):
        if isinstance(data.get(field), (dict, list)):
            info[summary] = len(data[field])
    pit = data.get("pit_clearance")
    if isinstance(pit, dict) and pit.get("status") in ("Passed", "Rejected", "Inconclusive"):
        info["pit_clearance"] = pit["status"]
    profiles = data.get("profiles")
    if profiles and isinstance(profiles, dict):
        residuals = [p.get("residual_mps") for p in profiles.values() if isinstance(p, dict)]
        if len(residuals) == len(profiles) and all(map(_number, residuals)):
            info["max_residual_mps"] = max(residuals)
    settings = data.get("settings")
    if isinstance(settings, dict) and settings.get("mode") in ("geometry", "measured"):
        info["mode"] = settings["mode"]
    solver = data.get("solver")
    if isinstance(solver, dict):
        if solver.get("backend") in ("casadi", "fallback_2step_3d", "fallback_warmstart"):
            info["solver_backend"] = solver["backend"]
        for field in ("converged", "warmstart_fallback"):
            if type(solver.get(field)) is bool:
                info[field] = solver[field]
        if _number(solver.get("iterations")):
            info["iterations"] = solver["iterations"]
    checks = data.get("checks")
    if data.get("schema") == "installed-references/1" and isinstance(checks, dict):
        info["reference_checks"] = {
            state: checks[state]
            for state in ("Passed", "Failed", "Inconclusive", "Not Tested")
            if type(checks.get(state)) is int and 0 <= checks[state] <= 616
        }
    elif isinstance(checks, dict):
        info["failed_checks"] = sum(x is False for x in checks.values())
        info["unknown_checks"] = sum(x is None for x in checks.values())
    timing = data.get("timing_s")
    if isinstance(timing, dict):
        allowed = (
            "inspect",
            "vehicles",
            "inputs",
            "solve",
            "review",
            "fleet_and_grids",
            "preparation_and_solve",
            "write",
            "verify",
        )
        info["timing_s"] = {k: timing[k] for k in allowed if _number(timing.get(k))}
    if log := run_log.redacted(data.get("run_log")):
        info["run_log"] = log
    return info


def diagnostic(path, data):
    """Create an optional, compact diagnostic. Never include full reports or logs."""
    info = shareable(data)
    human = ["F1 AI Generator | Offline diagnostic", ""]
    for field, value in info.items():
        if field == "run_log":
            if "stage" in value:
                human.append("Last stage    " + run_log.stage_name(value["stage"]))
            if "output" in value:
                human.append(run_log.OUTPUT[value["output"]][0])
            for row in value.get("issues", []):
                human.append(f"[{row['level'].upper()}]  {run_log.stage_name(row['stage'])}  /  {row['code']}")
                if action := run_log.ACTIONS[row["code"]][0]:
                    human.append(action)
            continue
        human.append(f"{field.replace('_', ' ').capitalize()}  {json.dumps(value, sort_keys=True)}")
    with new_file(path) as pending:
        with zipfile.ZipFile(pending, "x", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("diagnostic.json", json.dumps(info, indent=2, allow_nan=False))
            archive.writestr("summary.txt", "\n".join(human) + "\n")
        with zipfile.ZipFile(pending) as archive:
            if archive.testzip() is not None or json.loads(archive.read("diagnostic.json")) != info:
                raise ValueError("Diagnostic readback failed")


def write_report(path, data):
    """Only make a full report visible after successful serialization."""
    raw = json.dumps(data, allow_nan=False)
    if path:
        with new_file(path) as pending:
            with pending.open("x", encoding="utf-8") as file:
                file.write(raw)
    return raw
