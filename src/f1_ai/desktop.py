"""Translate desktop choices into the same offline CLI used by automation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading

from .catalog import GAMES


@dataclass(frozen=True)
class Action:
    title: str
    caption: str
    help: str
    inputs: tuple[str, ...] = ("package", "game")


GUIDED = Action("OCP and full AI", "Calculate and apply all", "Write a new ZIP using verified native gates.")


ACTIONS = {
    "inspect": Action(
        "Inspect",
        "Inspect track",
        "List contained resources and missing data. No installation needed.",
        ("package",),
    ),
    "detect": Action(
        "Detect game",
        "Detect game",
        "Read the local build fingerprint and the adapter's available operations.",
        ("game",),
    ),
    "validate": Action(
        "Validate",
        "Check layout",
        "Check the main route, metadata and resource inventory. This is a partial check.",
        ("package",),
    ),
    "profiles": Action(
        "Speed profiles",
        "Calculate profiles",
        "Study a 3D QSS lap and its deceleration bands. Contact and active aero remain unverified.",
    ),
    "generate": Action(
        "Braking and VP",
        "Generate",
        "Calculate native brake settings and main and pit clocks. The source stays unchanged.",
    ),
    "strategy": Action(
        "Race strategy",
        "Calculate strategy",
        "Use measured clocks to calculate fuel, tyre wear and energy for available vehicles.",
    ),
    "optimize": Action(
        "Corridor line",
        "Fit corridor",
        "Fit a minimum-curvature candidate without a game. No contact or pit certification.",
        ("package",),
    ),
    "trajectory": Action(
        "Racing line",
        "Solve trajectory",
        "Review measured limits using a weighted fleet. No trajectory is applied to a package.",
    ),
    "pit-audit": Action(
        "Pit clearance",
        "Check pit lane",
        "Check body, tyres, steering and track volumes along the existing pit line. Read-only.",
    ),
    "export": Action(
        "Package export",
        "Verify package",
        "Run the full measured roster. Verify in memory or write a separate ZIP. No installation.",
    ),
    "telemetry": Action(
        "Telemetry",
        "Compare telemetry",
        "Compare an aligned lap or a recorded AI cohort against one saved speed profile.",
        ("csv", "report"),
    ),
    "benchmark": Action(
        "Benchmark",
        "Run benchmark",
        "Run local numerical checks on synthetic circuits. No track files or game required.",
        (),
    ),
    "experiment": Action(
        "Physics lab",
        "Run experiment",
        "Measure one lateral force model on synthetic circuits and analytical controls. Save JSON to compare.",
        (),
    ),
    "native-reference": Action(
        "Installed references",
        "Compare tracks",
        "Compare brakes, speeds and strategies with installed tables. No game launch or output package.",
        ("game",),
    ),
    "compare": Action(
        "Compare versions",
        "Compare results",
        "Compare two compatible benchmark reports or two physics experiments.",
        ("before", "after"),
    ),
}


def command(operation, fields, *, build=None):
    """Build argv without shell expansion, hidden defaults or silent feature fallback."""
    action = GUIDED if operation == "apply" else ACTIONS[operation]
    argv = [operation]
    for key in action.inputs:
        if not str(fields.get(key, "")).strip():
            raise ValueError(f"Choose the {key} input.")
        path = Path(fields[key]).expanduser().absolute()
        if key == "game":
            if not path.is_dir():
                raise ValueError("Choose the installed game directory.")
            if operation != "detect":
                argv.append("--game")
        elif not path.is_file():
            raise ValueError(f"Select an existing {key} file.")
        argv.append(str(path))
    if "package" in action.inputs or "game" in action.inputs:
        game = fields.get("game_id", next(iter(GAMES)))
        if game not in GAMES:
            raise ValueError("Choose a supported game.")
        if build is not None and operation in GAMES[game]["requires"]:
            if build.get("game") != game or build.get("adapter") != GAMES[game]["adapter"]:
                raise ValueError("Check this installation again with the selected adapter.")
            required = GAMES[game]["requires"][operation]
            if operation == "generate" and fields.get("mode", "measured") == "measured":
                required += ("measured",)
            missing = [key for key in required if key not in build.get("capabilities", ())]
            if missing:
                raise ValueError("Unavailable for the detected build: " + ", ".join(missing))
        argv.extend(("--game-id", game))
    if operation in ("inspect", "validate", "generate", "strategy", "export", "apply", "native-reference", "pit-audit"):
        argv.append("--plot-data")

    def option(field):
        value = str(fields.get(field, "")).strip()
        if field in {"pressure", "grip", "fuel", "pit_limit_mps", "ipopt_seconds"}:
            value = value.replace(",", ".")
        if value:
            argv.append("--" + field.replace("_", "-") + "=" + value)

    def toggle(field):
        if fields.get(field):
            argv.append("--" + field.replace("_", "-"))

    if operation in ("profiles", "generate", "strategy"):
        roster = operation != "profiles" and fields.get("complete_roster", False)
        if roster:
            argv.append("--complete-roster")
        else:
            for group in fields.get("classes", ()):
                argv.extend(("--class", group))
            option("team")
        option("pressure")
        if fields.get("wing") not in (None, "", "Configured"):
            option("wing")

    if operation == "native-reference":
        track = fields.get("reference_track", "Eight tracks")
        if track == "All tracks":
            argv.append("--all-tracks")
        elif track != "Eight tracks":
            if track not in GAMES[game]["reference_layouts"]:
                raise ValueError("Choose a registered circuit.")
            argv.extend(("--track", track))
        toggle("include_partial")
        toggle("all_teams")
        option("repeats")
    elif operation == "experiment":
        option("model")
        option("repeats")
    elif operation == "profiles":
        option("model")
        option("grip")
        option("fuel")
        toggle("qualifying")
        speeds = [str(fields.get(key, "")).strip().replace(",", ".")
                  for key in ("pit_cap", "pit_entry", "pit_exit")]
        if any(speeds):
            if not all(speeds):
                raise ValueError("Supply all three pit speeds in m/s or leave all three empty.")
            argv.extend(("--pit", *speeds))
    elif operation in ("generate", "strategy"):
        mode = fields.get("mode", "measured") if operation == "generate" else "measured"
        argv.extend(("--mode", mode))
        if mode == "geometry":
            if not str(fields.get("pit_limit_mps", "")).strip():
                raise ValueError("Fixed geometry requires a pit speed limit in m/s.")
            if roster or fields.get("wing") == "auto":
                raise ValueError("Select measured mode for a complete roster or automatic wing selection.")
            option("pit_limit_mps")
        option("directory")
    elif operation == "trajectory":
        for key in ("backend", "fuel", "mesh", "ipopt_seconds"):
            option(key)
        for key in ("transfer", "refine_wing"):
            toggle(key)
    elif operation == "pit-audit":
        for key in ("tracking_tier", "steering", "shoulder"):
            option(key)
        toggle("repair_pit")
        toggle("fit_pit")
    elif operation == "apply":
        if not str(fields.get("destination", "")).strip():
            raise ValueError("Choose a new ZIP file outside the game.")
        option("destination")
        option("source_sha256")
        for key in ("keep_pit_line", "keep_guidance", "require_pit_clearance"):
            toggle(key)
    elif operation == "export":
        if fields.get("write_package"):
            if not str(fields.get("destination", "")).strip():
                raise ValueError("Choose a new ZIP file outside the game.")
            option("destination")
        else:
            argv.append("--verify-only")
        for key in ("repair_pit", "repair_zones", "align_controllers", "require_pit_clearance"):
            toggle(key)
    elif operation == "telemetry":
        if not fields.get("car"):
            raise ValueError("Choose a vehicle from a speed profile report.")
        option("car")
        if fields.get("format", "aligned") == "ai":
            argv.extend(("--format", "ai"))
            validation = str(fields.get("validation", "")).strip()
            if validation:
                path = Path(validation).expanduser().absolute()
                if not path.is_file():
                    raise ValueError("Select an existing validation recording.")
                argv.extend(("--validation", str(path)))
            elif fields.get("calibrate"):
                raise ValueError("Choose a different session to evaluate the offset.")
            toggle("calibrate")
    return argv


@dataclass(frozen=True)
class Result:
    code: int
    data: dict


def applied(report):
    """Check all requested save receipts before presenting a published ZIP."""
    settings = report.get("settings", {})
    export = report.get("export", {})
    if (report.get("status") != "Passed" or not export.get("source_unchanged")
            or export.get("verification_only", True)):
        return False

    def written(part):
        return bool(part.get("applied") and part.get("archive_readback"))

    if not written(report.get("trajectory", {})):
        return False
    if settings.get("driver_guidance") or "guidance" in report:
        if not written(report.get("guidance", {})):
            return False
    repair = report.get("pit_correction", {})
    if repair.get("accepted") and not written(repair):
        return False
    return not settings.get("require_pit_clearance") or report.get("pit_clearance", {}).get("status") == "Passed"


def runner():
    return [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "f1_ai"]


class ChildJob:
    """Drain stderr on a worker and spool stdout. All Tk calls stay on the main thread."""

    def __init__(self, argv):
        self.events = queue.SimpleQueue()
        self.pending = False
        self.publishing = False
        self._temp = tempfile.TemporaryDirectory(prefix="f1-ai-job-")
        self.signal = Path(self._temp.name) / "stop.flag"
        try:
            self._out = tempfile.TemporaryFile(dir=self._temp.name)
            self._process = subprocess.Popen(
                [*runner(), *argv, "--progress", "--cancel-file", str(self.signal)],
                stdin=subprocess.DEVNULL,
                stdout=self._out,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except BaseException:
            if hasattr(self, "_out"):
                self._out.close()
            self._temp.cleanup()
            raise
        self.thread = threading.Thread(target=self._read, name="cli-output", daemon=True)
        self.thread.start()

    def cancel(self):
        if self.publishing or self.pending or self._process.poll() is not None:
            return False
        try:
            self.signal.touch(exist_ok=True)
        except FileNotFoundError:
            return False
        self.pending = True
        return True

    def _read(self):
        result = None
        try:
            with self._process.stderr as stream:
                for line in stream:
                    try:
                        obj = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("event") == "progress":
                        self.publishing |= bool(obj.get("publishing"))
                        self.events.put(obj)
                    elif obj.get("status") in ("Failed", "Cancelled"):
                        result = obj
            code = self._process.wait()
            if code in (0, 1, 3) and result is None:
                if self._out.tell() > 128 << 20:
                    raise ValueError("The report is too large for the desktop viewer. Use the CLI with --out.")
                self._out.seek(0)
                result = json.load(self._out)
            if not isinstance(result, dict):
                raise ValueError(f"No valid CLI result. Process exit code {code}.")
            item = Result(code, result)
        except (ValueError, OSError, UnicodeError) as error:
            item = Result(2, dict(status="Failed", error_type=type(error).__name__, error=str(error)[:300]))
        finally:
            self._out.close()
            try:
                self._temp.cleanup()
            except OSError:
                self.events.put(
                    dict(event="cleanup", label="Close open job files before cleaning the temporary directory.")
                )
        self.events.put(item)
