"""Offline command-line interface. stdout is JSON unless --human is selected."""

import argparse
from datetime import datetime, timezone
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from . import __version__, API_VERSION, CORE_VERSION
from .api import DEFAULT_GAME
from .core.models import DEFAULT_LATERAL, LAWS, LATERAL_IDS
from .files import preflight
from .jobs import Cancelled, JobLog, diagnostic, write_report
from . import run_log


def revision():
    if getattr(sys, "frozen", False):
        marker = Path(sys.executable).with_name("REVISION.txt")
        if marker.is_file():
            value = marker.read_text(encoding="ascii").strip()
            if len(value) == 40 and all(c in "0123456789abcdef" for c in value):
                return value
        return None
    try:
        from ._revision import REVISION
    except ModuleNotFoundError:
        pass
    else:
        if len(REVISION) == 40 and all(c in "0123456789abcdef" for c in REVISION):
            return REVISION
        return None
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").is_dir():
        return None
    try:
        changes = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src"], stderr=subprocess.DEVNULL, timeout=3
        )
        if changes:
            return None
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=3, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def load(path):
    if path.stat().st_size > 64 << 20:
        raise ValueError("Report exceeds 64 MiB")

    def unique(items):
        data = {}
        for key, value in items:
            if key in data:
                raise ValueError("Duplicate JSON field")
            data[key] = value
        return data

    def finite(text):
        import math

        value = float(text)
        if not math.isfinite(value):
            raise ValueError("Nonfinite JSON number")
        return value

    with path.open("rb") as stream:
        raw = stream.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        raise ValueError("Report exceeds 64 MiB")
    result = json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON report object")
    return result


def _apply_paths(args):
    """Bind all paths before the shared collision and cancellation checks."""
    from .catalog import operation
    from .files import suggested_zip

    if args.game is None:
        args.game = operation(args.game_id, "auto_game")().root
    else:
        args.game = operation(args.game_id, "probe")(args.game).root
    if args.destination is None and not args.verify_only:
        args.destination = suggested_zip(args.package, args.game)


def execute(args, *, progress=None):
    from . import benchmarks

    op = args.command
    if op == "models":
        return dict(models=[law.describe() for law in LAWS], default=DEFAULT_LATERAL)
    if op == "experiment":
        from .experiments.measure import experiment

        return experiment(args.model, repeats=args.repeats, progress=progress)
    if op == "benchmark":
        return benchmarks.benchmark()
    if op == "compare":
        return benchmarks.compare(load(args.before), load(args.after))
    if op == "telemetry":
        from .observations import telemetry

        return telemetry(args, load(args.report), progress=progress)
    from .catalog import GAMES, operation

    if op == "games":
        return dict(games=list(GAMES.values()))
    handler = operation(args.game_id, op)
    if op == "qualifying":
        return handler(
            baseline_run=args.baseline_run,
            candidate_run=args.candidate_run,
            track=args.track,
            category=args.category,
            length_m=args.length_m,
            predicted_gain=args.predicted_gain,
            finish_plane=args.finish_plane,
            segments=args.segments,
            progress=progress,
        )
    if op == "native-reference":
        return handler(
            args.game,
            tracks=args.track,
            all_tracks=args.all_tracks,
            all_teams=args.all_teams,
            repeats=args.repeats,
            include_partial=args.include_partial,
            plot_data=args.plot_data,
            progress=progress,
        )
    if op == "pit-audit":
        return handler(
            args.package,
            args.game,
            repair_pit=args.repair_pit,
            fit_pit=args.fit_pit,
            tier=args.tracking_tier,
            steering=args.steering,
            policy=args.shoulder,
            plot_data=args.plot_data,
            progress=progress,
        )
    if op == "trajectory":
        return handler(
            args.package,
            args.game,
            backend=args.backend,
            fuel_kg=args.fuel,
            max_cpu_time_s=args.ipopt_seconds,
            mesh=args.mesh,
            refine_downforce=args.refine_wing,
            transfer=args.transfer,
            progress=progress,
        )
    if op == "apply":
        result = handler(
            args.package,
            args.game,
            args.destination,
            expected_source=args.source_sha256,
            keep_pit_line=args.keep_pit_line,
            keep_guidance=args.keep_guidance,
            require_pit_clearance=args.require_pit_clearance,
            plot_data=args.plot_data,
            progress=progress,
        )
        if "export" in result and args.destination is not None:
            result["destination"] = str(args.destination)
        return result
    if op == "export":
        if args.destination is not None and args.destination.suffix.lower() != ".zip":
            raise ValueError("Choose a new ZIP output filename")
        return handler(
            args.package,
            args.game,
            args.destination,
            repair_pit=args.repair_pit,
            align_controllers=args.align_controllers,
            require_pit_clearance=args.require_pit_clearance,
            repair_zones=args.repair_zones,
            plot_data=args.plot_data,
            progress=progress,
        )
    if op in ("generate", "strategy"):
        return handler(
            args.package,
            args.game,
            classes=args.classes,
            team=args.team,
            pit_limit_mps=args.pit_limit_mps,
            wing=args.wing,
            pressure=args.pressure,
            output=args.directory,
            strategy=args.strategy,
            mode=args.mode or ("measured" if args.strategy else "geometry"),
            complete_roster=args.complete_roster,
            plot_data=args.plot_data,
            progress=progress,
        )
    if op == "discover":
        rows = handler()
        return dict(
            installations=[
                dict(directory=str(row.root), compatible=row.compatible, **asdict(row.build)) for row in rows
            ]
        )
    if op == "detect":
        return asdict(handler(args.game))
    if op == "profiles":
        return handler(
            args.package,
            directory=args.game,
            classes=args.classes,
            fuel_kg=args.fuel,
            grip=args.grip,
            wing=args.wing,
            pressure=args.pressure,
            team=args.team,
            qualifying=args.qualifying,
            model=args.model,
            pit_speeds=args.pit,
            progress=progress,
        )
    return handler(args.package, plot_data=getattr(args, "plot_data", False), progress=progress)


def parser(parser_class=argparse.ArgumentParser):
    cli = parser_class(prog="f1-ai", allow_abbrev=False)
    cli.add_argument("--version", action="version", version=__version__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, help="Create a new JSON file")
    common.add_argument("--human", action="store_true", help="Print a concise summary")
    common.add_argument("--log", type=Path, help="Save a private text run log (.txt or .log) after input checks")
    common.add_argument("--diagnostics", type=Path, help="Create a redacted diagnostic ZIP")
    common.add_argument("--progress", action="store_true", help="Write JSON progress events to stderr")
    common.add_argument("--cancel-file", type=Path, help="Stop at a checkpoint if this file appears")
    commands = cli.add_subparsers(dest="command", required=True)

    def add(name):
        command = commands.add_parser(name, parents=[common], allow_abbrev=False)
        if name in (
            "detect",
            "discover",
            "apply",
            "qualifying",
            "inspect",
            "validate",
            "optimize",
            "profiles",
            "generate",
            "native-reference",
            "pit-audit",
            "trajectory",
            "strategy",
            "export",
        ):
            command.add_argument("--game-id", default=DEFAULT_GAME, help="Select an ID from the games command")
        if name in (
            "inspect",
            "validate",
            "generate",
            "strategy",
            "export",
            "apply",
            "native-reference",
            "pit-audit",
        ):
            command.add_argument("--plot-data", action="store_true", help="Include local route and VP plot data")
        return command

    commands.add_parser("gui", help="Open the desktop workspace").add_argument("package", nargs="?", type=Path)
    add("games")
    add("models")
    add("benchmark")
    reference = add("native-reference")
    reference.add_argument("--game", type=Path, required=True)
    layout = reference.add_mutually_exclusive_group()
    layout.add_argument("--track", action="append", help="Repeat to select registered track codes")
    layout.add_argument("--all-tracks", action="store_true", help="Use all 28 layouts")
    reference.add_argument("--all-teams", action="store_true", help="Include every stock constructor and F2")
    reference.add_argument("--include-partial", action="store_true", help="Separate incomplete TRN cases")
    reference.add_argument("--repeats", type=int, default=3, help="Timed flying laps per model, 3 to 20")
    experiment = add("experiment")
    experiment.add_argument("--model", default=DEFAULT_LATERAL, choices=LATERAL_IDS)
    experiment.add_argument("--repeats", type=int, default=3, help="Timed runs per case, 3 to 20")
    add("discover")
    add("detect").add_argument("game", type=Path)
    for name in ("inspect", "validate", "optimize", "profiles"):
        cmd = add(name)
        cmd.add_argument("package", type=Path)
    cmd.add_argument("--game", type=Path, required=True)
    cmd.add_argument("--class", dest="classes", action="append", help="Repeat to select more classes")
    cmd.add_argument("--team")
    cmd.add_argument("--wing")
    cmd.add_argument("--pressure", type=float)
    cmd.add_argument("--fuel", type=float, default=0.0)
    cmd.add_argument("--grip", type=float, default=1.0)
    cmd.add_argument("--pit", type=float, nargs=3, metavar=("CAP", "ENTRY", "EXIT"), help="Pit sensitivity in m/s")
    cmd.add_argument(
        "--model",
        default=DEFAULT_LATERAL,
        choices=LATERAL_IDS,
        help="Lateral force law for main speed analysis only",
    )
    cmd.add_argument("--qualifying", action="store_true", help="Constrain ERS work on a flying lap")
    study = add("trajectory")
    study.add_argument("package", type=Path)
    study.add_argument("--game", type=Path, required=True)
    study.add_argument("--backend", choices=("auto", "fallback", "casadi"), default="auto")
    study.add_argument("--fuel", type=float, default=40.0, help="Fuel mass in kg, within each car's tank")
    study.add_argument("--mesh", type=int, help="Target number of mesh intervals (32-1500)")
    study.add_argument("--ipopt-seconds", type=float, help="IPOPT CPU time budget")
    study.add_argument("--transfer", action="store_true", help="Evaluate a native gate transfer in memory")
    study.add_argument("--refine-wing", action="store_true", help="Re-evaluate downforce on the candidate")
    for operation in ("generate", "strategy"):
        gen = add(operation)
        gen.add_argument("package", type=Path)
        gen.add_argument("--game", type=Path, required=True)
        gen.add_argument("--class", dest="classes", action="append")
        gen.add_argument("--team")
        gen.add_argument("--mode", choices=["geometry", "measured"], default=None)
        gen.add_argument("--complete-roster", action="store_true", help="Include auxiliary classes and safety cars")
        gen.add_argument("--wing", help="Wing level or auto for the measured fleet optimum")
        gen.add_argument("--pressure", type=float)
        gen.add_argument("--pit-limit-mps", type=float, help="Required for geometry mode only")
        gen.add_argument("--directory", type=Path, help="New folder for verified native fragments")
        if operation == "generate":
            gen.add_argument(
                "--strategy", action="store_true", help="Calculate fuel, tyres and ERS with measured VP"
            )
        else:
            gen.set_defaults(strategy=True)
    pit = add("pit-audit")
    pit.add_argument("package", type=Path)
    pit.add_argument("--game", type=Path, required=True)
    pit.add_argument("--fit-pit", action="store_true", help="Preview the guided pit fit and verify all affected cubics")
    pit.add_argument("--repair-pit", action="store_true", help="Check the connector and yield proposal in memory")
    pit.add_argument("--steering", choices=("DONOR", "VERY_HIGH"), default="DONOR")
    pit.add_argument("--shoulder", choices=("PAVED", "ONE_WHEEL"), default="PAVED")
    pit.add_argument("--tracking-tier", choices=("standard", "narrow", "street_narrow"), default="street_narrow")
    guided = add("apply")
    guided.add_argument("package", type=Path, help="Track package for a full OCP and AI rebuild")
    guided.add_argument("--game", type=Path, help="Local installation. Omit for automatic Steam detection")
    guided.add_argument("--source-sha256", help="Require this exact SHA-256 from the validated package")
    guided.add_argument("--keep-guidance", action="store_true", help="Preserve the authored DRL and suggested gears")
    guided.add_argument("--keep-pit-line", action="store_true", help="Keep pit controls and only repair mandatory links")
    guided.add_argument("--require-pit-clearance", action="store_true", help="Require absolute pit clearance")
    output = guided.add_mutually_exclusive_group()
    output.add_argument("--destination", type=Path, help="New ZIP filename. Defaults to an unused _AI.zip sibling")
    output.add_argument("--verify-only", action="store_true", help="Verify in memory without saving a ZIP")
    export = add("export")
    export.add_argument(
        "--require-pit-clearance",
        action="store_true",
        help="Block even a verification-only export if the minimum paved PIT check does not pass",
    )
    export.add_argument("package", type=Path)
    export.add_argument("--game", type=Path, required=True)
    target = export.add_mutually_exclusive_group(required=True)
    target.add_argument("--destination", type=Path, help="New ZIP filename")
    target.add_argument(
        "--verify-only", action="store_true", help="Build and verify in RAM without writing a package (2 GiB limit)"
    )
    export.add_argument(
        "--repair-pit",
        action="store_true",
        help="Allow relinking an invalid junction and adding a missing yield zone",
    )
    export.add_argument(
        "--repair-zones",
        action="store_true",
        help="Allow small Main boundary shifts and missing pit-entry brake markers, then recheck all VP rows",
    )
    export.add_argument(
        "--align-controllers", action="store_true", help="Use matching controllers from the local game if needed"
    )
    compare = add("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    t = add("telemetry")
    t.add_argument("csv", type=Path)
    t.add_argument("report", type=Path)
    t.add_argument("--car", required=True)
    t.add_argument("--format", choices=("aligned", "ai"), default="aligned")
    t.add_argument("--additional", type=Path, action="append", default=[], help="Additional AI training CSV")
    t.add_argument("--validation", type=Path, action="append", default=[], help="Independent AI session CSV")
    t.add_argument("--calibrate", action="store_true", help="Evaluate a constant speed offset on held-out sessions")
    pace = add("qualifying")
    for flag in ("--baseline-run", "--candidate-run"):
        pace.add_argument(flag, nargs=2, action="append", type=Path, required=True, metavar=("CAPTURE", "CONTEXT"))
    pace.add_argument("--track", required=True, help="Track ID in all capture declarations")
    pace.add_argument("--length-m", type=float, required=True)
    pace.add_argument("--class", dest="category", required=True, help="See qualifying_classes in games")
    pace.add_argument("--finish-plane", type=Path)
    pace.add_argument("--segments", type=Path, help="Optional common corner sections receipt")
    pace.add_argument("--predicted-gain", type=float, help="Estimated gain in seconds")
    return cli


def summary(data):
    small = {
        k: v
        for k, v in data.items()
        if k
        not in (
            "events",
            "plot",
            "brake_points",
            "fuel_plan",
            "resource_changes",
            "vehicles",
            "profiles",
            "points_m",
            "stations_m",
            "original_m",
            "candidate_m",
            "samples_m",
            "measured_mps",
            "predicted_mps",
            "traces",
            "evidence",
        )
    }
    if "trajectory" in data:
        line = data["trajectory"]
        small["trajectory"] = {
            k: line[k]
            for k in (
                "status",
                "reason",
                "applied",
                "solver",
                "selected",
                "laps",
                "gate_validation",
                "archive_readback",
                "after",
            )
            if k in line
        }
    if "pit_clearance" in data:
        pit = data["pit_clearance"]
        small["pit_clearance"] = {
            k: pit[k]
            for k in ("status", "reason", "checks", "vehicles", "curvature", "junction_comparison", "diagnosis")
            if k in pit
        }
        if "axis" in pit:
            axis = pit["axis"]
            small["pit_clearance"].update(
                stations=axis["samples"],
                failing=axis["axis_faults"]["count"],
                interior_failing=axis["axis_faults"]["central"],
                wall=axis["body"]["wall_bad"],
                wheel=axis["body"]["wheel_bad"],
                trackspace=axis["trackspace_bad"],
                pit_centre=axis["pit_centre_bad"],
            )
    if data.get("schema") == "installed-references/1":
        small = {
            k: data[k]
            for k in ("status", "checks", "planned", "transfer_complete", "driving", "promotion", "elapsed_s")
            if k in data
        }
        small["layouts"] = {k: v["status"] for k, v in data["circuits"].items()}
    if data.get("schema") in ("physics-experiment/1", "physics-comparison/1"):
        small["cases"] = {}
        for case, values in data["cases"].items():
            record = {k: values[k] for k in ("status", "delta_s", "physical_status", "reasons") if k in values}
            if "analytical" in values:
                record.update(
                    lap_s=values["metrics"]["lap_s"],
                    physical_error_mps=values["analytical"].get("physical_error_mps"),
                    force_excess_n=values["metrics"]["lateral_demand_excess_n"],
                )
            elif "physical_error_mps" in values["metrics"]:
                record.update(physical_error_change_mps=values["metrics"]["physical_error_mps"]["delta"])
            small["cases"][case] = record
    if "evidence" in data:
        info = data["evidence"]
        small["evidence"] = {
            k: info[k]
            for k in (
                "status",
                "reasons",
                "gain_s",
                "paired_drivers",
                "repeat_spread_s",
                "faster_drivers",
                "slower_drivers",
                "paired_sign_p",
            )
            if k in info
        }
    if "solver" in data and "candidate_m" in data:
        for key in (
            "metrics",
            "gate_ids",
            "offsets_m",
            "candidate_normals",
            "surface_up",
            "corridor_m",
            "speed_mps",
            "curvature_inv_m",
            "source_hashes",
        ):
            small.pop(key, None)
    if "profiles" in data:
        small["laps_s"] = {k: round(v["lap_s"], 4) for k, v in data["profiles"].items()}
    if "vehicles" in data:
        small["laps_s"] = {k: round(v["lap_s"], 4) for k, v in data["vehicles"].items() if "lap_s" in v}
    if "fuel_plan" in data:
        plan = data["fuel_plan"]
        small["fuel_plan"] = {k: plan[k] for k in ("kg_per_km", "database_generated", "reason") if k in plan}
    if "candidate_m" in data:
        small["candidate_points"] = len(data["candidate_m"])
    if "run_log" in data:
        small["run_log"] = {k: v for k, v in data["run_log"].items() if k != "timeline"}
    return small


def main(argv=None):
    class UsageError(ValueError):
        pass

    class CommandParser(argparse.ArgumentParser):
        def error(self, message):
            raise UsageError(message)

    try:
        args = parser(CommandParser).parse_args(argv)
    except UsageError as exc:
        problem = dict(status="Failed", error_type="UsageError", error=str(exc)[:300])
        print(json.dumps(run_log.attach(problem, stage="setup")), file=sys.stderr)
        return 2
    if args.command == "gui":
        from .gui import main as gui_main

        gui_main(args.package)
        return 0
    log = JobLog(stream=sys.stderr if args.progress else None, signal=args.cancel_file)
    meta = dict(
        generator=__version__, revision=revision(), core=CORE_VERSION, api=API_VERSION, operation=args.command,
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    checked = False
    result = None
    log_attempted = False
    try:
        if args.command == "apply":
            log.check()
            log.stage = "game"
            _apply_paths(args)
        log.stage = "paths"
        if args.log and args.log.suffix.lower() not in (".log", ".txt"):
            raise ValueError("Choose .txt or .log for the run log")
        preflight(args)
        checked = True
        log(0, 0, "Starting " + args.command, stage=run_log.DEFAULTS.get(args.command, "analysis"))
        result = execute(args, progress=log)
        log(1, 1, "Complete")
        data = dict(result, **meta, elapsed_s=log.elapsed, events=log.events)
        run_log.attach(data)
        log.stage = "report"
        raw = write_report(args.out, data)
        if args.log:
            log_attempted = True
            run_log.write_log(args.log, data)
        if args.diagnostics:
            diagnostic(args.diagnostics, data)
        print(json.dumps(summary(data), indent=2) if args.human else raw)
        if args.command in ("trajectory", "pit-audit", "export", "apply") and data.get("status") == "Rejected":
            return 3
        return 1 if data.get("status") == "Failed" else 0
    except (Exception, KeyboardInterrupt) as exc:
        cancelled = isinstance(exc, (Cancelled, KeyboardInterrupt))
        data = dict(
            meta,
            status="Cancelled" if cancelled else "Failed",
            error_type=type(exc).__name__,
            error=str(exc)[:300] or "Interrupted",
            elapsed_s=log.elapsed,
            events=log.events,
        )
        if log.publishing:
            data["publication_started"] = True
        if isinstance(exc, OSError):
            data.update(errno=exc.errno, winerror=getattr(exc, "winerror", None))
        partial = result if isinstance(result, dict) else log.partial
        if isinstance(result, dict) and "export" in result:
            data["export"] = result["export"]
            if args.command == "apply":
                data["zip_verified"] = run_log.applied(result)
        for key in ("track", "warnings", "missing", "build", "pit_clearance", "race_distance"):
            if key in partial:
                data[key] = partial[key]
        run_log.attach(data, stage=log.stage)
        if checked and args.log and not cancelled and not log_attempted:
            try:
                run_log.write_log(args.log, data)
            except (OSError, ValueError):
                data["log_error"] = "Could not create the local run log"
        if checked and args.diagnostics and not cancelled:
            try:
                diagnostic(args.diagnostics, data)
            except (OSError, ValueError):
                data["diagnostic_error"] = "Could not create a new archive"
        print(json.dumps(data), file=sys.stderr)
        return 130 if cancelled else 2
