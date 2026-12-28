"""Offline command-line interface. stdout is JSON unless --human is selected."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from . import __version__, API_VERSION, CORE_VERSION
from .api import adapter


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
    if not (root/".git").is_dir():
        return None
    try:
        changes = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "src"],
                                          stderr=subprocess.DEVNULL, timeout=3)
        if changes:
            return None
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, timeout=3, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def load(path):
    if path.stat().st_size > 64 << 20:
        raise ValueError("Report exceeds 64 MiB")
    return json.loads(path.read_bytes())


def execute(args):
    from . import benchmarks
    op = args.command
    if op == "benchmark":
        return benchmarks.benchmark()
    if op == "compare":
        return benchmarks.compare(load(args.before), load(args.after))
    if op == "telemetry":
        return benchmarks.telemetry(args.csv, load(args.report), args.car)
    game = adapter("f1_25")
    if op == "games":
        return dict(games=[dict(game=game.game, adapter=game.version, status="experimental")])
    if op == "trajectory":
        from .games.f1_25.trajectory import trajectory
        return trajectory(args.package, args.game, backend=args.backend, fuel_kg=args.fuel,
                          max_cpu_time_s=args.ipopt_seconds, mesh=args.mesh, refine_downforce=args.refine_wing,
                          transfer=args.transfer)
    if op == "export":
        from .swofty_export import export
        if args.destination is not None and args.destination.suffix.lower() != ".zip":
            raise ValueError("Choose a new ZIP output filename")
        return export(args.package, args.game, args.destination, repair_pit=args.repair_pit,
                      align_controllers=args.align_controllers, repair_zones=args.repair_zones)
    if op in ("generate", "strategy"):
        from .games.f1_25.native import generate
        return generate(args.package, args.game, classes=args.classes, team=args.team,
                        pit_limit_mps=args.pit_limit_mps, wing=args.wing,
                        pressure=args.pressure, output=args.directory, strategy=args.strategy,
                        mode=args.mode or ("measured" if args.strategy else "geometry"),
                        complete_roster=args.complete_roster)
    if op == "detect":
        return asdict(game.detect(args.game))
    from .swofty import inspect
    from .games.f1_25.analysis import candidate, main_grid, profiles
    start = time.perf_counter()
    package = inspect(args.package)
    result = package.summary()
    result["timing_s"] = dict(inspect=time.perf_counter()-start)
    if op == "inspect":
        return result
    if op == "validate":
        grid = main_grid(package)
        result.update(length_m=grid["length_m"], status="Passed" if not result["missing"] else "Failed",
                      scope="ZIP metadata, ERP index, selected BXML checksums, resource presence and main route only")
        return result
    if op == "optimize":
        result.update(candidate(package))
        return result
    build = game.detect(args.game)
    build.require("profiles")
    start = time.perf_counter()
    fleet = game.fleet(args.game, args.classes or build.classes)
    result["timing_s"]["vehicles"] = time.perf_counter()-start
    start = time.perf_counter()
    result.update(profiles(package, fleet, fuel_kg=args.fuel, grip=args.grip, wing=args.wing,
                           pressure=args.pressure, team=args.team, qualifying=args.qualifying, pit_speeds=args.pit))
    result["timing_s"]["solve"] = time.perf_counter()-start
    result["build"] = asdict(build)
    result["cache_key"] = build.cache_key(
        {"package": result["package_sha256"], **{k: row["vtf_sha256"] for k, row in result["profiles"].items()}},
        result["settings"])
    return result


def parser():
    cli = argparse.ArgumentParser(prog="f1-ai")
    cli.add_argument("--version", action="version", version=__version__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, help="Create a new JSON file")
    common.add_argument("--human", action="store_true", help="Print a concise summary")
    common.add_argument("--diagnostics", type=Path, help="Create a redacted diagnostic ZIP")
    commands = cli.add_subparsers(dest="command", required=True)

    def add(name):
        return commands.add_parser(name, parents=[common])

    add("games")
    add("benchmark")
    add("detect").add_argument("game", type=Path)
    for name in ("inspect", "validate", "optimize", "profiles"):
        cmd = add(name)
        cmd.add_argument("package", type=Path)
    cmd.add_argument("--game", type=Path, required=True)
    cmd.add_argument("--class", dest="classes", action="append", help="Repeat to select more classes")
    cmd.add_argument("--team")
    cmd.add_argument("--wing")
    cmd.add_argument("--pressure", type=float)
    cmd.add_argument("--fuel", type=float, default=0.)
    cmd.add_argument("--grip", type=float, default=1.)
    cmd.add_argument("--pit", type=float, nargs=3, metavar=("CAP", "ENTRY", "EXIT"), help="Pit sensitivity in m/s")
    cmd.add_argument("--qualifying", action="store_true", help="Constrain ERS work on a flying lap")
    study = add("trajectory")
    study.add_argument("package", type=Path)
    study.add_argument("--game", type=Path, required=True)
    study.add_argument("--backend", choices=("auto", "fallback", "casadi"), default="auto")
    study.add_argument("--fuel", type=float, default=40., help="Fuel mass in kg, within each car's tank")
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
            gen.add_argument("--strategy", action="store_true", help="Calculate fuel, tyres and ERS with measured VP")
        else:
            gen.set_defaults(strategy=True)
    export = add("export")
    export.add_argument("package", type=Path)
    export.add_argument("--game", type=Path, required=True)
    target = export.add_mutually_exclusive_group(required=True)
    target.add_argument("--destination", type=Path, help="New ZIP filename")
    target.add_argument("--verify-only", action="store_true", help="Build and verify in RAM without writing a package (2 GiB limit)")
    export.add_argument("--repair-pit", action="store_true", help="Allow relinking an invalid junction and adding a missing yield zone")
    export.add_argument("--repair-zones", action="store_true", help="Allow small Main boundary shifts and missing pit-entry brake markers, then recheck all VP rows")
    export.add_argument("--align-controllers", action="store_true", help="Use matching controllers from the local game if needed")
    compare = add("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    t = add("telemetry")
    t.add_argument("csv", type=Path)
    t.add_argument("report", type=Path)
    t.add_argument("--car", required=True)
    return cli


def summary(data):
    small = {k: v for k, v in data.items() if k not in
             ("fuel_plan", "resource_changes", "vehicles", "profiles", "points_m", "stations_m", "original_m", "candidate_m")}
    if "solver" in data and "candidate_m" in data:
        for key in ("metrics", "gate_ids", "offsets_m", "candidate_normals", "surface_up", "corridor_m",
                    "speed_mps", "curvature_inv_m", "source_hashes"):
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
    return small


def diagnostic(path, data):
    # Positive list only. No raw exception messages, input filenames, IDs or arrays.
    fields = ("generator", "api", "core", "revision", "elapsed_s", "operation", "error_type")
    info = {k: data[k] for k in fields if k in data}
    if "profiles" in data:
        info.update(profile_count=len(data["profiles"]),
                    max_residual_mps=max(p["residual_mps"] for p in data["profiles"].values()),
                    build=data["build"]["build"])
    if "vehicles" in data:
        info.update(vehicle_count=len(data["vehicles"]), mode=data["settings"]["mode"],
                    build=data["build"]["build"])
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        z.writestr("diagnostic.json", json.dumps(info, indent=2, allow_nan=False))


def main(argv=None):
    args = parser().parse_args(argv)
    start = time.perf_counter()
    meta = dict(generator=__version__, revision=revision(), core=CORE_VERSION, api=API_VERSION,
                operation=args.command)
    try:
        data = dict(execute(args), **meta, elapsed_s=time.perf_counter()-start)
        raw = json.dumps(data, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as out:
                out.write(raw)
        if args.diagnostics:
            diagnostic(args.diagnostics, data)
        print(json.dumps(summary(data), indent=2) if args.human else raw)
        if args.command == "trajectory" and data.get("status") == "Rejected":
            return 3
        return 1 if data.get("status") == "Failed" else 0
    except Exception as exc:
        data = dict(meta, status="Failed", error_type=type(exc).__name__, error=str(exc)[:300])
        if args.diagnostics:
            try:
                diagnostic(args.diagnostics, data)
            except OSError:
                data["diagnostic_error"] = "Could not create a new archive"
        print(json.dumps(data), file=sys.stderr)
        return 2
