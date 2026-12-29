"""F1 25 native brake and VP synthesis on a checked, existing package layout."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import re
import time
import numpy as np
import xml.etree.ElementTree as ET

from . import bxml, dynamics as vd, pit, synthesis as model, vp_times as vp
from .analysis import clock_view, route, route_view
from .strategy_job import Strategy, TYPES
from . import AUXILIARY, CLASSES, pit_limits
from .conditions import CONTROL, SC, prepare as prepare_conditions
from .ers_binding import for_manifest
from .formats import parse_bxml
from .layout_guards import profile_limiter
from ...api import adapter
from ...files import fresh_path, output_tree
from ...jobs import checkpoint
from ...swofty import inspect


def digest(data):
    return hashlib.sha256(data).hexdigest()


SUFFIX = {"AIBrakeSettings": "brakelinesettings", "VPTimes": "vp_times"}


def identity(rid, kind, track):
    """Match the complete resource path. Resource IDs never serve as filesystem paths."""
    prefix = f"eaid://environment_package/tracks/{track}/ai/"
    if not rid.startswith(prefix):
        raise ValueError(f"{kind} belongs to another layout")
    parts = rid[len(prefix):].split("/")
    suffix = SUFFIX[kind] if kind in SUFFIX else (CONTROL[kind][0] if kind in CONTROL else TYPES[kind][0])
    if (len(parts) != 3 or not all(re.fullmatch(r"[a-z0-9_]{1,72}", p) for p in parts[:2])
            or parts[2] != parts[1] + "." + suffix):
        raise ValueError(f"Unexpected {kind} vehicle identity")
    return "/".join(parts[:2])


def layout(package):
    """Shared 5 m geometry, one ordered brake roster and the measured pit limiter."""
    if "AISplineData" not in package.roots:
        raise ValueError("Provide the native AISplineData resource")
    ais = package.roots["AISplineData"]
    route(ais)
    lines = [(int(b.get("id")), int(b.get("gate_id"))) for b in ais.find("brake_lines")]
    ids = {k for k, _ in lines}
    gates = {int(g.get("id")) for g in ais.find("gates")}
    if (len(ids) != len(lines) or len(lines) >= 256 or 910 not in ids or
            not any(0 <= k < 900 for k in ids) or min(ids) < 0 or
            any(gate not in gates for _, gate in lines)):
        raise ValueError("Invalid or incomplete native brake markers")
    points, _, _ = pit.route(package)
    marker = profile_limiter(package.roots["TM"])
    limiter = tuple(vp.knot_to_arc_frac(points, float(marker.get(k))) for k in ("Start", "End"))
    return ais, lines, points, limiter


def check_brakes(root, ids, cap=None, *, safety_car=False):
    if root.tag != "brake_line_settings" or len(root) > 8:
        raise ValueError("Invalid native brake settings")
    for compound in ("slicks", "wets"):
        tyre, = root.findall("brake_line_tyre_sets_" + compound)
        if len(tyre) != len(ids) or {int(n.get("id")) for n in tyre} != ids:
            raise ValueError("A brake table disagrees with AISplineData IDs")
        for marker in tyre:
            if marker.tag != "brake_line":
                raise ValueError("Expected brake line")
            if int(marker.get("id")) == 910 and cap is not None:
                if (marker.get("curvature_gate") != "false" or
                        np.float32(marker.get("max_speed")) != np.float32(cap)):
                    raise ValueError("Brake 910 differs from the pit limiter")
            for family in ("braking_modifiers", "curvature_modifiers"):
                block, = marker.findall(family)
                empty = safety_car and compound == "wets"
                if not (len(block) == 0 if empty else 1 <= len(block) <= 256):
                    raise ValueError("Unexpected brake table size")
                if cap is not None and any(not np.isfinite(float(r.get("modifier"))) for r in block):
                    raise ValueError("Nonfinite brake output")


def roster(blocks):
    return [(v, h, [(key, len(t)) for key, t in rows]) for v, h, rows in blocks]


def check_vp(raw, source, pit_points, limiter, cap):
    """Check all serialized intervals that touch the limiter, including both endpoints."""
    return _check_expected(raw, roster(source), pit_points, limiter, cap)


def _check_expected(raw, expected, pit_points, limiter, cap):
    blocks = vp.decode(raw)
    if roster(blocks) != expected:
        raise ValueError("VP row identities, order or sizes changed")
    samples, length = vp.resample(pit_points, False)
    times = np.stack([clock for _, clock in blocks[1][2]])
    if times.shape[1] != len(samples):
        raise ValueError("VP block 1 does not match pit_1")
    intervals, _, _ = vp.pit_cap_grid(length, len(samples), limiter)
    speeds, _ = vp.check_pit_intervals(times, intervals, cap)
    return dict(max_limited_mps=float(speeds.max()), limiter_intervals=int(intervals.sum()),
                rows_per_block=len(times), samples=[len(r[2][0][1]) for r in blocks])


def _source_ids(ids, added_ids):
    if not added_ids <= ids.intersection(range(900, 910)):
        raise ValueError("Only additional pit entry brake IDs can be absent from an input template")
    return ids - added_ids


def synthesize(inputs, car, geometry, grids, *, cap, wing, pressure, options=None, added_ids=frozenset(),
               original_main=None, progress=None, vehicle=None):
    """Keep row widths except for an explicit, validated change of main geometry."""
    return _solve_vehicle(inputs, car, geometry, grids, cap=cap, wing=wing, pressure=pressure,
                          options=options, added_ids=added_ids, installed_reference=False, original_main=original_main,
                          progress=progress, vehicle=vehicle)


def _solve_vehicle(inputs, car, geometry, grids, *, cap, wing, pressure, options, added_ids, installed_reference,
                   original_main=None, progress=None, vehicle=None):
    """The offline installed-data benchmark independently constructs its full pit_1 axis."""
    ais, lines, points, limiter = geometry
    brake_data = inputs["AIBrakeSettings"]["data"]
    checkpoint(progress, "vp", vehicle=vehicle)
    raw_vp, = inputs["VPTimes"]["data"]
    source = vp.decode(raw_vp)
    if vp.encode(source) != raw_vp:
        raise ValueError("The original VP cannot round trip byte for byte")
    headers = np.asarray([h for h, _ in source[0][2]])
    # Bound batched QSS workspace before allocating per-state station arrays.
    states = np.unique(headers, axis=0).shape[0]
    if states * max(len(grids[0]["stations_m"]), len(grids[1]["stations_m"])) > 4_000_000:
        raise ValueError("VP state and station product exceeds the calculation budget")
    if (not np.isin(headers[:, 0], [0, 1]).all() or np.any(headers[:, 3] != 0)
            or not np.isin(headers[:, 4], [0, 1, 2]).all()
            or np.any((headers[:, 1] <= 0.) | (headers[:, 1] > 4.))
            or np.any((headers[:, 2] < 0.) | (headers[:, 2] > 1.))
            or np.any((headers[:, 5] < 100.) | (headers[:, 5] > 5000.))
            or np.any((headers[:, 6] <= 0.) | (headers[:, 6] > 2.))):
        raise ValueError("Unsupported native VP axes")
    checkpoint(progress, "brakes", vehicle=vehicle)
    schema = parse_bxml(brake_data[0])
    ids = {k for k, _ in lines}
    template_ids = _source_ids(ids, added_ids)
    if installed_reference:
        # Validate both sets internally first. Report mismatches against the
        # addressed roster below, even when reconstruction succeeds.
        template_ids = {int(m.get("id")) for m in schema.find("brake_line_tyre_sets_slicks")}
        if not template_ids or len(template_ids) >= 256 or min(template_ids) < 0:
            raise ValueError("Invalid reference brake marker roster")
    check_brakes(schema, template_ids)
    shared = dict(downforce_level=wing, barometric_pressure=pressure, pit_speed_limit_mps=cap)
    control = dict(options or {})
    aiac = control.pop("aiac_source", None)
    root, brakes = model.synthesize_brakelinesettings(
        ais, lines, car, main_grid=grids[0], schema_root=schema, **shared, **control)
    check_brakes(root, ids, cap)
    fragments = bxml.checked_fragments(root, brake_data)
    checkpoint(progress, "vp", vehicle=vehicle)
    widths = tuple(len(b[2][0][1]) for b in source)
    expected = roster(source)
    if original_main is not None:
        if installed_reference:
            raise ValueError("An installed reference cannot be edited")
        # A stale input width is not proof of a new axis. First resolve its own
        # geometry, then regenerate every row at 5 m on the new gate-centre line.
        model.vp_main_stations(*original_main, widths[0])
        centres, _ = vp.resample(vp.racing_line(ais), True)
        if not 2 <= len(centres) <= vp.MAX_SAMPLES:
            raise ValueError("Updated VP Main length is out of bounds")
        widths = len(centres), widths[1]
        version, resource, rows = expected[0]
        expected[0] = version, resource, [(head, widths[0]) for head, _ in rows]
    if installed_reference:
        # Some installed clocks stop before the last 5 m lookup point. The
        # comparison uses only the common prefix. Never alter a package axis.
        samples, _ = vp.resample(points, False)
        centres, _ = vp.resample(vp.racing_line(ais), True)
        physical = len(grids[0]["stations_m"])
        main_width = widths[0] if widths[0] in (len(centres), physical) else physical
        widths = main_width, len(samples)
        for i, (version, resource, rows) in enumerate(expected):
            expected[i] = (version, resource, [(head, widths[i]) for head, _ in rows])
    result, report = model.synthesize_vp_times(
        ais, points, car, pit_limiter_arc_frac=limiter, route_grids=grids, roster_blocks=source,
        expected_counts=widths, aiac_source=aiac, **shared, **control)
    binary = vp.encode(result)
    checks = _check_expected(binary, expected, points, limiter, cap)
    if original_main is not None:
        if vp.encode(vp.decode(binary)) != binary:
            raise ValueError("Updated VP failed binary round trip")
        checks["input_samples"] = [len(block[2][0][1]) for block in source]
    if installed_reference:
        checks["input_alignment"] = dict(missing_markers=sorted(ids - template_ids),
            unaddressed_markers=sorted(template_ids - ids), observed_widths=[len(b[2][0][1]) for b in source],
            main_matches=widths[0] == len(source[0][2][0][1]))
    xml = ET.tostring(root)
    files = {"brakelinesettings.xml": xml, "brakelinesettings": fragments[0], "vp_times": binary}
    if len(fragments) == 2:
        files["brakelinesettings.tsmd"] = fragments[1]
    return files, dict(**checks, vp=digest(binary), brakes_xml=digest(xml),
                       artifacts={k: digest(v) for k, v in files.items()},
                       source={kind: [digest(b) for b in item["data"]] for kind, item in inputs.items()},
                       model=report["main_model"], wing=wing, pressure=pressure, pit_limit_mps=cap,
                       brake_markers=len(ids), lap_s=report["target_lap_s"], pit_s=report["target_pit_s"],
                       change_count=sum(digest(v) != digest(inputs[kind]["data"][0])
                                        for kind, v in (("VPTimes", binary), ("AIBrakeSettings", fragments[0]))),
                       physics_states=report["unique_physical_states"], deploy=report["deploy_check"],
                       loaded_turns=brakes["loaded_turn_rows"], contact_turns=report["contact_turns"],
                       approach_stations=report["approach_stations"], vp_turns=report["loaded_turns"])


def safety_brakes(inputs, car, geometry, grids, *, cap, wing, pressure, options, added_ids=frozenset()):
    """Match the editor's approximate, brake-only safety-car contract explicitly."""
    ais, lines, _, _ = geometry
    template = inputs["AIBrakeSettings"]["data"]
    schema = parse_bxml(template[0])
    ids = {k for k, _ in lines}
    check_brakes(schema, _source_ids(ids, added_ids), safety_car=True)
    root, _ = model.synthesize_brakelinesettings(
        ais, lines, car, main_grid=grids[0], schema_root=schema, downforce_level=wing,
        barometric_pressure=pressure, pit_speed_limit_mps=cap, **options)
    check_brakes(root, ids, cap, safety_car=True)
    blobs = bxml.checked_fragments(root, template)
    files = {"brakelinesettings": blobs[0], "brakelinesettings.xml": ET.tostring(root)}
    if len(blobs) == 2:
        files["brakelinesettings.tsmd"] = blobs[1]
    return files, dict(artifacts={k: digest(v) for k, v in files.items()},
                       source={"AIBrakeSettings": [digest(x) for x in template]},
                       brake_markers=len(ids), change_count=int(blobs[0] != template[0]),
                       model="approximate safety car", wing=wing, pressure=pressure, pit_limit_mps=cap)


@dataclass
class Job:
    package: object
    build: object
    inputs: dict
    geometry: tuple
    grids: tuple
    cars: dict
    sources: dict
    settings: dict
    conditions: object
    report: dict
    strategy: object = None
    added_ids: frozenset[int] = frozenset()
    plot_data: bool = False
    original_main: tuple | None = None
    progress: object = None

    def solve(self, key, *, include_strategy=True):
        data = self.inputs[key]
        car = self.cars[key]
        cap, controls, note = self.settings["pit_limit_mps"], {}, {}
        if self.conditions is not None:
            cap, controls, note = self.conditions.for_vehicle(data, car)
        solver = safety_brakes if car.package == SC else synthesize
        axis = {"original_main": self.original_main} if self.original_main and car.package != SC else {}
        if include_strategy:
            if car.package == SC:
                checkpoint(self.progress, "brakes", vehicle=key)
            elif self.progress is not None:
                axis.update(progress=self.progress, vehicle=key)
        files, row = solver(data, car, self.geometry, self.grids, cap=cap,
                            wing=self.settings["wing"], pressure=self.settings["pressure"],
                            options=controls, added_ids=self.added_ids, **axis)
        row.update(note, vtf_sha256=self.sources.get(key))
        if self.plot_data and "vp_times" in files:
            before, after = vp.decode(data["VPTimes"]["data"][0]), vp.decode(files["vp_times"])
            count = len(after[0][2][0][1])
            axes = (model.vp_main_stations(self.geometry[0], self.grids[0], count),
                    self.grids[1]["stations_m"])
            prior = (model.vp_main_stations(*self.original_main, len(before[0][2][0][1]))
                     if self.original_main else None)
            row["clock_view"] = clock_view(before, after, axes, source_main=prior)
        if include_strategy and self.strategy is not None and car.package != SC:
            checkpoint(self.progress, "strategy", vehicle=key)
            extra, row["strategy"] = self.strategy.solve(key, files["vp_times"])
            files.update(extra)
            for kind, (suffix, _, _) in TYPES.items():
                if suffix in extra:
                    row["artifacts"][suffix] = digest(extra[suffix])
                    row["change_count"] += int(extra[suffix] != data[kind]["data"][0])
        return files, row


def original_approach(job):
    """Use the unshifted main route with the identical repaired PIT, fleet, terrain and controller binding."""
    if job.original_main is None or job.conditions is None or job.added_ids:
        raise ValueError("An original approach requires measured inputs before marker corrections")
    ais, _ = job.original_main
    package = replace(job.package, roots=dict(job.package.roots, AISplineData=ais))
    geometry = layout(package)
    grids = model.vp_route_grids(ais, geometry[2], job.conditions.terrain)
    if not np.array_equal(grids[1]["points_xyz"], job.grids[1]["points_xyz"]) or geometry[3] != job.geometry[3]:
        raise ValueError("Cannot compare pit approaches on different pit routes")
    return replace(job, package=package, geometry=geometry, grids=grids,
                   conditions=replace(job.conditions, grids=grids), plot_data=False, report={},
                   strategy=None, original_main=None)


def prepare(path, game, *, classes=None, team=None, pit_limit_mps=None, wing=None,
            pressure=None, mode="geometry", complete_roster=False, strategy=False,
            for_export=False, repair_pit=False, plot_data=False, optimize_line=False, progress=None,
            expected_source=None):
    """Bind the complete calculation to one package, build and set of hardware inputs."""
    start = time.perf_counter()
    if mode not in ("geometry", "measured"):
        raise ValueError("Unknown synthesis mode")
    measured = mode == "measured"
    if for_export and not (measured and complete_roster and strategy and wing is None and pressure is None):
        raise ValueError("Export requires the configured track setup and a full measured strategy")
    if optimize_line and not for_export:
        raise ValueError("OCP application requires the full export checks")
    if repair_pit and not for_export:
        raise ValueError("Pit repairs require the export preflight")
    if strategy and not measured:
        raise ValueError("Strategy requires measured mode and matching native templates")
    if not measured:
        wing = "medium" if wing is None else wing
        pressure = 1. if pressure is None else pressure
        if (pit_limit_mps is None or not np.isfinite(pit_limit_mps) or not 0 < pit_limit_mps <= 100
                or not .5 <= pressure <= 1.2 or wing not in vd.DOWNFORCE_LEVELS):
            raise ValueError("Geometry mode needs a positive pit limit in m/s, valid pressure and wing")
    elif pit_limit_mps is not None:
        raise ValueError("Measured mode uses each category's database limit. Omit --pit-limit-mps.")
    if complete_roster and (not measured or team or classes):
        raise ValueError("Use the complete roster in measured mode without class or team filters")
    checkpoint(progress, "game")
    target = adapter("f1_25")
    build = target.detect(game)
    build.require("native_brakes")
    build.require("native_vp")
    if measured:
        build.require("measured")
    if strategy:
        build.require("strategy")
    if team is not None and not re.fullmatch(r"[a-z0-9_]{1,72}", team):
        raise ValueError("Choose one native team ID")
    classes = tuple(classes or build.classes)
    if not classes or not set(classes) <= set(build.classes) or len(classes) != len(set(classes)):
        raise ValueError("Unavailable or repeated vehicle class")
    groups = {c+"_vehicle_package" for c in classes}
    base_groups = set(groups)
    if complete_roster:
        groups.update(c+"_vehicle_package" for c in AUXILIARY)
        groups.add(SC)

    def select(rid, kind, track):
        if optimize_line and (
            (kind == "World" and rid.lower().endswith("_common.wep"))
            or (kind == "WOInstances" and rid.lower().endswith("-dynamic_racing_line.layer"))
        ):
            return True
        if (measured and kind == "TRN~") or (for_export and kind == "TS"):
            return True
        if kind not in SUFFIX and not (measured and kind in CONTROL) and not (strategy and kind in TYPES):
            return False
        group, car = identity(rid, kind, track).split("/")
        if complete_roster and group not in groups:
            raise ValueError(f"Unknown vehicle class in complete roster: {group}")
        return group in groups and (not team or car == team) and (group != SC or kind in SUFFIX)

    checkpoint(progress, "package")
    package = inspect(path, include=select, operations=measured)
    if expected_source is not None and package.input_sha256 != expected_source.lower():
        from ...files import ChangedSource
        raise ChangedSource("The track package changed since validation. Open the source ZIP again.")
    preflight = None
    if for_export:
        from .layout_guards import validate
        build.require("export")
        checkpoint(progress, "layout")
        preflight = validate(package, repair=repair_pit)
    checkpoint(progress, "package")
    code = package.manifest["track_code"]
    inputs = {}
    for rid, record in package.records.items():
        kind = record["type"]
        if kind in SUFFIX or kind in CONTROL or (strategy and kind in TYPES):
            key = identity(rid, kind, code)
            row = inputs.setdefault(key, {})
            if kind in row:
                raise ValueError(f"Ambiguous {kind} for {key}")
            row[kind] = record
    if not inputs or len(inputs) > 100:
        raise ValueError("No matching vehicles or oversized vehicle inventory")
    for key, row in inputs.items():
        group, name = key.split("/")
        if group == SC:
            if name not in ("safety_car", "safety_car_2") or set(row) != {"AIBrakeSettings"}:
                raise ValueError("Unknown safety car resource family")
        elif not SUFFIX.keys() <= row.keys():
            raise ValueError(f"Provide both VPTimes and AIBrakeSettings for {key}")
    used = {k.split("/")[0] for k in inputs}
    if (not team or len(classes) == 1) and not base_groups <= used:
        raise ValueError("Missing selected class in package")
    line = None
    original_main = None
    if optimize_line:
        from . import line_application
        checkpoint(progress, "ocp")
        original = package.roots["AISplineData"]
        original_main = original, vd.sample_track_grid_5m(original)
        line = line_application.optimize(package, game, target, build, preflight, progress=progress)
        if progress:
            progress(0, 0, "Building grids from the verified line")
    checkpoint(progress, "surface")
    geometry = layout(package)
    parsed = time.perf_counter()
    requested = set(used)
    if wing == "auto":
        requested.update(c+"_vehicle_package" for c in CLASSES)
    selected = [c for c in (*CLASSES, *AUXILIARY) if c+"_vehicle_package" in requested]
    checkpoint(progress, "fleet")
    fleet = target.fleet(game, selected)
    bound = vd.peloton_for_track(fleet, code, for_manifest(package.manifest))
    cars = {group+"/"+car.car: car for group, group_cars in bound.items() for car in group_cars}
    sources = {group+"/"+car.car: car.vtf_binary_sha256 for group, rows in fleet.items() for car in rows}
    for key in inputs:
        if key.startswith(SC+"/"):
            cars[key] = model._synthetic_vtf_profile(*key.split("/"))
    if not inputs.keys() <= cars.keys():
        raise ValueError("No matching VTF for "+", ".join(sorted(inputs.keys()-cars.keys())))
    warnings = (["Offline export only. No installation or race certification."] if for_export else
                ["Separate native fragments only. No package installation or race certification."])
    conditions = None
    if measured:
        checkpoint(progress, "surface")
        conditions = prepare_conditions(package, game, geometry, used, bound, wing=wing, pressure=pressure)
        grids, wing, pressure = conditions.grids, conditions.wing, conditions.pressure
        if (wing != conditions.report["configured_wing"] or pressure != conditions.report["configured_pressure"]):
            warnings.append("Analysis differs from the package's configured wing or pressure.")
        if SC in used:
            warnings.append("Safety-car brake estimates use approximate profiles and the F1 2025 pit limit.")
        if any(pit_limits.uses_incoming_limit(group) for group in used):
            warnings.append("Unmapped World or Story classes retain the source brake 910 limit.")
    else:
        grids = model.vp_route_grids(geometry[0], geometry[2])
        warnings.append("Fixed lane and supplied pit limit. TRN, COPD, AIAC and active aero zones excluded.")
    settings = dict(mode=mode, wing=wing, pressure=pressure, pit_limit_mps=pit_limit_mps)
    report = dict(package.summary(), build=asdict(build), settings=settings, vehicles={},
                  status="Passed", warnings=warnings,
                  timing_s=dict(inputs=parsed-start, fleet_and_grids=time.perf_counter()-parsed))
    if preflight is not None:
        settings["repair_pit"] = repair_pit
        report.update(layout=preflight, export_supported=True)
    if conditions:
        report["conditions"] = conditions.report
    if line is not None:
        physical = dict(sources, package=package.input_sha256, terrain=conditions.report["terrain"]["sha256"],
                        database=conditions.report["database_sha256"])
        if (any(physical.get(k) != v for k, v in line["inputs"].items())
                or line["settings"]["wing"] != wing or line["settings"]["pressure"] != pressure):
            raise ValueError("Package, handling or track conditions changed after OCP")
        settings.update(optimized_line=line["geometry_sha256"], trajectory_policy=line["schema"])
        report["trajectory"] = line
        report["timing_s"]["trajectory"] = line["elapsed_s"]
        if not line["contact"]["all_supported"]:
            warnings.append("Unchanged sections retain surface warnings. Check the original track.")
        flags = [name for name, value in line["after"]["checks"].items() if not value]
        if flags:
            warnings.append("Whole-lap targets outside bounds on input and output: " + ", ".join(flags))
    checkpoint(progress, "fleet", report=report)
    job = Job(package, build, inputs, geometry, grids, cars, sources, settings, conditions, report,
              plot_data=plot_data, original_main=original_main, progress=progress)
    if strategy:
        settings.update(strategy=True, complete_roster=complete_roster)
        checkpoint(progress, "strategy", report=report)
        job.strategy = Strategy(job)
    return job


def generate(path, game, *, output=None, progress=None, **options):
    if output is not None:
        output = fresh_path(output, game=game)
    if progress:
        progress(0, 0, "Reading package and vehicle data")
    return solve_all(prepare(path, game, progress=progress, **options), output=output, progress=progress)


def solve_all(job, *, output=None, progress=None, collect=None):
    """Use one calculation and one set of checks for fragments and package export."""
    ready = time.perf_counter()
    report = job.report
    if getattr(job, "plot_data", False):
        # A coverage correction can add brake markers between two full solves.
        report["plot"] = dict(route_view(job.geometry[0], job.grids[0]),
                              length_m=float(job.grids[0]["length_m"]),
                              pit_points_m=job.grids[1]["points_xyz"].tolist(),
                              limiter_m=[float(f * job.grids[1]["length_m"]) for f in job.geometry[3]])
    with output_tree(output) as directory:
        for i, key in enumerate(sorted(job.inputs)):
            if progress:
                progress(i, len(job.inputs), key)
            then = time.perf_counter()
            artifacts, row = job.solve(key)
            row.update(seconds=time.perf_counter()-then)
            if collect is not None:
                collect(key, artifacts, row)
            report["vehicles"][key] = row
            if directory is not None:
                checkpoint(progress, "write", vehicle=key)
                folder = directory / key
                folder.mkdir(parents=True)
                for suffix, data in artifacts.items():
                    dest = folder / (job.cars[key].car+"."+suffix)
                    with dest.open("xb") as file:
                        file.write(data)
                    if digest(dest.read_bytes()) != row["artifacts"][suffix]:
                        raise ValueError("Native artifact readback failed")
        if job.strategy is not None:
            checkpoint(progress, "strategy", report=report)
            report["fuel_plan"] = job.strategy.fuel_plan()
            if report["fuel_plan"]["database_generated"] and directory is not None:
                plan = dict(ops=report["fuel_plan"]["operations"])
                (directory/"fuel_database.ops.json").write_text(json.dumps(plan, allow_nan=False, indent=2),
                                                                 encoding="utf-8")
        report["timing_s"]["solve"] = time.perf_counter()-ready
        keys = {"package": job.package.input_sha256, **job.sources}
        if job.conditions:
            keys["database"] = job.conditions.report["database_sha256"]
            keys.update(job.conditions.report["tyre_inputs"])
            for name, row in report["vehicles"].items():
                keys.update({name+"/"+k: v["sha256"] for k, v in row.get("controllers", {}).items()})
        report["cache_key"] = job.build.cache_key(keys, {**job.settings, "vehicles": sorted(job.inputs)})
        if directory is not None:
            (directory/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
        if progress:
            label = "Publishing verified fragments" if directory is not None else "Vehicle calculations complete"
            progress(len(job.inputs), len(job.inputs), label)
    return report
