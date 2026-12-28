"""F1 25 native brake and VP synthesis on a checked, existing package layout."""
from dataclasses import asdict
import hashlib
import json
import re
import time
import numpy as np
import xml.etree.ElementTree as ET

from . import bxml, dynamics as vd, pit, synthesis as model, vp_times as vp
from .analysis import route
from .ers_binding import for_manifest
from .formats import parse_bxml
from ...api import adapter
from ...files import output_tree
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
    if (len(parts) != 3 or not all(re.fullmatch(r"[a-z0-9_]{1,72}", p) for p in parts[:2])
            or parts[2] != parts[1] + "." + SUFFIX[kind]):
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
    marker, = [m for m in package.roots["TM"].iter("MarkupElement")
               if m.get("Name") == "pit_limiter_on" and m.get("SplineName") == "pit_1"]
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
    blocks = vp.decode(raw)
    if roster(blocks) != roster(source):
        raise ValueError("VP row identities, order or sizes changed")
    samples, length = vp.resample(pit_points, False)
    times = np.stack([clock for _, clock in blocks[1][2]])
    if times.shape[1] != len(samples):
        raise ValueError("VP block 1 does not match pit_1")
    intervals, _, _ = vp.pit_cap_grid(length, len(samples), limiter)
    speeds, _ = vp.check_pit_intervals(times, intervals, cap)
    return dict(max_limited_mps=float(speeds.max()), limiter_intervals=int(intervals.sum()),
                rows_per_block=len(times), samples=[len(r[2][0][1]) for r in blocks])


def synthesize(inputs, car, geometry, grids, *, cap, wing, pressure, options=None):
    """Return checked byte fragments and a compact report without mutating input data."""
    ais, lines, points, limiter = geometry
    brake_data = inputs["AIBrakeSettings"]["data"]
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
    schema = parse_bxml(brake_data[0])
    ids = {k for k, _ in lines}
    check_brakes(schema, ids)
    shared = dict(downforce_level=wing, barometric_pressure=pressure, pit_speed_limit_mps=cap)
    control = dict(options or {})
    aiac = control.pop("aiac_source", None)
    root, brakes = model.synthesize_brakelinesettings(
        ais, lines, car, main_grid=grids[0], schema_root=schema, **shared, **control)
    check_brakes(root, ids, cap)
    fragments = bxml.checked_fragments(root, brake_data)
    widths = tuple(len(b[2][0][1]) for b in source)
    result, report = model.synthesize_vp_times(
        ais, points, car, pit_limiter_arc_frac=limiter, route_grids=grids, roster_blocks=source,
        expected_counts=widths, aiac_source=aiac, **shared, **control)
    binary = vp.encode(result)
    checks = check_vp(binary, source, points, limiter, cap)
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
                       loaded_turns=brakes["loaded_turn_rows"])


def generate(path, game, *, classes=None, team=None, pit_limit_mps, wing="medium", pressure=1.,
             output=None, progress=None):
    """Calculate profiles with the fixed-geometry regression setup, without installing anything."""
    start = time.perf_counter()
    if (not np.isfinite(pit_limit_mps) or not 0 < pit_limit_mps <= 100
            or not .5 <= pressure <= 1.2 or wing not in vd.DOWNFORCE_LEVELS):
        raise ValueError("Provide valid pressure, wing and positive pit limit in m/s")
    target = adapter("f1_25")
    build = target.detect(game)
    build.require("native_brakes")
    build.require("native_vp")
    if team is not None and not re.fullmatch(r"[a-z0-9_]{1,72}", team):
        raise ValueError("Choose one native team ID")
    classes = tuple(classes or build.classes)
    if not classes or not set(classes) <= set(build.classes) or len(classes) != len(set(classes)):
        raise ValueError("Unavailable or repeated vehicle class")
    groups = {c+"_vehicle_package" for c in classes}

    def select(rid, kind, track):
        if kind not in SUFFIX:
            return False
        group, car = identity(rid, kind, track).split("/")
        return group in groups and (not team or car == team)

    package = inspect(path, include=select)
    code = package.manifest["track_code"]
    inputs = {}
    for rid, record in package.records.items():
        kind = record["type"]
        if kind in SUFFIX:
            key = identity(rid, kind, code)
            inputs.setdefault(key, {})[kind] = record
    if not inputs or len(inputs) > 100 or any(set(row) != set(SUFFIX) for row in inputs.values()):
        raise ValueError("Provide both VPTimes and AIBrakeSettings per selected native vehicle")
    if (not team or len(classes) == 1) and {k.split("/")[0] for k in inputs} != groups:
        raise ValueError("Missing selected class in package")
    geometry = layout(package)
    grids = model.vp_route_grids(geometry[0], geometry[2])
    parsed = time.perf_counter()
    fleet = target.fleet(game, classes)
    bound = vd.peloton_for_track(fleet, code, for_manifest(package.manifest))
    cars = {group+"/"+car.car: car for group, group_cars in bound.items() for car in group_cars}
    sources = {group+"/"+car.car: car.vtf_binary_sha256 for group, rows in fleet.items() for car in rows}
    if not inputs.keys() <= cars.keys():
        raise ValueError("No matching VTF for one or more requested teams")
    ready = time.perf_counter()
    settings = dict(mode="geometry", wing=wing, pressure=pressure, pit_limit_mps=pit_limit_mps)
    report = dict(package.summary(), build=asdict(build), settings=settings, vehicles={},
                  status="Passed", warnings=[
                      "Fixed lane and supplied pit limit. TRN, COPD, AIAC and active aero zones excluded.",
                      "Separate native fragments only. No package installation or race certification."])
    with output_tree(output) as directory:
        for i, key in enumerate(sorted(inputs)):
            car = cars[key]
            if progress:
                progress(i, len(inputs), key)
            then = time.perf_counter()
            artifacts, row = synthesize(inputs[key], car, geometry, grids, cap=pit_limit_mps,
                                        wing=wing, pressure=pressure)
            row.update(vtf_sha256=sources[key], seconds=time.perf_counter()-then)
            report["vehicles"][key] = row
            if directory is not None:
                folder = directory / key
                folder.mkdir(parents=True)
                for suffix, data in artifacts.items():
                    dest = folder / (car.car+"."+suffix)
                    with dest.open("xb") as file:
                        file.write(data)
                    if digest(dest.read_bytes()) != row["artifacts"][suffix]:
                        raise ValueError("Native artifact readback failed")
        report["timing_s"] = dict(inputs=parsed-start, fleet=ready-parsed, solve=time.perf_counter()-ready)
        report["cache_key"] = build.cache_key({"package": package.input_sha256,
                                                **{k: sources[k] for k in inputs}}, settings)
        if directory is not None:
            (directory/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    return report
