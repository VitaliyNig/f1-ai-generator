"""Read the registered F1 25 layouts locally. No archives are extracted or installed."""

from __future__ import annotations

from dataclasses import dataclass
import re
from types import SimpleNamespace

import numpy as np

from . import conditions, dynamics, formats, native, pit_limits, synthesis, tyre_conditions, sha

TRACKS = tuple(
    """
abu_dhabi austria austria_reverse bahrain baku brazil
catalunya hungaroring imola jeddah las_vegas losail
madrid melbourne mexico miami monaco montreal
monza shanghai silverstone silverstone_reverse singapore spa_francorchamps
suzuka texas zandvoort zandvoort_reverse
""".split()
)
DEFAULT_TRACKS = (
    "monza",
    "monaco",
    "suzuka",
    "spa_francorchamps",
    "zandvoort",
    "bahrain",
    "silverstone",
    "singapore",
)
FOCUS = ("ferrari", "redbull", "f2_car")
COMMON = frozenset(("TrackSpace", "AISplineData", "TM", "TRN~"))
VEHICLE = frozenset((*native.TYPES, *conditions.CONTROL, "VPTimes", "AIBrakeSettings"))


def cohort(fleet, all_teams):
    roster, selection = dynamics._race_roster(fleet, use_provided_roster=False)
    if not all(meta["stock_complete"] for meta in selection.values()):
        raise ValueError("This protocol requires the complete stock race roster")
    cars = {c.package + "/" + c.car: c for group in roster.values() for c in group if all_teams or c.car in FOCUS}
    if len(cars) != (22 if all_teams else 5):
        raise ValueError("Installed cohort does not match RFC 0003")
    return cars


def archive(root, code, *relative):
    if code not in TRACKS:
        raise ValueError("Unknown installed track")
    path = (root / "environment_package" / "tracks" / code).joinpath(*relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Reference archive outside the selected installation")
    return path


def by_type(path, wanted):
    records = formats.read_erp_selected(path, lambda _, t: t in wanted)
    result = {r["type"]: r for r in records.values()}
    if len(result) != len(records):
        raise ValueError("Ambiguous installed resource type")
    return result


def vehicle_inputs(root, code, key):
    if not re.fullmatch(r"[a-z0-9_]{1,72}/[a-z0-9_]{1,72}", key):
        raise ValueError("Invalid resource identity")
    package, team = key.split("/")
    path = archive(root, code, "ai", package, team, team + ".erp")
    inputs = by_type(path, VEHICLE)
    required = {"VPTimes", "AIBrakeSettings", *conditions.CONTROL}
    if not required <= inputs.keys() or any(native.identity(v["id"], k, code) != key for k, v in inputs.items()):
        raise ValueError("Missing or unrelated installed vehicle data")
    return inputs


def common_inputs(root, code):
    records = by_type(archive(root, code, "wep", code + "_common.erp"), COMMON)
    prefix = "eaid://environment_package/tracks/"
    # Reverse layouts name the physics terrain inside the forward venue's namespace.
    family = code.removesuffix("_reverse")
    suffix = code[len(family) :]
    terrain_name = "tex" if family == "texas" else family  # Asset stem in the 1.27 resource index.
    identities = {
        "TrackSpace": f"{code}/ai/{code}_ai_track.trackspacespline",
        "AISplineData": f"{code}/ai/{code}_ai_track.aispline",
        "TM": f"{code}/track_space_data/{code}_common.trackmarkup",
        "TRN~": f"{family}/terrain/idf/{terrain_name}_terrain{suffix}.idf?context=physics_terrain",
    }
    if set(records) != COMMON or any(r["id"] != prefix + identities[k] for k, r in records.items()):
        raise ValueError("Installed layout identity mismatch")
    roots = {k: formats.parse_bxml(r["data"][0]) for k, r in records.items() if k != "TRN~"}
    manifest = dict(track_code=code, activation=dict(copy_from_track=code))
    return SimpleNamespace(roots=roots, records=records, manifest=manifest, operations=())


def _project(xyz, grid):
    points = np.vstack((grid["points_xyz"], grid["points_xyz"][0]))
    stations = np.r_[grid["stations_m"], grid["length_m"]]
    d = np.diff(points, axis=0)
    sq = np.sum(d * d, axis=1)
    if np.any(sq <= 0):
        raise ValueError("Invalid projection segment")
    t = np.clip(np.sum((xyz - points[:-1]) * d, axis=1) / sq, 0.0, 1.0)
    errors = np.linalg.norm(xyz - (points[:-1] + t[:, None] * d), axis=1)
    j = int(np.argmin(errors))
    return float(stations[j] + t[j] * (stations[j + 1] - stations[j])), float(errors[j])


def sector_markers(tm, knots, grid):
    markers = []
    for i in range(1, 4):
        (m,) = [
            x
            for x in tm.iter("MarkupElement")
            if x.get("SplineName") == "maintrack" and x.get("Name") == "sector" + str(i)
        ]
        markers.append((float(m.get("Start")), float(m.get("End"))))
    if (
        markers[0][0] != 0
        or markers[-1][1] != 1
        or any(not 0 <= a < b <= 1 for a, b in markers)
        or any(a[1] != b[0] for a, b in zip(markers, markers[1:]))
    ):
        raise ValueError("Noncontiguous sector markers")
    # Include the closing edge on a nonduplicated closed knot sequence.
    if np.linalg.norm(knots[-1] - knots[0]) > 1.0e-6:
        knots = np.vstack((knots, knots[0]))
    cuts = []
    for _, end in markers[:-1]:
        position = end * (len(knots) - 1)
        j = int(position)
        cuts.append(_project(knots[j] + (position - j) * (knots[j + 1] - knots[j]), grid))
    if not 0 < cuts[0][0] < cuts[1][0] < grid["length_m"]:
        raise ValueError("Projected sector cuts out of order")
    return [s for s, _ in cuts], [d for _, d in cuts]


def corner_windows(ais, grid):
    (route,) = [x for x in ais.find("routes") if x.get("type") == "track"]
    links = {int(e.get("id")): int(e.get("to_gate")) for e in ais.find("links")}
    order = range(int(route.get("from_link")), int(route.get("to_link")) + 1)
    gates = dict(zip((links[j] for j in order), grid["gate_stations_m"][:-1], strict=True))

    def marks(tag):
        block = ais.find(tag)
        result = {int(x.get("id")): int(x.get("gate_id")) for x in block}
        if len(result) != len(block):
            raise ValueError("Duplicate corner marker")
        return result

    begin, end = marks("corner_start_lines"), marks("corner_end_lines")
    entry = {i for i in begin if begin[i] in gates}
    exit_ids = {i for i in end if end[i] in gates}
    if not entry or entry != exit_ids:
        raise ValueError("Mismatched main corner markers")
    valid = {int(g.get("id")) for g in ais.find("gates")}
    if not set(begin.values()).union(end.values()) <= valid:
        raise ValueError("Unknown corner gate")
    return [(gates[begin[i]], gates[end[i]]) for i in sorted(entry)]


def coverage(grid):
    result = dynamics.surface_grid_summary(grid)
    if result["source"] != "trn" or result["error"] or result["valid_stations"] == 0:
        raise ValueError("Missing classified road data")
    missing = np.flatnonzero(~grid["bank_valid"])
    if len(missing) + result["valid_stations"] != result["total_stations"]:
        raise ValueError("Inconsistent measured road data")
    return dict(**result, missing_indices=missing.tolist())


@dataclass
class Layout:
    package: object
    geometry: tuple
    conditions: conditions.Conditions
    report: dict
    sectors: list
    corners: list


def load_layout(root, db, signature, code, groups):
    package = common_inputs(root, code)
    geometry = native.layout(package)
    road, _ = conditions.road_data(package)
    grids = synthesis.vp_route_grids(geometry[0], geometry[2], road)
    surface = {name: coverage(grid) for name, grid in zip(("main", "pit_1"), grids, strict=True)}
    full = all(not g["missing_indices"] for g in surface.values())
    if full:
        for grid in grids:
            conditions._report(grid)
    wing = conditions._track_setting(package, db, "downForceLevel")[0]
    pressure = float(conditions._track_setting(package, db, "barometricReferencePressure")[0])
    if wing not in dynamics.DOWNFORCE_LEVELS or not 0.5 <= pressure <= 1.2:
        raise ValueError("Invalid track settings")
    caps = {
        group: pit_limits.pit_cap_authority(db, package.manifest, {"ops": []}, group, database_sha256=signature)
        for group in groups
    }
    knots = conditions._maintrack(package)
    tm = package.roots["TM"]
    controls = dict(xmode_source=tm, maintrack_spline_pts=knots)
    cc = conditions.Conditions(caps, wing, pressure, grids, controls, {}, db, db, road)
    sectors, errors = sector_markers(tm, knots, grids[0])
    corners = corner_windows(geometry[0], grids[0])
    report = dict(
        surface=surface,
        panel="measured" if full else "partial",
        wing=wing,
        pressure=pressure,
        sector_cuts_m=sectors,
        projection_distance_m=errors,
        corners=len(corners),
        non_main_starts=len(geometry[0].find("corner_start_lines")) - len(corners),
        non_main_ends=len(geometry[0].find("corner_end_lines")) - len(corners),
        inputs={k: [native.digest(b) for b in r["data"]] for k, r in package.records.items()},
        limits_kph={g: x["cap_kph"] for g, x in caps.items()},
    )
    return Layout(package, geometry, cc, report, sectors, corners)


def compound_digests(root, groups):
    return {
        group: sha(path)
        for group in groups
        if (path := tyre_conditions.compound_path(root, group)) is not None and path.is_file()
    }
