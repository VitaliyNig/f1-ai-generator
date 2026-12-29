"""Resolve measured inputs from a track, its scoped operations and the same game build."""
from dataclasses import dataclass
import hashlib

import numpy as np

from . import dynamics as vd, gamedb_read, pit_limits, pkg, synthesis, tyre_conditions
from .formats import parse_bxml, read_erp_selected
from .terrain import TrnRoadSource

SC = "f1_safetycar_package"
CONTROL = {"AICornering": ("copd", "AICO"), "AIAcceleration": ("acpd", "AIAC")}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _track_setting(package, database, field):
    m = package.manifest
    code = m["track_code"]
    activation = m["activation"]
    ops = [r for r in package.operations if r.get("field") == field and
           r.get("select") == f"tracks.Track[_metadata_={code}]"]
    values = [r["value"] for r in activation.get("track_overrides", []) if r["path"] == field]
    if ops:
        if len(ops) != 1 or ops[0].get("op") != "set" or "value_from" in ops[0]:
            raise ValueError(f"Ambiguous track operation for {field}")
        return ops[0]["value"], "database operation"
    if values:
        if len(set(map(str, values))) != 1:
            raise ValueError(f"Conflicting track overrides for {field}")
        return values[-1], "track override"
    label = activation["copy_from_track"]
    source = database.find("tracks", "Track", label)
    value = database.get(source+"."+field) if source else None
    if value is None:
        raise ValueError(f"Missing inherited value for {field}")
    return value, "native clone source"


def _maintrack(package):
    spline, = (s for s in package.roots["TrackSpace"].iter("TrackSpaceSpline")
               if s.get("name") == "maintrack")
    points = np.array([[float(x) for x in k.get("position").split(",")] for k in spline.iter("Knot")])
    if len(points) < 3 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid maintrack knot geometry")
    if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > 50000:
        raise ValueError("Oversized maintrack")
    return points


def _control_doc(record, car, name):
    blob, = record["data"]
    doc = pkg.read_bytes(blob)
    root = doc.get(CONTROL[name][1])
    if not root or root.get("vehicle") != "stri "+car.car:
        raise ValueError(f"{name} has a different vehicle identity")
    return doc, root["variation"], _sha(blob)


def _controllers(inputs, car, wing):
    """Use a controller for the same car and wing. Never relabel a template."""
    found = {}
    evidence = {}
    for kind in CONTROL:
        if kind in inputs:
            doc, variant, signature = _control_doc(inputs[kind], car, kind)
            if variant == "stri "+wing:
                found[kind] = doc
                evidence[kind] = dict(source="package", sha256=signature)
    if len(found) != len(CONTROL):
        reference = vd.CANONICAL_REFERENCE_TRACKS_BY_LEVEL[wing]
        folder = car.asset_root/"environment_package"/"tracks"/reference/"ai"/car.package/car.car
        archive = folder / (car.car+".erp")
        if not archive.is_file():
            raise ValueError(f"Missing {wing} controllers for {car.package}/{car.car}")
        prefix = f"eaid://environment_package/tracks/{reference}/ai/{car.package}/{car.car}/{car.car}."
        native = read_erp_selected(archive, lambda r, k: k in CONTROL and r == prefix+CONTROL[k][0])
        for kind, (suffix, _) in CONTROL.items():
            if kind not in found:
                if prefix+suffix not in native:
                    raise ValueError(f"Missing native {kind} for {car.car}")
                doc, variant, signature = _control_doc(native[prefix+suffix], car, kind)
                if variant != "stri "+wing:
                    raise ValueError(f"Unexpected {kind} wing for {car.car}")
                found[kind] = doc
                evidence[kind] = dict(source="installed matching wing", sha256=signature)
    if not synthesis._matching_curves(found["AICornering"], car, wing):
        raise ValueError("No compatible cornering controller samples")
    return found, evidence


def _report(grid):
    summary = vd.surface_grid_summary(grid)
    if summary["source"] != "trn" or summary["valid_stations"] != summary["total_stations"]:
        raise ValueError("Incomplete measured surface. Use geometry mode for a partial analysis.")
    return summary


@dataclass
class Conditions:
    groups: dict
    wing: str
    pressure: float
    grids: tuple
    controls: dict
    report: dict
    planned: object
    database: object
    terrain: object

    def for_vehicle(self, inputs, car):
        incoming = pit_limits.incoming_limit(parse_bxml(inputs["AIBrakeSettings"]["data"][0]))
        authority = self.groups[car.package]
        cap = pit_limits.effective_mps(authority, incoming["cap_mps"])
        note = dict(incoming_pit_mps=incoming["cap_mps"], pit_authority=authority["status"])
        if car.package == SC:
            note["model"] = "approximate safety car"
            note["pit_authority"] = "F1 2025 proxy"
            return cap, dict(self.controls), note
        tables, note["controllers"] = _controllers(inputs, car, self.wing)
        controls = dict(self.controls, copd_doc=tables["AICornering"], aiac_source=tables["AIAcceleration"])
        return cap, controls, note


def track_database(game):
    root = vd.game_asset_root(game)
    dbfile = root.parent/"game_package/gamedatabases/gamedatabases.2025.bin"
    raw = dbfile.read_bytes()
    signature = _sha(raw)
    db = gamedb_read.Database(raw)
    return root, db, signature


def road_data(package):
    trn, = (r for r in package.records.values() if r["type"] == "TRN~")
    if not trn["id"].endswith("?context=physics_terrain"):
        raise ValueError("Expected the physics collision resource")
    blob, = trn["data"]
    road = TrnRoadSource.from_trn_bytes(blob)
    if road is None:
        raise ValueError("Missing supported collision tiles in physics TRN")
    return road, blob


def prepare(package, game, geometry, groups, fleet, *, wing=None, pressure=None):
    """Project the package onto the installed database in memory without installation."""
    root, db, signature = track_database(game)
    m = package.manifest
    ops = {"ops": list(package.operations)}
    planned = gamedb_read.planned_trackdata(db, m, ops)
    limits = {}
    compounds = {}
    for group in sorted(groups):
        requested = "f1_2025_vehicle_package" if group == SC else group
        limits[group] = pit_limits.pit_cap_authority(planned, m, ops, requested, database_sha256=signature)
        source = tyre_conditions.compound_path(root, requested)
        if source is not None and source.is_file():
            with source.open("rb") as stream:
                compounds[group] = hashlib.file_digest(stream, "sha256").hexdigest()
    configured, wing_source = _track_setting(package, db, "downForceLevel")
    barometric, pressure_source = _track_setting(package, db, "barometricReferencePressure")
    actual_wing, actual_pressure = str(configured), float(barometric)
    if configured not in vd.DOWNFORCE_LEVELS or not .5 <= actual_pressure <= 1.2:
        raise ValueError("Invalid track settings")
    if pressure is None:
        pressure = actual_pressure
    else:
        pressure_source = "user"
    if not .5 <= pressure <= 1.2:
        raise ValueError("Pressure ratio outside supported range")
    if wing not in (*vd.DOWNFORCE_LEVELS, None, "auto"):
        raise ValueError("Invalid wing level")
    road, blob = road_data(package)
    grids = synthesis.vp_route_grids(geometry[0], geometry[2], road)
    surfaces = {"main": _report(grids[0]), "pit_1": _report(grids[1])}
    controls = dict(xmode_source=package.roots["TM"], maintrack_spline_pts=_maintrack(package))
    selection = None
    if wing == "auto":
        selection = vd.optimize_track_downforce(
            grids[0], fleet, xmode_map=controls["xmode_source"],
            maintrack_spline_pts=controls["maintrack_spline_pts"], barometric_pressure=pressure)
        wing = selection["optimal_level"]
        wing_source = "minimum predicted fleet race time"
    elif wing is None:
        wing = actual_wing
    else:
        wing_source = "user"
    report = dict(terrain=dict(sha256=_sha(blob), objects=road.entry_count, faces=road.face_count,
                               **surfaces), database_sha256=signature, tyre_inputs=compounds,
                  wing_source=wing_source, configured_wing=actual_wing, pressure_source=pressure_source,
                  configured_pressure=actual_pressure, pit_limits=limits, downforce=selection)
    return Conditions(limits, wing, pressure, grids, controls, report, planned, db, road)
