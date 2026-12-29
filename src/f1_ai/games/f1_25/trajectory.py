"""Measured OCP review. A numerical optimum has no permission to change a package."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import time

import numpy as np

from ...api import adapter
from ...swofty import inspect
from . import analysis, conditions, dynamics, edge_support, line_metrics, ocp, track_surface_grid
from .ers_binding import for_manifest


def _frame(root):
    # Check topology before expanding any ranges supplied by the file.
    original, _ = analysis.route(root)
    if not 12 <= len(original) <= 4096:
        raise ValueError("Measured OCP requires 12 to 4096 main gates")
    gates = {int(g.get("id")): g for g in root.find("gates")}
    links = {int(link.get("id")): link for link in root.find("links")}
    geometry = line_metrics.read_aispline_corridor_geometry(root)
    main = set(geometry["ids"])
    covered = set()
    for pit in root.find("routes"):
        if pit.get("type") != "pit":
            continue
        first, last = int(pit.get("from_link")), int(pit.get("to_link"))
        if not 1 <= last - first + 1 <= len(links) - len(covered):
            raise ValueError("Invalid pit route length")
        previous = None
        for key in range(first, last + 1):
            if key in covered or key not in links:
                raise ValueError("Missing or repeated pit route link")
            covered.add(key)
            entry, exit_gate = int(links[key].get("from_gate")), int(links[key].get("to_gate"))
            if (
                entry not in gates
                or exit_gate not in gates
                or (previous is not None and previous != entry)
                or (key == first and entry not in main)
                or (key == last and exit_gate not in main)
            ):
                raise ValueError("Disconnected pit fork or join")
            previous = exit_gate
    for gate_id in geometry["ids"]:
        marks = [m.get("type") for m in gates[gate_id].find("waypoints")]
        if len(set(marks)) != len(marks):
            raise ValueError("Ambiguous lane markers on a main gate")
    bounds = {}
    for key in ("white_line", "racing_limit", "track_limit", "run_off"):
        values = geometry[key]
        if (
            values is None
            or not np.isfinite(values).all()
            or np.max(np.abs(values)) > 1000
            or np.any(values[:, 0] > values[:, 1])
        ):
            raise ValueError("Missing or invalid signed main gate bounds for " + key)
        bounds[key] = values
    line, normals, lanes = track_surface_grid.native_racing_frame(
        geometry["points"], geometry["normals"], geometry["racing_line"], bounds
    )
    lock = ocp.protected_fork_join_mask(root, geometry["ids"])
    return line, normals, lanes, lock, geometry["ids"]


@dataclass
class Study:
    report: dict
    root: object
    line: np.ndarray
    normals: np.ndarray
    lanes: dict
    locked: np.ndarray
    model: dict
    template: tuple = ()

    def solve(self):
        track = self.lanes["track_limit"]
        return ocp.solve_trajectory_ocp(
            self.line,
            self.normals,
            np.abs(track[:, 0]),
            np.abs(track[:, 1]),
            white_lim_lr=self.lanes["white_line"],
            racing_lim_lr=self.lanes["racing_limit"],
            track_lim_lr=track,
            runoff_lim_lr=self.lanes["run_off"],
            protected_mask=self.locked,
            native_signed=True,
            **self.model,
        )


def prepare(
    path,
    game,
    *,
    backend="auto",
    fuel_kg=40.0,
    max_cpu_time_s=None,
    mesh=None,
    refine_downforce=False,
    transfer=False,
    progress=None,
):
    if backend not in ("auto", "casadi", "fallback"):
        raise ValueError("Unknown trajectory solver")
    if backend == "casadi" and not ocp.has_casadi():
        raise ValueError("CasADi is unavailable. Install the optional solver or select fallback.")
    if mesh is not None and (type(mesh) is not int or not 32 <= mesh <= 1500):
        raise ValueError("Mesh target must be an integer from 32 to 1500")
    if max_cpu_time_s is not None and not 0 < max_cpu_time_s <= 3600:
        raise ValueError("IPOPT CPU budget must be positive and at most 3600 seconds")
    if not math.isfinite(fuel_kg) or fuel_kg < 0:
        raise ValueError("Expected a finite nonnegative fuel mass")
    if progress:
        progress(0, 4, "Checking game and native routes")
    target = adapter("f1_25")
    build = target.detect(game)
    build.require("trajectory")
    package = inspect(path, include=lambda rid, kind, track: kind == "TRN~", operations=True)
    return _bind(
        package,
        game,
        target,
        build,
        backend=backend,
        fuel_kg=fuel_kg,
        max_cpu_time_s=max_cpu_time_s,
        mesh=mesh,
        refine_downforce=refine_downforce,
        transfer=transfer,
        progress=progress,
    )


def _bind(
    package,
    game,
    target,
    build,
    *,
    backend,
    fuel_kg=40.0,
    max_cpu_time_s=None,
    mesh=None,
    refine_downforce=False,
    transfer=True,
    progress=None,
):
    """Use exactly the in-memory roots that will be consumed by native synthesis."""
    if package.summary()["missing"]:
        raise ValueError("Measured trajectory needs " + ", ".join(package.summary()["missing"]))
    root = package.roots["AISplineData"]
    line, normals, lanes, lock, ids = _frame(root)
    if progress:
        progress(1, 4, "Reading collision, vehicle data and aero zones")
    road, blob = conditions.road_data(package)
    road = edge_support.for_main(road)
    _, database, db_hash = conditions.track_database(game)
    wing, wing_source = conditions._track_setting(package, database, "downForceLevel")
    pressure, pressure_source = conditions._track_setting(package, database, "barometricReferencePressure")
    pressure = float(pressure)
    if wing not in dynamics.DOWNFORCE_LEVELS or not 0.5 <= pressure <= 1.2:
        raise ValueError("Unknown wing or pressure for measured trajectory")
    fleet = target.fleet(game, build.classes)
    bound = dynamics.peloton_for_track(fleet, package.manifest["track_code"], for_manifest(package.manifest))
    roster, coverage = dynamics._race_roster(bound, use_provided_roster=False)
    if any(not rows for rows in roster.values()):
        raise ValueError("Measured OCP requires real VTF coverage for all three classes")
    ensemble = ocp.default_representative_ensemble(bound)
    if any(fuel_kg > profile.fuel_capacity_kg for _, profile in ensemble):
        raise ValueError("Selected fuel mass exceeds a representative VTF tank")
    if any(not profile.vtf_source for _, profile in ensemble):
        raise ValueError("Missing native VTF in representative field")
    inputs = {group + "/" + car.car: car.vtf_binary_sha256 for group, rows in fleet.items() for car in rows}
    inputs.update(package=package.input_sha256, terrain=hashlib.sha256(blob).hexdigest(), database=db_hash)
    config = dict(
        backend=backend,
        fuel_kg=fuel_kg,
        wing=wing,
        pressure=pressure,
        mesh=mesh,
        ipopt_budget_s=max_cpu_time_s,
        refine_downforce=refine_downforce,
        transfer=transfer,
        model="native-gates-1",
        casadi_available=ocp.has_casadi() if backend != "fallback" else False,
    )
    model = dict(
        ensemble=ensemble,
        peloton=bound,
        wing_setup=wing,
        barometric_pressure=pressure,
        fuel_kg=fuel_kg,
        trn_source=road,
        trn_sampler=track_surface_grid.GateSurfaceSampler(road),
        xmode_source=package.roots["TM"],
        maintrack_spline_pts=conditions._maintrack(package),
        backend=backend,
        max_cpu_time_s=max_cpu_time_s,
        target_mesh_intervals=mesh,
        refine_downforce=refine_downforce,
    )
    report = dict(
        package.summary(),
        build=asdict(build),
        settings=config,
        cache_key=build.cache_key(inputs, config),
        source_hashes=inputs,
        coverage=coverage,
        pressure_source=pressure_source,
        wing_source=wing_source,
        gate_ids=ids,
        brake_points=analysis.route_view(root)["brake_points"],
        protected_gate_ids=np.asarray(ids)[lock].tolist(),
    )
    (template,) = (tuple(r["data"]) for r in package.records.values() if r["type"] == "AISplineData")
    return Study(report, root, line, normals, lanes, lock, model, template)


def _values(value):
    """Make numerical evidence portable. Preserve every failed or unknown assessment."""
    if isinstance(value, dict):
        return {str(k): _values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_values(v) for v in value]
    if isinstance(value, np.ndarray):
        return _values(value.tolist())
    if isinstance(value, np.generic):
        return _values(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite trajectory evidence")
    return value


def _check_transfer(study, root):
    proof, line, _ = _readback(study, root)
    return proof, line


def _readback(study, root):
    """Review serialized gates, including the original pit stencils and every boundary."""
    from . import bxml, formats, line_validation

    fragments = bxml.checked_fragments(root, study.template)
    decoded = formats.parse_bxml(fragments[0])
    proof = line_validation.validate_line(study.root, decoded)
    geometry = line_metrics.read_aispline_corridor_geometry(decoded)
    line = geometry["racing_points"]
    if (
        geometry["ids"] != study.report["gate_ids"]
        or line.shape != study.line.shape
        or not np.array_equal(line[study.locked], study.line[study.locked])
    ):
        raise ValueError("Gate transfer moved a protected pit stencil")
    if not np.isfinite(line).all() or proof["max_boundary_drift_m"] >= 0.001:
        raise ValueError("Invalid transferred line or changed physical boundaries")
    proof["fragment_sha256"] = [hashlib.sha256(part).hexdigest() for part in fragments]
    proof["protected_count"] = int(study.locked.sum())
    proof["readback"] = True
    return proof, line, decoded


def review(study, result, transferred=None):
    if (
        result.points_3d.shape != study.line.shape
        or result.alpha_m.shape != study.locked.shape
        or not np.isfinite(result.points_3d).all()
        or not np.isfinite(result.alpha_m).all()
        or np.any(np.abs(result.alpha_m[study.locked]) > 1e-8)
    ):
        raise ValueError("Invalid solution or displaced protected gate")
    checks = dict(result.metrics["pass_gates"])
    checks["solver_converged"] = bool(result.converged)
    checks["no_warmstart_fallback"] = not result.fell_back_to_warmstart
    checks["faster_than_input"] = result.weighted_lap_after_s < result.weighted_lap_before_s
    checks["positive_fold_factor"] = None if result.min_fold_factor is None else result.min_fold_factor > 0
    candidate = result.points_3d
    validation = None
    warnings = ["Candidate only. No package has been changed."]
    if transferred is not None:
        validation, candidate = _check_transfer(study, transferred)
        decision = result.metrics["transfer"]
        support = decision.get("support", {})
        checks["accepted_transfer"] = decision["reason"] == "accepted" and decision["applied_gates"] > 0
        checks["all_segments_supported"] = support.get("absolute_passed")
        checks["fleet"] = decision.get("race_roster", {}).get("passed")
        if not checks["all_segments_supported"]:
            warnings.append("At least one original or changed segment lacks full contact evidence.")
        if result.min_fold_factor is None:
            warnings.append("The final gate geometry differs from the solver line. Its fold factor is unverified.")
    failed = [k for k, v in checks.items() if v is not None and not v]
    unknown = [k for k, v in checks.items() if v is None]
    if unknown:
        warnings.append("Not verified: " + ", ".join(unknown))
    if failed:
        warnings.append("Candidate rejected by " + ", ".join(failed))
    if result.backend_used != "casadi" and study.report["settings"]["backend"] != "fallback":
        warnings.append("IPOPT was unavailable or did not supply the selected line. See solver status.")
    if any(not group["stock_complete"] for group in study.report["coverage"].values()):
        warnings.append("Some stock vehicles are missing. Review class coverage.")
    solver = dict(
        backend=result.backend_used,
        tier=result.solver_tier,
        status=result.solver_status,
        iterations=result.iterations,
        converged=result.converged,
        warmstart_fallback=result.fell_back_to_warmstart,
    )
    laps = dict(
        before_s=result.weighted_lap_before_s,
        after_s=result.weighted_lap_after_s,
        delta_s=result.weighted_lap_after_s - result.weighted_lap_before_s,
        min_curvature_s=result.lap_time_min_curv_qss_s,
        before_by_class_s=result.class_lap_times_before_s,
        after_by_class_s=result.class_lap_times_after_s,
    )
    return _values(
        dict(
            study.report,
            status="Rejected" if failed else ("Inconclusive" if unknown else "Review"),
            solver=solver,
            laps=laps,
            checks=checks,
            warnings=warnings,
            metrics=result.metrics,
            original_m=study.line,
            candidate_m=candidate,
            gate_validation=validation,
            offsets_m=result.alpha_m,
            candidate_normals=result.gate_normals_3d,
            surface_up=result.surface_normals_3d,
            corridor_m=np.column_stack([result.corridor.lo_alpha, result.corridor.hi_alpha]),
            speed_mps=result.speed_profile_mps,
            curvature_inv_m=result.curvature_profile_inv_m,
            suggested_wing=result.refined_downforce_level,
            applied=False,
        )
    )


def trajectory(path, game, *, progress=None, **options):
    start = time.perf_counter()
    study = prepare(path, game, progress=progress, **options)
    ready = time.perf_counter()
    if progress:
        progress(2, 4, "Solving the measured trajectory")
    if study.report["settings"]["transfer"]:
        transferred, result = ocp.solve_and_shift_aispline(study.root, optimize_pace=True, **study.model)
    else:
        transferred, result = None, study.solve()
    solved = time.perf_counter()
    if progress:
        progress(3, 4, "Reviewing track limits and lap estimates")
    data = review(study, result, transferred)
    data["timing_s"] = dict(inputs=ready - start, solve=solved - ready, review=time.perf_counter() - solved)
    if progress:
        progress(4, 4, "Trajectory review complete")
    return data
