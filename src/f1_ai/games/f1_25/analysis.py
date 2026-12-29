"""Read-only racing-line analysis. Native package output remains disabled."""
import numpy as np

from ...api import Circuit, optimize
from . import dynamics as vd, pit
from .ers_binding import for_manifest


def route(root):
    gates = {int(g.get("id")): g for g in root.find("gates")}
    links = {int(q.get("id")): q for q in root.find("links")}
    if len(gates) != len(root.find("gates")) or len(links) != len(root.find("links")):
        raise ValueError("Duplicate gate or link ID")
    main, = [r for r in root.find("routes") if r.get("type") == "track"]
    first, last = int(main.get("from_link")), int(main.get("to_link"))
    if not 4 <= last - first + 1 <= min(len(links), 10000):
        raise ValueError("Invalid main route length")
    edges = [links[i] for i in range(first, last+1)]
    if any(edge.get("from_gate") != edges[i-1].get("to_gate") for i, edge in enumerate(edges)):
        raise ValueError("Main route is disconnected")
    selected = [gates[int(edge.get("to_gate"))] for edge in edges]
    if len(set(selected)) != len(selected):
        raise ValueError("Repeated main gate")
    points, normals, left, right, lane = [], [], [], [], []
    for gate in selected:
        points.append([float(gate.find("position").get(c)) for c in "xyz"])
        normals.append([float(gate.find("normal").get(c)) for c in "xyz"])
        marks = {w.get("type"): float(w.get("length")) for w in gate.find("waypoints")}
        left.append(-marks["left_racing_limit"])
        right.append(marks["right_racing_limit"])
        lane.append(marks["racing_line"])
    n = np.asarray(normals)
    p = np.asarray(points)
    width = np.linalg.norm(n, axis=1)
    if (not np.isfinite(p).all() or np.max(np.abs(p)) > 1e6
            or not np.isfinite([left, right, lane]).all() or np.max(np.abs([left, right, lane])) > 1000):
        raise ValueError("Invalid gate positions or waypoints")
    if not np.all(np.isfinite(width) & (width > .95) & (width < 1.05)):
        raise ValueError("Invalid gate normals")
    racing = p + n*np.asarray(lane)[:, None]
    steps = np.linalg.norm(np.roll(racing, -1, axis=0)-racing, axis=1)
    if not np.isfinite(steps).all() or steps.sum() > 50000 or steps.min() < .01:
        raise ValueError("Invalid or oversized racing line")
    return racing, Circuit(p, n / width[:, None], width*left, width*right)


def main_grid(package):
    if "AISplineData" not in package.roots:
        raise ValueError("Missing AISplineData for racing line")
    root = package.roots["AISplineData"]
    route(root)
    return vd.sample_track_grid_5m(root)


def route_view(root, grid=None):
    """Locate native brake references on main gates, without inventing pit distances."""
    original, _ = route(root)
    links = {int(link.get("id")): link for link in root.find("links")}
    main, = [r for r in root.find("routes") if r.get("type") == "track"]
    gates = {int(links[k].get("to_gate")): i for i, k in
             enumerate(range(int(main.get("from_link")), int(main.get("to_link")) + 1))}
    markers = []
    for marker in root.findall("./brake_lines/brake_line"):
        gate = int(marker.get("gate_id"))
        idx = gates.get(gate)
        point = original[idx].tolist() if idx is not None else None
        station = float(grid["gate_stations_m"][idx]) if grid is not None and idx is not None else None
        markers.append(dict(id=int(marker.get("id")), gate=gate, position_m=point, station_m=station))
    return dict(points_m=(original if grid is None else grid["points_xyz"]).tolist(), brake_points=markers)


def clock_view(before, after, axes, *, source_main=None):
    """Use the same physical state for both clocks. Compute interval means in float64."""
    rows = before[0][2]
    choices = sorted((hd[5], i) for i, (hd, _) in enumerate(rows)
                     if hd[0] == 0 and abs(hd[1] - 1.) < .05 and abs(hd[2] - 1.) < .001
                     and hd[4] == 0 and abs(hd[6] - 1.) < .001)
    index = choices[(len(choices)-1)//2][1] if choices else 0
    header = rows[index][0]
    view = dict(index=index, header=list(header), mass_kg=float(header[5]),
                selection="dry_lower_median_mass" if choices else "first_available")
    for block, name in enumerate(("main", "pit_1")):
        old_header, old = before[block][2][index]
        new_header, new = after[block][2][index]
        axis = np.asarray(axes[block], dtype=float)
        prior = np.asarray(source_main, dtype=float) if source_main is not None and block == 0 else axis
        if old_header != header or new_header != header or len(old) != len(prior) or len(new) != len(axis):
            raise ValueError("Incompatible VP comparison")
        ds = np.diff(axis)
        if not (np.isfinite(axis).all() and (ds > 0).all() and np.isfinite(prior).all() and (np.diff(prior)>0).all()):
            raise ValueError("The VP comparison needs increasing distance")
        row = dict(stations_m=((axis[1:] + axis[:-1]) * .5).tolist())
        if prior is not axis:
            row["before_stations_m"] = ((prior[1:] + prior[:-1]) * .5).tolist()
        for label, clock in (("before", old), ("after", new)):
            dt = np.diff(np.asarray(clock, dtype=float))
            if not (np.isfinite(dt).all() and (dt > 0).all()):
                raise ValueError("The VP comparison needs increasing timestamps")
            row[label + "_mps"] = ((np.diff(prior) if label=="before" else ds) / dt).tolist()
            row[label + "_s"] = float(clock[-1])
        row["delta_s"] = row["after_s"] - row["before_s"]
        view[name] = row
    return view


def candidate(package):
    original, circuit = route(package.roots["AISplineData"])
    return dict(original_m=original.tolist(), candidate_m=optimize(circuit).tolist(),
                warnings=["Experimental corridor candidate. TRN, pit connections and wheel support unverified."])


def braking(solution):
    acceleration = solution.longitudinal_accel_mps2
    mask = acceleration < -1.
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    stops = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return [dict(start_m=float(solution.stations_m[i]), end_m=float(solution.stations_m[j+1]),
                 peak_mps2=float(-acceleration[i:j+1].min())) for i, j in zip(starts, stops)]


def profiles(package, fleet, *, fuel_kg=0., grip=1., pressure=None, wing=None,
             team=None, qualifying=False, pit_speeds=None, progress=None, model="reference/1"):
    from ...core.models import DEFAULT_LATERAL, lateral_law
    law = lateral_law(model)
    if law.key != DEFAULT_LATERAL and (qualifying or pit_speeds):
        raise ValueError("Experimental models are limited to main speed profiles without qualifying ERS or pit sensitivity")
    m = package.manifest
    grid = main_grid(package)
    params = {r["path"]: r["value"] for r in m["activation"]["track_overrides"]}
    warnings = ["Diagnostic QSS only. No TRN contact certification or active aero zones.",
                "Deceleration intervals below -1 m/s² exclude the seam and are not native brake markers."]
    if law.key != DEFAULT_LATERAL:
        warnings.append("Experimental lateral demand. No export or qualifying model has changed.")
    if pressure is None:
        if "barometricReferencePressure" not in params:
            warnings.append("Pressure unavailable. Using reference pressure ratio 1.0.")
        pressure = float(params.get("barometricReferencePressure", 1.))
    if wing is None:
        if "downForceLevel" not in params:
            warnings.append("Wing setting unavailable. Using medium.")
        wing = params.get("downForceLevel", "medium")
    if wing not in vd.DOWNFORCE_LEVELS:
        raise ValueError("Invalid wing preset")
    geometry = pit.route(package) if pit_speeds else None
    if pit_speeds:
        warnings.append("Pit speed inputs supplied by caller in m/s. Limiter checked only at 5 m stations.")
    conditions = dict(fuel_kg=fuel_kg, grip_scale=grip, barometric_pressure=pressure, initial_ers_fraction=1.)
    sources = {(group, c.car): c.vtf_binary_sha256 for group, cars in fleet.items() for c in cars}
    result = {}
    peloton = vd.peloton_for_track(fleet, m["track_code"], for_manifest(m))
    total = sum(1 for cars in peloton.values() for car in cars if not team or car.car == team)
    for group, cars in peloton.items():
        for car in cars:
            if team and car.car != team:
                continue
            if progress:
                progress(len(result), total, group + "/" + car.car)
            if fuel_kg > car.fuel_capacity_kg:
                raise ValueError("Fuel exceeds VTF capacity")
            energy = None
            if qualifying:
                setup = vd.ai_wing_setup(group, wing)
                angles = (setup.front_wing, setup.rear_wing)
                budget, sol = vd._qualifying_team_lap(grid, car, angles, None, None, conditions, return_solution=True)
                energy = budget["ers"]
            else:
                sol = vd.solve_qss_3d(grid, car, wing, grip_scale=grip, fuel_kg=fuel_kg,
                                      barometric_pressure=pressure, periodic_flying_lap=True,
                                      lateral_model=None if law.key == DEFAULT_LATERAL else law)
            if not (sol.cycle_residual_mps < 1e-5 and np.isfinite(sol.lap_time_s)
                    and np.all(sol.speed_mps > 0) and np.all(sol.normal_load_n > 0)):
                raise ValueError("Invalid QSS output or non-converged flying lap")
            pit_report = None if geometry is None else pit.solve(geometry, car, wing, fuel_kg, grip, *pit_speeds)
            result[group+"/"+car.car] = dict(pit=pit_report, lap_s=sol.lap_time_s, speed_mps=sol.speed_mps.tolist(),
                load_n=sol.normal_load_n.tolist(), braking=braking(sol), residual_mps=sol.cycle_residual_mps,
                vtf_sha256=sources[group, car.car], energy=energy)
    if not result:
        raise ValueError("No matching VTF team")
    if progress:
        progress(len(result), total, "Vehicle calculations complete")
    return dict(profiles=result, settings=dict(**conditions, lateral_model=law.key, wing=wing, qualifying=qualifying, pit_speeds=pit_speeds),
                stations_m=grid["stations_m"].tolist(), length_m=grid["length_m"],
                **route_view(package.roots["AISplineData"], grid), warnings=warnings)
