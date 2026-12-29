"""Paired diagnostics for native lookup tables and experimental flying laps."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from ...core.models import lateral_law
from ...experiments.metrics import errors, residuals, clock_error, motion, speed_traces
from . import dynamics, native, strategy_job, strategy_data, synthesis, vp_times as vp

LAWS = ("reference/1", "projected/1", "bounded/1")
SCENARIOS = (("slicks", 0, 1.0), ("wets", 1, 0.6))


def brakes(observed, generated):
    result = {}
    for name, _, _ in SCENARIOS:

        def table(root):
            markers = root.find("brake_line_tyre_sets_" + name)
            rows = {int(m.get("id")): m for m in markers}
            if len(rows) != len(markers):
                raise ValueError("Duplicate brake marker")
            return rows

        a, b = table(observed), table(generated)
        common = sorted(a.keys() & b.keys())
        if not common:
            raise ValueError("No matching brake markers")
        caps = []
        modes = sentinel = 0
        modifier = {"braking_modifiers": [], "curvature_modifiers": []}
        for key in common:
            x, y = a[key], b[key]
            modes += x.get("curvature_gate") != y.get("curvature_gate")
            u, v = (float(z.get("max_speed")) for z in (x, y))
            if not np.isfinite([u, v]).all():
                raise ValueError("Nonfinite brake cap")
            if 1000.0 in (u, v):
                sentinel += 1
            else:
                caps.append(v - u)
            for tag, out in modifier.items():

                def by_axis(items):
                    axes = {
                        (float(m.get("mass_bias")), float(m.get("grip"))): float(m.get("modifier")) for m in items
                    }
                    if len(axes) != len(items):
                        raise ValueError("Duplicate brake modifier axes")
                    return axes

                p, q = by_axis(x.find(tag)), by_axis(y.find(tag))
                if p.keys() != q.keys():
                    raise ValueError("Unmatched brake modifier axes")
                out.extend(q[d] - p[d] for d in p)
        result[name] = dict(
            markers=len(common),
            mode_changes=modes,
            unbounded_markers=sentinel,
            cap_mps=residuals(caps),
            **{k: residuals(v) for k, v in modifier.items()},
        )
    return result


def _wear_rows(doc):
    for t in doc["TTWD"]["tyre_list"]:
        for m in t["mass_list"]:
            for d in m["difficulty_list_"]:
                yield from d["startingWears_list"]


def _unique_endpoints(doc):
    """Collapse only identical terminal pairs in a newly decoded diagnostic copy."""
    duplicates = []
    for index, row in enumerate(_wear_rows(doc)):
        x, y = row["samples_progress"], row["samples_endingWear"]
        if len(x) != len(y):
            raise ValueError("Unmatched wear progress and endpoint counts")
        while len(x) > 2 and x[-1] == x[-2] and y[-1] == y[-2] and strategy_data.number(x[-1]) == 1.0:
            duplicates.append(index)
            x.pop()
            y.pop()
    strategy_data.validate(doc, "tyres")
    return duplicates


def diagnostic_strategy_inputs(records, team):
    row = records["TyreWearData"]
    (raw,) = row["data"]
    doc = strategy_job.pkg.read_bytes(raw)
    duplicates = _unique_endpoints(doc)
    if not duplicates:
        return records, None
    rebuilt = strategy_job.pkg.encode(doc)
    copy = dict(row, data=[rebuilt])
    decoded = strategy_job._document(copy, "TyreWearData", team)
    if strategy_data.numeric(decoded) != strategy_data.numeric(doc):
        raise ValueError("Diagnostic wear curve round trip failed")
    return dict(records, TyreWearData=copy), dict(
        repeated_rows=duplicates, original_sha256=native.digest(raw), diagnostic_sha256=native.digest(rebuilt)
    )


def wear_error(before, after):
    sample, end = [], []
    terminal = 0
    for a, b in zip(_wear_rows(before), _wear_rows(after), strict=True):
        if strategy_data.number(a["wear"]) >= 1.0:
            terminal += 1
            continue
        x, y = (strategy_data.values(a[k]) for k in ("samples_progress", "samples_endingWear"))
        u, v = (strategy_data.values(b[k]) for k in ("samples_progress", "samples_endingWear"))
        if x[0] != u[0] or x[-1] != u[-1]:
            raise ValueError("Wear curves lack common endpoints")
        sample.extend(100.0 * (np.interp(x, u, v) - y))
        end.append(100.0 * (v[-1] - y[-1]))
    return dict(terminal_rows=terminal, within_lap_pp=residuals(sample), end_pp=residuals(end))


def strategy(inputs, team, blobs, report):
    result = dict(sha256={k: native.digest(v) for k, v in blobs.items()})
    for kind, (name, root, metric) in strategy_job.TYPES.items():
        if name not in blobs:
            continue
        before = strategy_job._document(inputs[kind], kind, team)
        after = strategy_job.pkg.read_bytes(blobs[name])
        if metric == "boost":
            result[metric] = {k: report["boost"][k] for k in ("ch0_corners", "ch0_resolved", "coast_pairs")}
            continue
        strategy_data.contract(before, after, metric)
        if metric == "tyres":
            result[metric] = wear_error(before, after)
            continue
        rows, key, scale, unit = (
            ("fuel_mix_list", "fuel_burn_samples", 1.0, "kg")
            if metric == "fuel"
            else ("ers_mode_list", "ers_use_samples", 1.0e-6, "MJ")
        )
        a, b = (
            np.stack([strategy_data.values(row[key]) for row in doc[root][rows]]) * scale for doc in (before, after)
        )
        result[metric] = dict(unit=unit, rows=len(a), within_lap=errors(a, b), end=errors(a[:, -1], b[:, -1]))
    return result


def choose_row(entries, tyre, grip, base):
    candidates = [
        (abs(h[5] - base), i)
        for i, (h, _) in enumerate(entries)
        if h[:5] == (tyre, 1.0, 1.0, 0, 0) and h[6] == float(np.float32(grip))
    ]
    if not candidates:
        raise ValueError("Missing registered native VP condition")
    return min(candidates)[1]


def clocks(source, result):
    comparison = {}
    for index, name in enumerate(("main", "pit_1")):
        v, k, obs = source[index]
        w, j, model = result[index]
        if (v, k) != (w, j) or [h for h, _ in obs] != [h for h, _ in model]:
            raise ValueError("Different VP identities")
        n, m = len(obs[0][1]), len(model[0][1])
        if index == 0 and n != m:
            raise ValueError("Main VP widths must agree")
        common = min(n, m)
        report = dict(
            installed_samples=n,
            generated_samples=m,
            compared_samples=common,
            max_clock_ulp_s=max(float(np.spacing(max(t[-1] for _, t in rows))) for rows in (obs, model)),
        )
        for label, tyre, _ in SCENARIOS:
            a, b = (np.stack([t[:common] for h, t in rows if h[0] == tyre]) for rows in (obs, model))
            report[label] = clock_error(a, b, vp.STEP)
        comparison[name] = report
    return comparison


def installed_limiter(source, layout, cap):
    rows = np.stack([t for h, t in source[1][2]])
    length = layout.conditions.grids[1]["length_m"]
    intervals, _, boundary = vp.pit_cap_grid(length, rows.shape[1], layout.geometry[3])
    dt = np.diff(rows.astype(float), axis=1)
    ulp = np.spacing(rows).astype(float)
    allow = 0.5 * (ulp[:, 1:] + ulp[:, :-1])
    invalid = (dt < vp.STEP / cap - allow)[:, intervals]
    return dict(
        intervals=int(intervals.sum()),
        rows_above_cap=int(invalid.any(axis=1).sum()),
        exceedances=int(invalid.sum()),
        max_mps=float(vp.STEP / dt[:, intervals].min()),
        covers_limiter=bool((rows.shape[1] - 1) * vp.STEP >= boundary[1]),
    )


def qss(layout, car, params, axis, model, repeats):
    c = layout.conditions
    grid = c.grids[0]
    mass, grip, braking, power, ers, mode = params
    active = None if mode.startswith(("closed", "wet_closed")) else c.controls["xmode_source"]
    timings = []
    digest = None
    wing = dynamics.ai_wing_setup(car.package, c.wing)
    for _ in range(repeats):
        start = time.perf_counter()
        sol = dynamics.solve_qss_3d(
            grid,
            car,
            wing,
            xmode_map=active,
            grip_scale=grip,
            mass_kg=mass,
            engine_efficiency=power,
            ers_mode=ers,
            eta_brake=braking,
            barometric_pressure=c.pressure,
            periodic_flying_lap=True,
            maintrack_spline_pts=c.controls["maintrack_spline_pts"],
            lateral_model=lateral_law(model),
        )
        timings.append(time.perf_counter() - start)
        check = hashlib.sha256()
        for value in (
            sol.stations_m,
            sol.elapsed_time_s,
            sol.speed_mps,
            sol.normal_load_n,
            sol.lap_time_s,
            sol.longitudinal_accel_mps2,
            sol.lateral_accel_mps2,
            sol.cycle_residual_mps,
        ):
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite QSS output")
            check.update(np.ascontiguousarray(value, dtype="<f8").tobytes())
        if digest is not None and digest != check.hexdigest():
            raise ValueError("QSS repeats disagree")
        digest = check.hexdigest()
    s = np.r_[sol.stations_m, grid["length_m"]]
    if np.any(np.diff(s) <= 0) or axis[0] < s[0] or axis[-1] > s[-1]:
        raise ValueError("Invalid closed QSS interpolation")
    clock = np.interp(axis, s, np.r_[sol.elapsed_time_s, sol.lap_time_s])
    return clock, dict(
        sha256=digest,
        seconds=timings,
        lap_s=float(sol.lap_time_s),
        seam_mps=float(sol.cycle_residual_mps),
        min_load_n=float(sol.normal_load_n.min()),
    )


def anchors(layout, car, source, result, repeats, *, plot_data=False):
    obs = source[0][2]
    gen = result[0][2]
    grid = layout.conditions.grids[0]
    meta = {}
    axis = synthesis.vp_main_stations(layout.geometry[0], grid, len(obs[0][1]), report=meta)
    k = grid["kappa_h_signed"]
    curvature = np.interp(axis, np.r_[grid["stations_m"], grid["length_m"]], np.r_[k, k[0]])
    panels = {}
    for label, tyre, grip in SCENARIOS:
        i = choose_row(obs, tyre, grip, car.base_mass_kg)
        header, reference = obs[i]
        params = synthesis._head_to_phys_key(header, car)

        def compare(clock):
            return motion(axis, reference, clock, curvature, sectors=layout.sectors, corners=layout.corners)

        traces = {"production": gen[i][1]}
        scores = {"production": compare(gen[i][1])}
        for model in LAWS:
            clock, run = qss(layout, car, params, axis, model, repeats)
            scores[model] = dict(**compare(clock), run=run)
            traces[model] = clock
        panels[label] = dict(
            row=i, header=header, physics=params, installed_end_s=float(reference[-1]), models=scores
        )
        if plot_data:
            panels[label]["trace"] = speed_traces(axis, reference, traces)
    return dict(axis=meta, conditions=panels)
