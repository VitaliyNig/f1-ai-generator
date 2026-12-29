"""Closed racing lines in metres, with Y pointing up. No game-format dependencies."""
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from f1_ai import CORE_VERSION, __version__
from f1_ai.core.contracts import EnergyPolicy, SpeedGrid
from f1_ai.core.qss import solve_grid
from f1_ai.core.reference import ReferenceVehicle


LIMIT = 8 * 1024**2
HEADER = "x,y,z"
COLUMNS = "station_m,x,y,z,speed_kmh,time_s,accel_mps2,decelerating"


def example():
    # Analytic synthetic circuit with two tightening bends and a gentle climb.
    t = np.arange(600) * (2 * np.pi / 600)
    data = np.column_stack((240 * np.cos(t), 4 * np.sin(2*t), 115 * np.sin(t) + 35 * np.sin(3*t)))
    out = io.StringIO()
    np.savetxt(out, data, fmt="%.7f", delimiter=",", header=HEADER, comments="")
    return out.getvalue().encode("ascii")


def analyse(raw, grip=1.0):
    if len(raw) > LIMIT:
        raise ValueError("CSV exceeds 8 MiB")
    if not 0.3 <= grip <= 1.5:
        raise ValueError("Grip must be between 0.3 and 1.5")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if next(rows, []) != HEADER.split(","):
        raise ValueError("CSV must start with x,y,z (metres, Y up)")
    points = []
    for row in rows:
        try:
            if len(row) != 3 or len(points) >= 50001:
                raise ValueError
            points.append(tuple(map(float, row)))
        except ValueError:
            raise ValueError(f"CSV line {rows.line_num} needs three numbers. Limit 50000 points") from None
    repeated = bool(points and points[-1] == points[0])
    if repeated:
        points.pop()
    if not 24 <= len(points) <= 50000:
        raise ValueError("Use 24 to 50000 distinct stations along the closed line")
    xyz = np.asarray(points)
    invalid = ~np.isfinite(xyz).all(axis=1) | (np.abs(xyz) > 1e7).any(axis=1)
    if invalid.any():
        raise ValueError(f"Invalid coordinate at point {invalid.argmax()+1}")
    edges = np.roll(xyz, -1, axis=0) - xyz
    ds = np.linalg.norm(edges, axis=1)
    horizontal = np.hypot(edges[:, 0], edges[:, 2])
    if ds[-1] > 4 * np.median(ds):
        raise ValueError("Closing gap exceeds four median steps. Supply one complete lap")
    bad = (horizontal < 0.05) | (ds > 25) | (abs(edges[:, 1]) > 0.5 * horizontal)
    if bad.any():
        raise ValueError(f"Check spacing (0.05 to 25 m) and grade (up to 50%) after point {bad.argmax()+1}")
    heading = np.arctan2(edges[:, 2], edges[:, 0])
    bend = heading - np.roll(heading, 1)
    turn = abs(np.arctan2(np.sin(bend), np.cos(bend)))
    if turn.max() > np.pi / 2:
        raise ValueError(f"Turn exceeds 90 degrees at point {turn.argmax()+1}. Check point order")
    slope = np.arctan2(edges[:, 1], horizontal)
    grade = (slope + np.roll(slope, 1)) / 2
    dual = (ds + np.roll(ds, 1)) / 2
    s = np.r_[0., np.cumsum(ds)]
    zeros = np.zeros_like(grade)
    grid = SpeedGrid(s[:-1], float(s[-1]), np.cos(grade)*turn/dual,
                     (slope-np.roll(slope, 1))/dual, grade, zeros)
    car = ReferenceVehicle()
    sol = solve_grid(
        grid, car, wing_setup=None, m=800., engine_efficiency=1., ers_mode=0, eb=car.eta_brake,
        barometric_pressure=1., closed=True, v_entry=None, v_exit=None, speed_cap_mps=None,
        grip_scale=grip, local_grip_scale=None, ers_power_fraction=0., periodic_flying_lap=True,
        drag_coefficient=0., activation=(zeros, zeros), power_policy=EnergyPolicy(),
        drive_lut=car.drive, split_supported=False,
    )
    speed = sol.speed_mps
    if not np.isfinite(speed).all() or not 0 <= sol.cycle_residual_mps < 1e-5:
        raise ValueError("Speed solver failed the periodic convergence check")
    ax = (np.roll(speed, -1)**2 - speed**2) / (2 * ds)
    slowing = ax < -1.
    notes = []
    if repeated:
        notes.append("Repeated end point removed")
    if turn.max() > np.deg2rad(15) or ds.max() > 10:
        notes.append("Coarse sampling. Add points on bends")
    if speed.max() >= 139.999:
        notes.append("Reached model ceiling of 140 m/s")
    report = dict(schema="creator/1", version=__version__, core=CORE_VERSION, python=platform.python_version(),
                  numpy=np.__version__, input_sha256=hashlib.sha256(raw).hexdigest(),
                  model="constant-power/1", mass_kg=800, power_kw=200, grip=grip, points=len(xyz),
                  length_m=grid.length_m, lap_s=sol.lap_time_s, residual_mps=sol.cycle_residual_mps,
                  min_kmh=sol.vmin_mps*3.6, max_kmh=sol.vmax_mps*3.6,
                  deceleration_zones=int(np.count_nonzero(slowing & ~np.roll(slowing, 1))),
                  warnings=notes)
    return report, np.column_stack((grid.stations_m, xyz, speed*3.6, sol.elapsed_time_s, ax, slowing))


def run(source, target, grip=1.):
    with Path(source).open("rb") as stream:
        raw = stream.read(LIMIT+1)
    report, data = analyse(raw, grip)
    if Path(target).suffix.lower() != ".zip":
        raise ValueError("Choose a new ZIP file")
    out = io.StringIO()
    np.savetxt(out, data, header=COLUMNS, fmt=["%.9f"]*7+["%d"], delimiter=",", comments="")
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("profile.csv", out.getvalue())
        z.writestr("report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    with ZipFile(buf) as z:
        if z.testzip() is not None:
            raise IOError("ZIP integrity check failed")
    with Path(target).open("xb") as stream:
        stream.write(buf.getbuffer())
    return report, data
