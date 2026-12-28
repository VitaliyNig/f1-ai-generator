"""Analytical and synthetic cases, plus aligned comparisons in SI units."""
import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from . import __version__, API_VERSION, CORE_VERSION
from .core.qss import GRAVITY, solve_grid


@dataclass(frozen=True)
class ReferenceVehicle:
    """Controlled point-mass fixture. Constant power, no aerodynamic load or hybrid."""
    mu_lat0: float = 1.
    k_load: float = 0.
    mu_drv0: float = 1.
    mu_brk0: float = 1.
    q_aero: float = 0.
    wheelbase_k: float = 0.
    eta_trans: float = 1.
    eta_brake: float = 1.
    deploy_limit_j: float = 0.

    def aero_coefficients(self, setup, *, front_open, rear_open):
        return 0., 0.

    def ice_cut_cell(self):
        return -1, None, None, None

    def max_mechanical_brake_force_n(self):
        return 20000.

    def drive(self, **kwargs):
        return np.full(1401, 200000.)


def simulate(radius_m, *, vehicle, bank_rad=0., count=256, chicane=False):
    s = np.arange(count)*math.tau*radius_m/count
    k = np.full(count, 1./radius_m)
    if chicane:
        k *= 1 + .85*np.sin(4*s/radius_m)
    z = np.zeros_like(s)
    grid = dict(stations_m=s, length_m=math.tau*radius_m, kappa_h=k, kappa_v=z, grade_rad=z)
    return solve_grid(grid, vehicle, wing_setup=None, m=800., engine_efficiency=1., ers_mode=0,
                      eb=vehicle.eta_brake, barometric_pressure=1., closed=True,
                      v_entry=None, v_exit=None, speed_cap_mps=None, grip_scale=1.,
                      local_grip_scale=None, ers_power_fraction=0., periodic_flying_lap=True,
                      phi_in=z+bank_rad, drag_coefficient=0., activation=(z, z),
                      power_policy=(None, None, None), drive_lut=vehicle.drive, split_supported=False)


def benchmark():
    cases = {}
    for kind, radius, bank, grip, turns in (
        ("circle", 100, 0., 1., False), ("hairpin", 22, 0., 1., False),
        ("fast", 400, 0., 1., False), ("bank", 80, .12, 1., False),
        ("reduced-grip", 80, 0., .65, False), ("varying-curvature", 110, 0., 1., True),
    ):
        model = ReferenceVehicle(mu_lat0=grip)
        runs, timings = [], []
        for _ in range(3):
            start = time.perf_counter()
            sol = simulate(radius, vehicle=model, bank_rad=bank, chicane=turns)
            timings.append(time.perf_counter()-start)
            runs.append(sol.speed_mps)
        v = sol.speed_mps
        # With zero load sensitivity the QSS squared speed has an affine
        # recurrence x_next = a + b*x. Compare its closed form after five
        # iterations. Separately report the exact banked point-mass balance.
        a = GRAVITY*radius*(grip*math.cos(bank)+math.sin(bank))
        b = grip*math.sin(bank)
        fixed = a/(1.-b)
        ref = None if turns else math.sqrt(fixed + b**5*(42.**2-fixed))
        physical = None if turns else math.sqrt(a/(math.cos(bank)-b))
        discrepancy = None if turns else float(np.max(np.abs(v-physical)))
        error = None if turns else float(np.max(np.abs(v-ref)))
        # 64 machine epsilons allow accumulated binary64 operations in the force balance.
        tolerance = None if turns else float(64*np.finfo(float).eps*ref)
        ok = (all(np.array_equal(v, r) for r in runs) and np.all(sol.normal_load_n > 0)
              and np.isfinite(v).all() and np.all(v > 0) and sol.cycle_residual_mps < 1e-5
              and (turns or error <= tolerance))
        cases[kind] = dict(radius_m=radius, bank_rad=bank, grip=grip, lap_s=sol.lap_time_s,
                           vmin_mps=sol.vmin_mps, vmax_mps=sol.vmax_mps, residual_mps=sol.cycle_residual_mps,
                           error_mps=error, tolerance_mps=tolerance, seconds=timings,
                           physical_error_mps=discrepancy,
                           physical_status="Not Applicable" if turns else
                           ("Passed" if discrepancy <= tolerance else "Inconclusive"),
                           speed_sha256=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest(),
                           status="Passed" if ok else "Failed")
    return dict(schema=1, generator=__version__, api=API_VERSION, core=CORE_VERSION,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine(), model="constant-power/1", game=None, cases=cases,
                status="Passed" if all(c["status"]=="Passed" for c in cases.values()) else "Failed")


def compare(before, after):
    if any(before.get(k) != after.get(k) for k in ("schema", "model", "game", "machine", "numpy", "scipy", "python")):
        raise ValueError("Incompatible benchmark scope")
    if not before["cases"] or before["cases"].keys() != after["cases"].keys():
        raise ValueError("Scenario mismatch")
    rows = {}
    for name, old in before["cases"].items():
        new = after["cases"][name]
        if any(old[k] != new[k] for k in ("radius_m", "bank_rad", "grip", "tolerance_mps")):
            raise ValueError("Changed inputs or tolerance")
        delta = new["lap_s"]-old["lap_s"]
        same = old["speed_sha256"] == new["speed_sha256"] and delta == 0.
        status = "Passed" if same and old["status"] == new["status"] == "Passed" else "Failed"
        rows[name] = dict(before_s=old["lap_s"], after_s=new["lap_s"], delta_s=delta,
                          relative=delta/old["lap_s"], threshold_s=0., status=status)
    return dict(cases=rows, status="Passed" if all(r["status"]=="Passed" for r in rows.values()) else "Failed")


def telemetry(csv_path, report, car):
    path = Path(csv_path)
    if path.stat().st_size > 16 << 20:
        raise ValueError("Telemetry larger than 16 MiB")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = np.array([(float(r["distance_m"]), float(r["speed_mps"])) for r in reader])
    if len(rows) < 2 or not np.isfinite(rows).all() or (rows < 0.).any() or (np.diff(rows[:, 0]) <= 0.).any():
        raise ValueError("Provide one strictly increasing lap in SI units")
    s, observed = rows.T
    if s[-1] > report["length_m"] or s[0] < report["stations_m"][0]:
        raise ValueError("Observation outside model domain")
    model = report["profiles"][car]["speed_mps"]
    predicted = np.interp(s, report["stations_m"]+[report["length_m"]], model+[model[0]])
    err = predicted-observed
    return dict(samples=len(s), mae_mps=float(abs(err).mean()), rmse_mps=float(np.sqrt((err**2).mean())),
                max_error_mps=float(abs(err).max()), status="Inconclusive",
                scope="Caller-aligned distances. Session, vehicle and conditions need independent review.")
