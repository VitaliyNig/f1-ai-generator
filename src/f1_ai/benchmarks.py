"""Analytical and synthetic cases, plus aligned comparisons in SI units."""

from dataclasses import dataclass
import hashlib
import math
import platform
import re
import statistics
import time

import numpy as np
import scipy

from . import __version__, API_VERSION, CORE_VERSION
from .core.qss import GRAVITY, solve_grid


@dataclass(frozen=True)
class ReferenceVehicle:
    """Controlled point-mass fixture. Constant power, no aerodynamic load or hybrid."""

    mu_lat0: float = 1.0
    k_load: float = 0.0
    mu_drv0: float = 1.0
    mu_brk0: float = 1.0
    q_aero: float = 0.0
    wheelbase_k: float = 0.0
    eta_trans: float = 1.0
    eta_brake: float = 1.0
    deploy_limit_j: float = 0.0

    def aero_coefficients(self, setup, *, front_open, rear_open):
        return 0.0, 0.0

    def ice_cut_cell(self):
        return -1, None, None, None

    def max_mechanical_brake_force_n(self):
        return 20000.0

    def drive(self, **kwargs):
        return np.full(1401, 200000.0)


def simulate(radius_m, *, vehicle, bank_rad=0.0, count=256, chicane=False):
    s = np.arange(count) * math.tau * radius_m / count
    k = np.full(count, 1.0 / radius_m)
    if chicane:
        k *= 1 + 0.85 * np.sin(4 * s / radius_m)
    z = np.zeros_like(s)
    grid = dict(stations_m=s, length_m=math.tau * radius_m, kappa_h=k, kappa_v=z, grade_rad=z)
    return solve_grid(
        grid,
        vehicle,
        wing_setup=None,
        m=800.0,
        engine_efficiency=1.0,
        ers_mode=0,
        eb=vehicle.eta_brake,
        barometric_pressure=1.0,
        closed=True,
        v_entry=None,
        v_exit=None,
        speed_cap_mps=None,
        grip_scale=1.0,
        local_grip_scale=None,
        ers_power_fraction=0.0,
        periodic_flying_lap=True,
        phi_in=z + bank_rad,
        drag_coefficient=0.0,
        activation=(z, z),
        power_policy=(None, None, None),
        drive_lut=vehicle.drive,
        split_supported=False,
    )


STANDARD = (
    ("circle", 100, 0.0, 1.0, False),
    ("hairpin", 22, 0.0, 1.0, False),
    ("fast", 400, 0.0, 1.0, False),
    ("bank", 80, 0.12, 1.0, False),
    ("reduced-grip", 80, 0.0, 0.65, False),
    ("varying-curvature", 110, 0.0, 1.0, True),
)


def benchmark():
    cases = {}
    for kind, radius, bank, grip, turns in STANDARD:
        model = ReferenceVehicle(mu_lat0=grip)
        runs, timings = [], []
        for _ in range(3):
            start = time.perf_counter()
            sol = simulate(radius, vehicle=model, bank_rad=bank, chicane=turns)
            timings.append(time.perf_counter() - start)
            runs.append(sol.speed_mps)
        v = sol.speed_mps
        # With zero load sensitivity the QSS squared speed has an affine
        # recurrence x_next = a + b*x. Compare its closed form after five
        # iterations. Separately report the exact banked point-mass balance.
        a = GRAVITY * radius * (grip * math.cos(bank) + math.sin(bank))
        b = grip * math.sin(bank)
        fixed = a / (1.0 - b)
        ref = None if turns else math.sqrt(fixed + b**5 * (42.0**2 - fixed))
        physical = None if turns else math.sqrt(a / (math.cos(bank) - b))
        discrepancy = None if turns else float(np.max(np.abs(v - physical)))
        error = None if turns else float(np.max(np.abs(v - ref)))
        # 64 machine epsilons allow accumulated binary64 operations in the force balance.
        tolerance = None if turns else float(64 * np.finfo(float).eps * ref)
        ok = (
            all(np.array_equal(v, r) for r in runs)
            and np.all(sol.normal_load_n > 0)
            and np.isfinite(v).all()
            and np.all(v > 0)
            and sol.cycle_residual_mps < 1e-5
            and (turns or error <= tolerance)
        )
        cases[kind] = dict(
            radius_m=radius,
            bank_rad=bank,
            grip=grip,
            lap_s=sol.lap_time_s,
            vmin_mps=sol.vmin_mps,
            vmax_mps=sol.vmax_mps,
            residual_mps=sol.cycle_residual_mps,
            error_mps=error,
            tolerance_mps=tolerance,
            seconds=timings,
            physical_error_mps=discrepancy,
            physical_status="Not Applicable"
            if turns
            else ("Passed" if discrepancy <= tolerance else "Inconclusive"),
            speed_sha256=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest(),
            status="Passed" if ok else "Failed",
        )
    return dict(
        schema=1,
        generator=__version__,
        api=API_VERSION,
        core=CORE_VERSION,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        machine=platform.machine(),
        model="constant-power/1",
        game=None,
        cases=cases,
        status="Passed" if all(c["status"] == "Passed" for c in cases.values()) else "Failed",
    )


def _legacy_check(report):
    """Validate the six-case schema even when both input files are untrusted."""

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    if (
        type(report["schema"]) is not int
        or report["schema"] != 1
        or type(report["api"]) is not int
        or report["api"] != API_VERSION
        or report["model"] != "constant-power/1"
        or report["game"] is not None
        or any(not isinstance(report[k], str) or not report[k] for k in ("numpy", "python", "scipy", "machine"))
        or set(report["cases"]) != {case[0] for case in STANDARD}
    ):
        raise ValueError("Incompatible benchmark scope")
    for name, radius, bank, grip, turns in STANDARD:
        c = report["cases"][name]
        if (
            not all(
                number(c[f])
                for f in ("radius_m", "bank_rad", "grip", "lap_s", "vmin_mps", "vmax_mps", "residual_mps")
            )
            or (c["radius_m"], c["bank_rad"], c["grip"]) != (radius, bank, grip)
            or not c["vmax_mps"] >= c["vmin_mps"] > 0
            or c["lap_s"] <= 0
            or c["residual_mps"] < 0
            or c["status"] not in ("Passed", "Failed")
            or len(c["seconds"]) != 3
            or not all(number(x) and x >= 0 for x in c["seconds"])
            or not re.fullmatch("[a-f0-9]{64}", c["speed_sha256"])
        ):
            raise ValueError(f"Invalid numerical benchmark record for {name}")
        err, physical, tol = (c[k] for k in ("error_mps", "physical_error_mps", "tolerance_mps"))
        if turns:
            if any(x is not None for x in (err, physical, tol)) or c["physical_status"] != "Not Applicable":
                raise ValueError("Unexpected analytical claim")
        else:
            a = GRAVITY * radius * (grip * math.cos(bank) + math.sin(bank))
            b = grip * math.sin(bank)
            fixed = a / (1.0 - b)
            reference = math.sqrt(fixed + b**5 * (42.0**2 - fixed))
            expected = 64 * np.finfo(float).eps * reference
            if (
                not all(number(x) and x >= 0 for x in (err, physical, tol))
                or tol != expected
                or c["physical_status"] != ("Passed" if physical <= tol else "Inconclusive")
                or (err > tol and c["status"] == "Passed")
            ):
                raise ValueError(f"Inconsistent analytical evidence for {name}")
        if c["status"] == "Passed" and c["residual_mps"] >= 1.0e-5:
            raise ValueError(f"Invalid seam status for {name}")
    status = "Passed" if all(c["status"] == "Passed" for c in report["cases"].values()) else "Failed"
    if report["status"] != status:
        raise ValueError("Invalid benchmark verdict")


def compare(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("Expected two report objects")
    if any(x.get("schema") == "physics-experiment/1" for x in (before, after)):
        from .experiments.comparison import compare as compare_physics

        return compare_physics(before, after)
    try:
        _legacy_check(before)
        _legacy_check(after)
    except (AttributeError, KeyError, OverflowError, TypeError) as exc:
        raise ValueError("Malformed benchmark report") from exc
    if any(before[k] != after[k] for k in ("schema", "model", "game", "machine", "numpy", "scipy", "python")):
        raise ValueError("Incompatible benchmark scope")
    from .experiments.comparison import change

    rows = {}
    for name, old in before["cases"].items():
        new = after["cases"][name]
        metrics = {
            k: change(old[k], new[k], "s" if k == "lap_s" else "m/s", tolerance=0.0, direction="unchanged")
            for k in ("lap_s", "vmin_mps", "vmax_mps", "residual_mps", "error_mps", "physical_error_mps")
            if old[k] is not None
        }
        reasons = [k for k, m in metrics.items() if m["status"] == "Failed"]
        if old["speed_sha256"] != new["speed_sha256"]:
            reasons.append("speed_sha256")
        if old["status"] != "Passed" or new["status"] != "Passed":
            reasons.append("numerical check failed")
        timing = change(statistics.median(old["seconds"]), statistics.median(new["seconds"]), "s")
        timing["spreads_s"] = [max(c["seconds"]) - min(c["seconds"]) for c in (old, new)]
        lap = metrics["lap_s"]
        rows[name] = dict(
            before_s=lap["before"],
            after_s=lap["after"],
            delta_s=lap["delta"],
            relative=lap["relative"],
            threshold_s=0.0,
            metrics=metrics,
            timing=timing,
            physical_status=new["physical_status"],
            reasons=reasons,
            status="Failed" if reasons else "Passed",
        )
    failures = [k for k, r in rows.items() if r["status"] == "Failed"]
    return dict(
        cases=rows,
        reference=before.get("revision"),
        candidate=after.get("revision"),
        game=None,
        build=None,
        regressions=failures,
        status="Failed" if failures else "Passed",
    )


def telemetry(csv_path, report, car):
    """Compatibility entry point for an aligned one-lap SI capture."""
    from .observations import aligned

    return aligned(csv_path, report, car)
