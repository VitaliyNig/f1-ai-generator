"""Evaluate the frozen, game-independent synthetic protocol in RFC 0001."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time

import numpy as np
import scipy

from .. import API_VERSION, CORE_VERSION, __version__
from ..core.models import DEFAULT_LATERAL, lateral_law
from ..core.qss import GRAVITY, MIN_FZ_GRAVITY_FRAC, ROLLING_RESISTANCE_COEFF
from .fixtures import RECIPES, build

SCHEMA = "physics-experiment/1"
PROTOCOL = "b542ebc20105bd0be72c46e1fee1c221bc0e507b"
EPS = float(np.finfo(np.float64).eps)
SEAM = 1.0e-5
FIELDS = ("speed_mps", "normal_load_n", "elapsed_time_s", "longitudinal_accel_mps2", "lateral_accel_mps2")


def acceptance():
    return dict(
        seam_mps=SEAM,
        model_regression="exact",
        circle_roundoff_eps=64,
        registration="RFC 0001",
        claims="numerical_only",
    )


def _digest(items):
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _array(values):
    if values is None:
        return None
    x = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(x.tobytes()).hexdigest()


def environment():
    # Keep hostnames, file paths and user names out of the report.
    return dict(
        python=platform.python_version(),
        implementation=platform.python_implementation(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        system=platform.system(),
        os_release=platform.release(),
        machine=platform.machine(),
        processor=platform.processor(),
        logical_processors=os.cpu_count(),
        thread_limits={
            k: int(os.environ[k])
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            if os.environ.get(k, "").isascii() and os.environ.get(k, "").isdecimal() and len(os.environ[k]) <= 6
        },
    )


def peak_bytes():
    """Whole process working set high-water mark, including imports and earlier runs."""
    try:
        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as w

            class Counters(c.Structure):
                _fields_ = [
                    ("size", w.DWORD),
                    ("faults", w.DWORD),
                    ("peak", c.c_size_t),
                    ("remaining", c.c_size_t * 7),
                ]

            kernel = c.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = w.HANDLE
            info = Counters()
            info.size = c.sizeof(info)
            read = c.WinDLL("psapi").GetProcessMemoryInfo
            read.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
            read.restype = w.BOOL
            if read(kernel.GetCurrentProcess(), c.byref(info), info.size):
                return info.peak
        elif sys.platform in ("linux", "darwin"):
            import resource

            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(value) * (1 if sys.platform == "darwin" else 1024)
    except (OSError, ImportError, AttributeError):
        pass
    return None


def timing(times):
    return dict(
        samples_s=times,
        min_s=min(times),
        max_s=max(times),
        median_s=statistics.median(times),
        spread_s=max(times) - min(times),
        status="Inconclusive",
    )


def inputs(scene):
    arrays = {**scene.grid, "bank_rad": scene.bank, "local_grip": scene.local_grip, "cap": scene.cap}
    return _digest({key: _array(value) for key, value in arrays.items()})


def analytical(scene, law, speeds):
    """Distinguish a finite recurrence test from the physical limiting speed."""
    r = scene.recipe
    if r.family == "circle":
        angle = r.bank_rad
        mu = r.grip
        projection = 1.0 if law.key == "reference/1" else math.cos(angle)
        numerator = r.radius_m * GRAVITY * (mu * math.cos(angle) + math.sin(angle))
        gain = mu * math.sin(angle)
        x = numerator / (projection - gain)
        expected = math.sqrt(x + (gain / projection) ** 5 * (42.0**2 - x))
        physical = math.sqrt(numerator / (math.cos(angle) - gain))
        if law.key == "bounded/1":
            expected = min(expected, physical)
        tol = 64 * EPS * max(expected, physical)
    elif r.family in ("acceleration", "braking"):
        s = scene.grid["stations_m"]
        if r.family == "acceleration":
            a = GRAVITY * (r.grip - ROLLING_RESISTANCE_COEFF)
            expected = np.sqrt(r.entry_mps**2 + 2 * a * s)
        else:
            a = r.brake_limit_n / r.mass_kg + GRAVITY * ROLLING_RESISTANCE_COEFF
            expected = np.sqrt(r.exit_mps**2 + 2 * a * (r.length_m - s))
        physical = expected
        tol = 64 * EPS * r.intervals * float(expected.max())
    else:
        return dict(numerical="Not Applicable", physical="Not Applicable")
    residual = float(np.max(abs(speeds - expected)))
    discrepancy = float(np.max(abs(speeds - physical)))
    return dict(
        numerical="Passed" if residual <= tol else "Failed",
        error_mps=residual,
        physical="Passed" if discrepancy <= tol else "Inconclusive",
        physical_error_mps=discrepancy,
        tolerance_mps=tol,
    )


def evaluate(scene, solution, law):
    r, g = scene.recipe, scene.grid
    v = solution.speed_mps
    s = g["stations_m"]
    k = g["kappa_h"]
    grade = g["grade_rad"]
    bank = scene.bank
    ds = np.diff(np.r_[s, g["length_m"]]) if r.closed else np.diff(s)
    va = v if r.closed else v[:-1]
    vb = np.roll(v, -1) if r.closed else v[1:]
    dt = 2 * ds / (va + vb)
    clock = math.fsum(dt)
    load = (
        r.mass_kg * (GRAVITY * np.cos(grade) * np.cos(bank) + v * v * (g["kappa_v"] + k * np.sin(bank)))
        + r.lift_kg_m * v * v
    )
    floor = r.mass_kg * GRAVITY * MIN_FZ_GRAVITY_FRAC
    raw_margin = float(load.min() - floor)
    load_tol = float(64 * EPS * max(float(abs(load).max()), r.mass_kg * GRAVITY))
    clock_tol = 64 * EPS * len(ds) * clock
    time_error = abs(clock - solution.lap_time_s)
    cap_error = 0.0 if scene.cap is None else float(np.max(np.maximum(0.0, v - scene.cap)))
    ax = (vb * vb - va * va) / (2 * ds)
    horizontal = v * v * k
    grip = r.grip * (1.0 if scene.local_grip is None else scene.local_grip)
    # This independent physical check uses the projected lateral component for both laws.
    demand = r.mass_kg * (horizontal * np.cos(bank) - GRAVITY * np.cos(grade) * np.sin(bank))
    excess = abs(demand) - grip * load
    exact = analytical(scene, law, v)
    checks = dict(
        finite=all(np.isfinite(getattr(solution, key)).all() for key in FIELDS) and np.isfinite(clock),
        increasing=bool(np.all(ds > 0.0) and np.all(np.diff(solution.elapsed_time_s) > 0.0)),
        positive=bool(np.all(v > 0.0) and np.all(solution.normal_load_n > 0.0) and clock > 0.0),
        normal_load=bool(raw_margin >= -load_tol and np.max(np.abs(load - solution.normal_load_n)) <= load_tol),
        time_balance=time_error <= clock_tol,
        horizontal_acceleration=np.array_equal(solution.lateral_accel_mps2, horizontal),
        speed_cap=cap_error == 0.0,
        entry=r.entry_mps is None or v[0] <= r.entry_mps,
        exit=r.exit_mps is None or v[-1] <= r.exit_mps,
        seam=not r.closed or solution.cycle_residual_mps < SEAM,
        recurrence=exact["numerical"] != "Failed",
        corridor=scene.geometry is None or scene.geometry["violations"] == 0,
    )
    metrics = dict(
        length_m=g["length_m"],
        stations=len(s),
        lap_s=solution.lap_time_s,
        vmin_mps=solution.vmin_mps,
        vmax_mps=solution.vmax_mps,
        min_load_n=float(load.min()),
        max_load_n=float(load.max()),
        load_margin_n=raw_margin,
        load_roundoff_n=load_tol,
        time_error_s=time_error,
        time_roundoff_s=clock_tol,
        residual_mps=solution.cycle_residual_mps,
        cap_excess_mps=cap_error,
        peak_deceleration_mps2=float(max(0.0, -ax.min())),
        peak_lateral_mps2=float(horizontal.max()),
        braking_distance_m=float(ds[ax < -1.0].sum()),
        lateral_demand_excess_n=float(max(0.0, excess.max())),
        lateral_excess_count=int((excess > load_tol).sum()),
    )
    return dict(
        metrics=metrics, analytical=exact, geometry=scene.geometry, checks={k: bool(v) for k, v in checks.items()}
    )


def solve_case(scene, law, repeats):
    start_hash = inputs(scene)
    durations = []
    hashes = []
    for _ in range(repeats):
        start = time.perf_counter()
        solution = scene.solve(law)
        durations.append(time.perf_counter() - start)
        hashes.append(
            _digest(
                dict(
                    lap_s=solution.lap_time_s,
                    residual_mps=solution.cycle_residual_mps,
                    **{key: _array(getattr(solution, key)) for key in FIELDS},
                )
            )
        )
    data = evaluate(scene, solution, law)
    data["checks"].update(repeatable=len(set(hashes)) == 1, input_preserved=inputs(scene) == start_hash)
    return dict(
        **data,
        input_sha256=start_hash,
        output_sha256=hashes[-1],
        recipe=asdict(scene.recipe),
        timing=timing(durations),
        physical_status=data["analytical"]["physical"],
        status="Passed" if all(data["checks"].values()) else "Failed",
    ), solution.speed_mps


def experiment(model=DEFAULT_LATERAL, *, repeats=3, progress=None):
    if type(repeats) is not int or not 3 <= repeats <= 20:
        raise ValueError("Use 3 to 20 timed repeats")
    law = lateral_law(model)
    cases = {}
    speeds = {}
    for i, (name, recipe) in enumerate(RECIPES.items()):
        if progress:
            progress(i, len(RECIPES), "Physics case " + name)
        scene = build(recipe)
        cases[name], speeds[name] = solve_case(scene, law, repeats)
    directions = {
        "increased_mass_lowers_exit_speed": speeds["heavy"][-1] < speeds["straight"][-1],
        "drag_lowers_exit_speed": speeds["drag"][-1] < speeds["straight"][-1],
        "reduced_power_lowers_exit_speed": speeds["low-power"][-1] < speeds["straight"][-1],
        "lower_grip_reduces_limit": speeds["reduced-grip"].max() < speeds["level"].min(),
        "edge_disturbance_reduces_speed": speeds["edge"].min() < speeds["technical"].min(),
        "bank_direction": speeds["adverse"].max() < speeds["level"].min() < speeds["bank"].min(),
    }
    diff = speeds["technical"] - speeds["technical-fine"][::2]
    coarse, fine = [cases[n]["metrics"] for n in ("technical", "technical-fine")]
    resolution = dict(
        coarse_step_m=5.0,
        fine_step_m=2.5,
        mae_mps=float(abs(diff).mean()),
        peak_mps=float(abs(diff).max()),
        coarse_minus_fine_s=coarse["lap_s"] - fine["lap_s"],
        status="Inconclusive",
    )
    ok = all(directions.values()) and all(c["status"] == "Passed" for c in cases.values())
    return dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        generator=__version__,
        api=API_VERSION,
        core=CORE_VERSION,
        game=None,
        build=None,
        adapter=None,
        model=law.describe(),
        cases=cases,
        repeats=repeats,
        seed=None,
        inputs_sha256=_digest({k: [v["recipe"], v["input_sha256"]] for k, v in cases.items()}),
        environment=environment(),
        process_peak_bytes=peak_bytes(),
        checks={k: bool(v) for k, v in directions.items()},
        resolution=resolution,
        command=["f1-ai", "experiment", "--model", model, "--repeats", str(repeats)],
        acceptance=acceptance(),
        scope="Synthetic SI cases. Passing confirms numerical checks only. Physical errors, grid sensitivity and runtime require separate review.",
        status="Passed" if ok else "Failed",
    )
