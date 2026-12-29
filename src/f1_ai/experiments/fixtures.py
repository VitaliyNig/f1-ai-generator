"""Synthetic SI recipes for repeatable force, boundary and sensitivity checks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..api import Circuit, optimize
from ..benchmarks import ReferenceVehicle
from ..core.contracts import EnergyPolicy
from ..core.qss import solve_grid


@dataclass(frozen=True)
class Recipe:
    family: str
    length_m: float
    intervals: int
    closed: bool = True
    radius_m: float | None = None
    bank_rad: float = 0.0
    grip: float = 1.0
    mass_kg: float = 800.0
    power_w: float = 200000.0
    drag_kg_m: float = 0.0
    lift_kg_m: float = 0.0
    brake_limit_n: float = 20000.0
    entry_mps: float | None = None
    exit_mps: float | None = None
    partition: str = "development"


def circle(radius_m, **kwargs):
    return Recipe("circle", math.tau * radius_m, 256, radius_m=radius_m, **kwargs)


def straight(**kwargs):
    return Recipe("straight", 1000.0, 200, closed=False, entry_mps=18.0, **kwargs)


RECIPES = {
    "level": circle(80.0),
    "bank": circle(80.0, bank_rad=0.12),
    "adverse": circle(80.0, bank_rad=-0.12),
    "bank-holdout": circle(130.0, bank_rad=0.21, grip=0.72, partition="holdout"),
    "hairpin": circle(22.0),
    "high-speed": circle(400.0),
    "reduced-grip": circle(80.0, grip=0.65),
    "acceleration": Recipe("acceleration", 120.0, 24, closed=False, entry_mps=12.0, power_w=1000000.0),
    "braking": Recipe("braking", 120.0, 24, closed=False, exit_mps=12.0, brake_limit_n=4000.0),
    "straight": straight(),
    "heavy": straight(mass_kg=900.0),
    "drag": straight(drag_kg_m=1.0),
    "low-power": straight(power_w=155000.0),
    "pit": Recipe("pit", 600.0, 120, closed=False, entry_mps=35.0, exit_mps=35.0),
    "technical": Recipe("technical", 1800.0, 360),
    "technical-fine": Recipe("technical", 1800.0, 720),
    "edge": Recipe("edge", 1800.0, 360),
    "fast-sequence": Recipe("fast", 2400.0, 480, power_w=360000.0, drag_kg_m=0.75, lift_kg_m=1.0),
    "elevation": Recipe("elevation", 1600.0, 320, power_w=400000.0),
    "short-seam": Recipe("seam", 1000.0001, 201, partition="holdout"),
    "narrow": Recipe("corridor", 0.0, 144, partition="holdout"),
}


@dataclass(frozen=True)
class Car(ReferenceVehicle):
    power_w: float = 200000.0
    brake_limit_n: float = 20000.0

    def aero_coefficients(self, setup, *, front_open, rear_open):
        return 1.0, 1.0

    def drive(self, **kwargs):
        return np.full(1401, self.power_w)

    def max_mechanical_brake_force_n(self):
        return self.brake_limit_n


@dataclass(frozen=True)
class Scenario:
    recipe: Recipe
    grid: dict
    bank: np.ndarray
    local_grip: np.ndarray | None = None
    cap: np.ndarray | None = None
    geometry: dict | None = None

    def solve(self, law):
        r = self.recipe
        car = Car(power_w=r.power_w, brake_limit_n=r.brake_limit_n, q_aero=r.lift_kg_m)
        off = np.zeros_like(self.bank)
        return solve_grid(
            self.grid,
            car,
            wing_setup=None,
            grip_scale=r.grip,
            m=r.mass_kg,
            engine_efficiency=1.0,
            ers_mode=0,
            eb=1.0,
            barometric_pressure=1.0,
            closed=r.closed,
            v_entry=r.entry_mps,
            v_exit=r.exit_mps,
            speed_cap_mps=self.cap,
            local_grip_scale=self.local_grip,
            ers_power_fraction=0.0,
            periodic_flying_lap=r.closed,
            phi_in=self.bank,
            drag_coefficient=r.drag_kg_m,
            activation=(off, off),
            power_policy=EnergyPolicy(),
            drive_lut=car.drive,
            split_supported=False,
            lateral_model=law,
        )


def corridor(n):
    # A closed, flat, asymmetric oval with little remaining lateral travel.
    theta = np.arange(n) * math.tau / n
    x, z = 120 * np.cos(theta), 32 * np.sin(theta) + 6 * np.sin(3 * theta)
    origin = np.column_stack((x, np.zeros_like(x), z))
    t = np.roll(origin, -1, axis=0) - np.roll(origin, 1, axis=0)
    across = np.column_stack((-t[:, 2], np.zeros_like(x), t[:, 0]))
    across /= np.linalg.norm(across, axis=1)[:, None]
    left = 0.55 + 0.25 * np.sin(theta * 3)
    right = 0.45 + 0.15 * np.cos(theta * 4)
    line = optimize(Circuit(origin, across, left, right))
    delta = np.sum((line - origin) * across, axis=1)
    margin = np.minimum(left - delta, right + delta)
    seg = np.roll(line, -1, axis=0) - line
    dist = np.linalg.norm(seg, axis=1)
    if not np.all(np.isfinite(line)) or dist.min() <= 0:
        raise ValueError("Invalid synthetic corridor line")
    unit = seg / dist[:, None]
    curvature = np.linalg.norm(unit - np.roll(unit, 1, axis=0), axis=1) * 2 / (dist + np.roll(dist, 1))
    # Coordinate subtraction and projection lose up to several ulps of the larger coordinates.
    tol = float(64 * np.finfo(float).eps * np.max(abs(origin)))
    geometry = dict(
        min_margin_m=float(margin.min()),
        violations=int(np.count_nonzero(margin < -tol)),
        margin_roundoff_m=tol,
        original_length_m=float(np.linalg.norm(np.roll(origin, -1, axis=0) - origin, axis=1).sum()),
        max_offset_m=float(abs(delta).max()),
    )
    return np.r_[0.0, np.cumsum(dist)[:-1]], float(dist.sum()), curvature, geometry


def build(r):
    n = r.intervals + int(not r.closed)
    length = r.length_m
    stations = np.linspace(0, length, n, endpoint=not r.closed)
    kh = np.zeros(n)
    kv = np.zeros(n)
    grade = np.zeros(n)
    bank = np.full(n, r.bank_rad)
    local = cap = geometry = None
    if r.family == "circle":
        kh.fill(1.0 / r.radius_m)
    elif r.family == "corridor":
        stations, length, kh, geometry = corridor(n)
    elif r.family in ("technical", "edge"):
        phase = math.tau * stations / length
        kh = 0.0001 + 0.040 * np.sin(3 * phase) ** 12 + 0.009 * np.sin(5 * phase) ** 6
        if r.family == "edge":
            # A local grip disturbance only. It makes no claim about wheel contact.
            local = np.where((stations >= 125.0) & (stations < 175.0), 0.68, 1.0)
    elif r.family == "seam":
        stations = np.arange(n) * 5.0
        kh = 0.001 + 0.025 * np.cos(math.tau * stations / length) ** 8
    elif r.family == "fast":
        kh = 0.001 + 0.004 * np.sin(4 * math.tau * stations / length) ** 2
    elif r.family == "elevation":
        phase = math.tau * stations / length
        grade = 0.14 * np.sin(phase)
        kv = 0.14 * math.tau / length * np.cos(phase)
    elif r.family == "pit":
        cap = np.where((stations >= 95.0) & (stations <= 445.0), 80.0 / 3.6, 140.0)
    elif r.family not in ("acceleration", "braking", "straight"):
        raise ValueError("Unknown synthetic scenario")
    grid = dict(stations_m=stations, length_m=length, kappa_h=kh, kappa_v=kv, grade_rad=grade)
    return Scenario(r, grid, bank, local, cap, geometry)
