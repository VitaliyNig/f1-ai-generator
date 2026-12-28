"""SI contracts used by the single-car speed solver, independent of file formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, NamedTuple, Protocol

import numpy as np


class VehicleLaw(Protocol):
    """Forces in N, mechanical drive power in W, aerodynamic force proportional to speed squared."""

    mu_lat0: float
    mu_drv0: float
    mu_brk0: float
    k_load: float
    q_aero: float
    eta_trans: float
    eta_brake: float
    wheelbase_k: float
    deploy_limit_j: float

    def aero_coefficients(self, setup, *, front_open, rear_open): ...
    def max_mechanical_brake_force_n(self) -> float: ...
    def ice_cut_cell(self) -> tuple: ...


class EnergyPolicy(NamedTuple):
    """An optional speed-dependent power limit, evaluated by the supplying vehicle model."""

    mode: object = None
    parameters: tuple | None = None
    limits: Callable | None = None


def station_values(value, size, name, *, scalar=False):
    series = np.asarray(value, dtype=float)
    if scalar and series.ndim == 0:
        series = np.broadcast_to(series, (size,))
    if series.shape != (size,) or not np.isfinite(series).all():
        raise ValueError(f"Expected one finite {name} per station")
    return series


@dataclass(frozen=True)
class SpeedGrid:
    """Distance from zero, total length, absolute horizontal and signed vertical curvature, grade and bank."""

    stations_m: np.ndarray
    length_m: float
    horizontal_per_m: np.ndarray
    vertical_per_m: np.ndarray
    grade_rad: np.ndarray
    bank_in_rad: np.ndarray

    @classmethod
    def from_samples(cls, grid, bank_in_rad):
        return cls(
            grid["stations_m"], grid["length_m"], grid["kappa_h"], grid["kappa_v"], grid["grade_rad"], bank_in_rad
        )

    def arrays(self):
        s = np.asarray(self.stations_m, dtype=float)
        length = float(self.length_m)
        # Repeated stations represent zero-length segments in some closed and open grids.
        if (
            s.ndim != 1
            or len(s) < 2
            or not np.isfinite(s).all()
            or not math.isfinite(length)
            or s[0] != 0.0
            or s[-1] <= 0.0
            or s[-1] > length
            or np.any(s[1:] < s[:-1])
        ):
            raise ValueError("Expected nondecreasing stations from zero within a finite positive length in metres")
        kh = station_values(self.horizontal_per_m, len(s), "horizontal curvature")
        kv = station_values(self.vertical_per_m, len(s), "vertical curvature")
        grade = station_values(self.grade_rad, len(s), "grade angle")
        bank = station_values(self.bank_in_rad, len(s), "bank angle", scalar=True)
        if np.any(kh < 0.0):
            raise ValueError("Expected absolute horizontal curvature in 1/m")
        if np.any(abs(grade) >= math.pi / 2) or np.any(abs(bank) >= math.pi / 2):
            raise ValueError("Grade and inward bank must be in radians between -pi/2 and pi/2")
        return s, length, kh, kv, grade, bank


def aero_controls(activation, size):
    front, rear = activation
    controls = tuple(station_values(side, size, "wing activation", scalar=True) for side in (front, rear))
    if any((u < 0.0).any() or (u > 1.0).any() for u in controls):
        raise ValueError("Wing activation outside [0, 1]")
    return controls
