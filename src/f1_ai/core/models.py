"""Versioned lateral-force laws. Selection is local to one diagnostic solve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar
import numpy as np


@dataclass(frozen=True)
class LateralLaw:
    """Map absolute horizontal curvature and bank toward the turn to tyre demand."""

    name: str
    version: int
    evidence: str
    equation: str
    assumptions: str
    limitations: str
    scope: str
    verification: tuple[str, ...]
    confirmed_games: tuple[str, ...] = ()
    confirmed_vehicles: tuple[str, ...] = ()

    inputs: ClassVar[tuple[str, ...]] = ("horizontal curvature [1/m]", "inward bank [rad]")
    output: ClassVar[str] = "coefficient of v^2 in lateral tyre demand per kg [1/m]"
    compatible: ClassVar[tuple[str, ...]] = ("QSS 3D v1 single-car speed solver", "synthetic physics suite v1")

    @property
    def key(self):
        return f"{self.name}/{self.version}"

    def describe(self):
        return dict(**vars(self), id=self.key, inputs=self.inputs, output=self.output, compatible=self.compatible)

    def curvature(self, horizontal, bank):
        raise NotImplementedError

    def limit_apex(self, speed, **forces):
        return speed


class Reference(LateralLaw):
    def curvature(self, horizontal, bank):
        return horizontal


class Projected(LateralLaw):
    def curvature(self, horizontal, bank):
        return horizontal * np.cos(bank)


class Bounded(Projected):
    """Apply a one-sided feasibility limit after the projected apex iterations."""

    def limit_apex(
        self,
        speed,
        *,
        normal_static,
        normal_gain,
        lateral_static,
        lateral_gain,
        friction,
        exponent,
        reference_load,
        minimum_load,
        weight,
    ):
        if not 0.0 <= exponent <= 1.0 or not 0.0 < minimum_load <= weight or not reference_load > 0.0:
            raise ValueError("Unsupported lateral force domain")
        arrays = np.broadcast_arrays(
            *(
                np.asarray(x, float)
                for x in (speed, normal_static, normal_gain, lateral_static, lateral_gain, friction)
            )
        )
        v, base, lift, bias, demand, mu = arrays
        if (
            v.ndim != 1
            or not v.size
            or v.shape != np.shape(speed)
            or not np.isfinite(arrays).all()
            or not np.isfinite([reference_load, minimum_load, weight]).all()
            or np.any(mu <= 0.0)
            or np.any(v < 0.0)
            or np.any(demand < 0.0)
        ):
            raise ValueError("Invalid lateral force inputs")

        def margin(z):
            load = base + lift * z
            capacity = mu * load * (load / reference_load) ** (-exponent)
            value = capacity - abs(demand * z - bias)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite lateral force balance")
            return value

        high = v * v
        load = base + lift * high
        tol = 64 * np.finfo(float).eps * np.maximum(weight, load)
        if np.any(base < minimum_load) or np.any(load < minimum_load - tol):
            raise ValueError("Apex violates the normal load floor")
        if np.any(margin(0.0) < 0.0):
            raise ValueError("No feasible zero-speed origin for this bank")
        active = margin(high) < -tol
        if not active.any():
            return speed

        # On positive loads the margin is concave in squared speed, so its
        # nonnegative set is an interval containing zero. Keep the feasible end.
        base, lift, bias, demand, mu = (a[active] for a in (base, lift, bias, demand, mu))
        upper = high[active]
        lower = np.zeros_like(upper)
        for _ in range(64):
            mid = lower + 0.5 * (upper - lower)
            ok = margin(mid) >= 0.0
            lower = np.where(ok, mid, lower)
            upper = np.where(ok, upper, mid)
            if np.all(np.nextafter(lower, upper) >= upper):
                break
        # Round toward the feasible endpoint after taking the square root.
        limited = np.nextafter(np.sqrt(lower), 0.0)
        if (limited <= 0.0).any() or np.any(margin(limited * limited) < -tol[active]):
            raise ValueError("No verified positive lateral force limit")
        result = v.copy()
        result[active] = limited
        return result


DEFAULT_LATERAL = "reference/1"
LAWS = (
    Reference(
        "reference",
        1,
        "Empirical",
        "k_lat = k_horizontal",
        "Horizontal centripetal acceleration. The existing normal load includes bank.",
        "The horizontal term in lateral tyre demand omits cos(bank).",
        "Existing single-car QSS. No evidence that this reproduces every in-game force.",
        ("zero-bank identity", "five-step recurrence", "fixed full-track regression"),
        ("F1 25 Steam 1.27, numerical regression only",),
        ("VTF F1 2025, F1 2026 and F2 2025 on the reference set",),
    ),
    Projected(
        "projected",
        1,
        "Experimental",
        "k_lat = k_horizontal cos(bank)",
        "Project centripetal acceleration onto a locally banked planar road.",
        "No suspension, coupled grade or new normal model. Five apex iterations remain.",
        "Point-mass analytical cases. Other profiles are exploratory. No production export.",
        ("banked force balance", "zero-bank identity", "five-step recurrence", "held-out circuit sensitivity"),
    ),
    Bounded(
        "bounded",
        1,
        "Experimental",
        "k_lat = k_horizontal cos(bank), then limit speed by available lateral force",
        "Concave force reserve in squared speed. Positive load and feasible origin.",
        "The one-sided limit cannot raise a conservative result. No combined-slip or suspension guarantee.",
        "Single-car diagnostic profiles only. No package generation or promotion.",
        (
            "analytical limiting speed",
            "adverse-bank control",
            "load sensitivity",
            "force reserve",
            "zero-bank regression",
        ),
    ),
)
LATERAL_IDS = tuple(law.key for law in LAWS)


def lateral_law(key: str = DEFAULT_LATERAL) -> LateralLaw:
    for law in LAWS:
        if key == law.key:
            return law
    raise ValueError(f"Unknown lateral model {key!r}")
