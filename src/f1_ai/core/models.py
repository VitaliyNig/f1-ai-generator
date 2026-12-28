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


class Reference(LateralLaw):
    def curvature(self, horizontal, bank):
        return horizontal


class Projected(LateralLaw):
    def curvature(self, horizontal, bank):
        return horizontal * np.cos(bank)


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
)
LATERAL_IDS = tuple(law.key for law in LAWS)


def lateral_law(key: str = DEFAULT_LATERAL) -> LateralLaw:
    for law in LAWS:
        if key == law.key:
            return law
    raise ValueError(f"Unknown lateral model {key!r}")
