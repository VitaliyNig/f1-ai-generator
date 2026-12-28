"""Empirical F2 response for VP generation, separate from the VTF car physics.

The F2 VP families share a single non-hybrid powertrain. Group IDs distinguish
headers, but paired EA rows do not support separate ERS or DRS behaviour.
"""
import math


_PACKAGES = frozenset(f'f2_{year}_vehicle_package' for year in (2024, 2025, 2026))
FAST_EXPONENT = 1.15
WET_DRAG = 1.26


def supports(package: str) -> bool:
    """Only enable this calibration for the three measured F2 packages."""
    return package in _PACKAGES


def vp_atmosphere(pressure: float) -> tuple[float, float]:
    """Return one VP density ratio for lift and drag, and an ICE multiplier.

    An empirical transition for the low-pressure end of the VP samples.
    Only Mexico and Las Vegas fall below .915 in the shipped layouts.
    This is not a measured turbo map.
    """
    if not math.isfinite(pressure) or not 0.5 <= pressure <= 1.2:
        raise ValueError('VP pressure ratio must be finite and in [0.5, 1.2]')
    if pressure >= .915:
        return pressure, 1.
    if pressure <= .895:
        return .905, .994
    # Both curves meet the neighbouring branches with continuous slopes.
    t = (.915 - pressure) / .020
    density = pressure + .010 * t * t
    return density, 1. - .006 * t * t * (3. - 2. * t)


def f2_row_response(tyre: int, grip: float, difficulty: float) -> tuple[float, float, float]:
    """Return absolute grip and multipliers for braking efficiency and ICE power.

    Apply wet drag separately on Main. Do not apply a second F1 tyre penalty.
    """
    if not (math.isfinite(grip) and grip > 0.0 and math.isfinite(difficulty)):
        raise ValueError('Invalid F2 VP grip or difficulty')
    d = min(1.0, max(0.0, difficulty))
    damp = min(0.5, max(0.0, 1.0 - grip))
    loss = 1.0 - d
    # Anchor d=1, grip=1 to the measured car. The low-difficulty penalty
    # decreases as grip falls. Damp tyres still need a separate drag row:
    # slowing the car via reduced lateral grip alone biases the lap time.
    low = 0.605 + 0.18 * damp
    high = 1.0 + (0.03 * damp if tyre == 1 else 0.0)
    scale = low * loss + high * d
    brake = 1.0 - loss * (0.17 + 0.36 * damp)
    power = 1.0 - 0.08 * loss
    return grip * scale, brake, power
