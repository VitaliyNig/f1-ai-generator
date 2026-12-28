"""Right-handed XYZ coordinates in metres, Y up."""
import numpy as np


def upward_surface_bank(tangent_xyz, surface_up_xyz):
    """Signed angle to the horizontal in a vertical section perpendicular to travel."""
    t = np.asarray(tangent_xyz, dtype=float)
    u = np.asarray(surface_up_xyz, dtype=float)
    horizontal = np.hypot(t[:, 0], t[:, 2])
    right = np.column_stack((-t[:, 2], np.zeros(len(t)), t[:, 0]))
    right /= np.maximum(horizontal[:, None], 1e-12)
    u = np.where(u[:, 1:2] < 0, -u, u)
    valid = (np.isfinite(t).all(axis=1) & np.isfinite(u).all(axis=1)
             & (horizontal > 1e-8) & (u[:, 1] > 1e-8))
    angle = np.arctan2(-np.sum(u * right, axis=1), u[:, 1])
    return np.where(valid, angle, 0.), valid
