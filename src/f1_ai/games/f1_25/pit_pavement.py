"""Identify paved pit support by shared 3-D TRN edges, before ray queries."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .terrain import RUNOFF_CODES

PAVEMENT = tuple(sorted(RUNOFF_CODES & {"DDT+", "DDTC", "SDTE", "DTAC"}))
MAX_GRADE = 0.16


def connected_pavement(triangles, codes, hard):
    """Mark runoff faces connected by full, oppositely wound edges to a hard deck.

    No vertex welding. A crack, a point contact or a coincident boundary on
    another level cannot establish connectivity. Keep ambiguous edges closed.
    """
    paved = np.isin(codes, PAVEMENT)
    result = np.zeros(len(codes), bool)
    if not paved.any():
        return result
    ids = np.flatnonzero(paved | np.isin(codes, hard))
    tri = triangles[ids].astype(float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ids = ids[(n[:, 1] > 0) & (np.hypot(n[:, 0], n[:, 2]) <= MAX_GRADE * n[:, 1])]
    del tri, n
    seed = ~paved[ids]
    if not seed.any() or seed.all():
        return result
    xyz = np.ascontiguousarray(triangles[ids]).reshape(-1, 3)
    xyz[xyz == 0] = 0  # Canonical signed zero.
    key = np.dtype((np.void, xyz.itemsize * 3))
    _, v = np.unique(xyz.view(key).ravel(), return_inverse=True)
    a = v.reshape(-1, 3).astype(np.int32)
    b = a[:, [1, 2, 0]]
    forward = (a < b).ravel()
    edges = np.minimum(a, b).astype(np.int64) << 32
    edges |= np.maximum(a, b)
    order = np.argsort(edges.ravel())
    ordered = edges.ravel()[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1], True])
    pair = starts[:-1][np.diff(starts) == 2]
    i, j = order[pair], order[pair + 1]
    opposite = forward[i] != forward[j]
    i, j = i[opposite] // 3, j[opposite] // 3
    graph = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(len(ids), len(ids)))
    count, group = connected_components(graph, directed=False)
    anchored = np.zeros(count, bool)
    anchored[group[seed]] = True
    result[ids] = anchored[group] & ~seed
    return result


def road_planes(probes, heights, centre, valid, tolerance):
    """Fit y = sx*x + sz*z + y0 to the unchanged 15 floor rays and centre."""
    xy = np.vstack((probes, [0., 0.]))
    design = np.column_stack((xy, np.ones(len(xy))))
    y = np.column_stack((heights, centre))
    # Missing rays never certify an exemption.
    plane = np.where(valid[:, None], y, 0.) @ np.linalg.pinv(design).T
    grade = np.hypot(plane[:, 0], plane[:, 1])
    residual = np.max(np.abs(y - plane @ design.T), axis=1)
    return plane, valid & (grade <= MAX_GRADE) & (residual <= tolerance)


def raised_hits(triangles, half, floor, plane, tolerance, box_test):
    """Test the part inside the XZ footprint against the local grade.

    In body coordinates the origin is shifted forward and up from the
    reference. The caller has already selected a strict box hit. Shear Y
    by the fitted slope, then use a box extending from the tolerance to
    above the highest vertex. Never discard an independent barrier face.
    """
    shifted = triangles.copy()
    shifted[:, :, 1] -= (plane[:, None, 0] * shifted[:, :, 0] +
                         plane[:, None, 1] * shifted[:, :, 2] +
                         (plane[:, 2] - floor)[:, None])
    upper = np.maximum(shifted[:, :, 1].max(1), tolerance) + 1.
    shifted[:, :, 1] -= ((upper + tolerance) / 2)[:, None]
    bounds = half.copy()
    bounds[:, 1] = (upper - tolerance) / 2
    return box_test(shifted, bounds)


ASPHALT = ("SDT+", "PDT+", "MKNG")


def follows_bank(surface, points, right, tangent, probes, tyres, tolerance, max_step):
    """Certify a smooth cross slope with a plane independent of the tyre.

    Re-trace all witnesses without seam inference. The wheel's own regression
    cannot be used to erase an abrupt step or to establish the bank angle.
    """
    offsets = np.vstack((probes, [0., 0.]))
    body = (points[:, None] + right[:, None] * offsets[None, :, 0, None]
            + tangent[:, None] * offsets[None, :, 1, None])
    xyz = np.concatenate((body, tyres), axis=1)
    y, codes, ok = surface.ground_hit(xyz, infer_seams=False)
    direct = (ok & np.isin(codes, ASPHALT)).reshape(xyz.shape[:2]).all(1)
    h = y.reshape(xyz.shape[:2])
    design = np.column_stack((offsets, np.ones(len(offsets))))
    observations = h[:, :len(offsets)]
    plane = np.where(direct[:, None], observations, 0.) @ np.linalg.pinv(design).T
    fit = np.max(np.abs(observations - plane @ design.T), axis=1)
    cross, along, intercept = plane.T
    valid = (direct & (fit <= tolerance) & (np.abs(cross) > MAX_GRADE)
             & (np.abs(along) <= MAX_GRADE) & (1. / np.hypot(1., cross) >= .9))
    delta = tyres - points[:, None]
    slope = cross[:, None] * right + along[:, None] * tangent
    residual = h[:, len(offsets):] - intercept[:, None] - np.einsum("ijk,ik->ij", delta, slope)
    return (valid & (np.max(np.abs(residual), axis=1) <= .015)
            & (np.ptp(residual, axis=1) <= max_step + 1e-6))
