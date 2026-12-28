"""Local TRN crossfall in F1 world XYZ (Y is up, positive XZ turn is right)."""
import numpy as np
from ...core.geometry import upward_surface_bank

# Material categories returned by a classified terrain query.
KIND_ROAD, KIND_KERB, KIND_RUNOFF = 1, 2, 3


def native_racing_frame(points, normals, racing_line, limits):
    """Rebase signed authored bounds onto the lane in the horizontal metres used by the OCP."""
    offset = np.where(np.isfinite(racing_line), racing_line, 0.)[:, None]
    span = np.hypot(normals[:,0], normals[:,2])[:, None]
    if np.any(span < 1e-8):
        raise ValueError('Degenerate horizontal gate normal')
    return (points+normals*offset, normals/span,
            {name: None if value is None else (value-offset)*span for name,value in limits.items()})


class GateSurfaceSampler:
    """Height/normal adapter for gate moves against a classified road source."""
    def __init__(self, source):
        self.source = source

    def query(self, xz, ref_y):
        return reference_floor(self.source, np.column_stack((xz[:,0], ref_y, xz[:,1])), classified=True)


def reference_floor(terrain, points, *, classified=False):
    """Resolve the closest plausible floor, including a check for competing decks."""
    return _floor_with_kind(terrain, points, classified=classified)[:3]


def _floor_with_kind(terrain, points, *, classified):
    """Keep the material of the same selected triangle as the height and normal."""
    xz, y = points[:, [0, 2]], points[:, 1]
    query = getattr(terrain, 'query_surface', None) or terrain.query
    result = query(xz, ref_y=y, window_y=1.5)
    height, up, hit = result[0], result[1], result[-1]
    hit = np.asarray(hit, bool) & np.isfinite(height) & (np.abs(height-y) <= 1.5)
    kind = result[2] if len(result) == 4 else None
    if classified and kind is not None:
        hit &= np.isin(kind, (KIND_ROAD, KIND_KERB, KIND_RUNOFF))
    uncertain = np.flatnonzero(hit & (np.abs(height-y) > .25))
    for sign in (-1, 1):
        if len(uncertain):
            other = query(xz[uncertain], ref_y=y[uncertain]+sign*1.5, window_y=3.)
            competing = (other[-1] & (np.abs(other[0]-y[uncertain]) <= 1.5)
                         & (np.abs(other[0]-height[uncertain]) > .45))
            hit[uncertain[competing]] = False
    return height, up, hit, kind


def _kerb_support(source, points, tangent, height, valid, kind):
    """Estimate QSS crossfall across a car-width section on a classified kerb.

    The grid is shared by cars. Sample a range of offsets near the nominal
    half-track, without claiming to know the loaded tyre patches. Preserve a
    real side-to-side height difference even on a horizontal kerb triangle.
    """
    rows = np.flatnonzero(valid & (np.asarray(kind) == KIND_KERB))
    if not len(rows):
        return rows, np.empty(0)
    t = tangent[rows]
    right = np.column_stack((-t[:, 2], np.zeros(len(rows)), t[:, 0]))
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    # 4 cm transverse spacing, as in trn_ribbon's kerb continuity check.
    # Walk out from the measured deck independently at every station.
    step = .04
    offsets = np.arange(1, 21) * step
    distances = np.array([-1., 1.])[:, None] * offsets
    centers = points[rows].copy()
    centers[:, 1] = height[rows]
    probes = centers[:, None, None, :] + right[:, None, None, :] * distances[None, :, :, None]
    y, _, hit, material = _floor_with_kind(source, probes.reshape(-1, 3), classified=True)
    if material is None:
        return rows[:0], np.empty(0)
    shape = probes.shape[:-1]
    y = np.asarray(y).reshape(shape)
    dy = np.diff(y, axis=2, prepend=np.broadcast_to(centers[:, 1, None, None], shape[:2]+(1,)))
    # Stop on either side at the first void, non-paved hit or step steeper
    # than 1:1. Never bridge the gap to a road on the far side.
    continuous = np.logical_and.accumulate((hit.reshape(shape) & (abs(dy) <= step)).all(axis=1), axis=1)
    road = (np.asarray(material).reshape(shape) == KIND_ROAD).any(axis=1)
    pairs = continuous & road & (offsets >= .64)
    supported = pairs.sum(axis=1) >= 2
    slope = (y[supported, 1] - y[supported, 0]) / (2 * offsets)
    return rows[supported], np.arctan(np.nanmedian(np.where(pairs[supported], slope, np.nan), axis=1))


def measure_surface(points_xyz, tangent_xyz, trn_source, *, qss_support=False, keep_source=False, loader=None):
    """Measure the local floor under each point with its own Y deck reference.

    An unavailable or ambiguous measurement has bank_valid=False. Its zero
    crossfall is a numerical fallback for QSS, never evidence of a flat road.
    """
    points = np.asarray(points_xyz, dtype=float)
    tangent = np.asarray(tangent_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or tangent.shape != points.shape:
        raise ValueError('TRN banking requires matching XYZ positions and tangents')
    if not np.isfinite(points).all():
        raise ValueError('TRN banking requires finite XYZ positions')
    n = len(points)
    height = np.full(n, np.nan)
    up = np.zeros_like(points)
    up[:, 1] = 1.
    valid = np.zeros(n, bool)
    kind = None
    source = trn_source.source if isinstance(trn_source, GateSurfaceSampler) else trn_source
    error = None
    try:
        if source is not None and not hasattr(source, 'query_surface') and not hasattr(source, 'query'):
            if loader is None:
                raise ValueError("Provide a classified terrain query or loader")
            source = loader(source)
        if source is not None:
            floor_y, floor_up, floor_valid, kind = _floor_with_kind(source, points, classified=True)
            if (np.shape(floor_y) != (n,) or np.shape(floor_valid) != (n,)
                    or np.shape(floor_up) != (n, 3)):
                raise ValueError('TRN response does not match the requested XYZ stations')
            height, up, valid = floor_y, floor_up, floor_valid
        elif trn_source is not None:
            error = 'TRN unavailable'
    except Exception as exc:
        error = str(exc)
    up = np.asarray(up, float)
    up = np.where(up[:, 1:2] < 0, -up, up)
    raw_bank, normal_valid = upward_surface_bank(tangent, up)
    valid = np.asarray(valid, bool) & np.isfinite(height) & normal_valid
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    result = dict(surface_up_xyz=np.where(valid[:, None], up, [0., 1., 0.]),
                  surface_y=np.where(valid, height, np.nan), bank_valid=valid,
                  banking_rad=np.where(valid, raw_bank, 0.), bank_error=error)
    if keep_source and valid.any():
        # Hand off the same decoded TRN for the footprint check in this run.
        result['_trn_source'] = source
    if qss_support:
        result.update(qss_banking_rad=result['banking_rad'].copy(), kerb_support_valid=np.zeros(n, bool))
        if kind is not None and valid.any():
            try:
                indices, angles = _kerb_support(source, points, tangent, height, valid, kind)
                result['qss_banking_rad'][indices] = angles
                result['kerb_support_valid'][indices] = True
            except Exception as exc:
                # Optional lateral samples cannot invalidate the centre measurement.
                result['kerb_support_error'] = str(exc)
    return result
