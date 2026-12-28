"""Vertical deck tolerances and footprint candidate queries."""

import numpy as np

MAX_HEIGHT_M = 0.04
DECK_WINDOW_M = 0.85


def _faces(index, minimum, maximum, cell, bounds=None, *, first_id=0):
    """Enumerate XZ segment / triangle candidate pairs using the TRN bins."""
    lo, hi = np.floor(minimum / cell).astype(int), np.floor(maximum / cell).astype(int)
    if not len(lo):
        return np.empty(0, int), np.empty(0, int)
    tiles = np.column_stack((lo, hi))
    order = np.lexsort(tiles.T[::-1])
    sorted_tiles = tiles[order]
    cuts = np.flatnonzero((sorted_tiles[1:] != sorted_tiles[:-1]).any(axis=1)) + 1
    groups = np.split(order, cuts)
    tiles = sorted_tiles[np.r_[0, cuts]]
    rows, faces = [], []
    for (x, z, end_x, end_z), group in zip(tiles, groups):
        nearby = [index[i, j] for i in range(x, end_x + 1) for j in range(z, end_z + 1) if (i, j) in index]
        if nearby:
            ids = nearby[0] if len(nearby) == 1 else np.unique(np.concatenate(nearby))
            if first_id:
                ids = ids[ids >= first_id]
                if not len(ids):
                    continue
            if bounds is None:
                rows.append(np.repeat(group, len(ids)))
                faces.append(np.tile(ids, len(group)))
            else:
                # Reject disjoint boxes before expanding a dense TRN tile
                # into thousands of repeated row/triangle pairs.
                x0, z0, x1, z1 = bounds[ids].T
                lo_x, lo_z = minimum[group].T
                hi_x, hi_z = maximum[group].T
                which, candidate = np.nonzero(
                    (x1 >= lo_x[:, None])
                    & (x0 <= hi_x[:, None])
                    & (z1 >= lo_z[:, None])
                    & (z0 <= hi_z[:, None])
                )
                rows.append(group[which])
                faces.append(ids[candidate])
    if not rows:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(rows), np.concatenate(faces)
