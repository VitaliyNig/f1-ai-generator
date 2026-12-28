"""A continuous XYZ displacement bound for matching closed native waypoint strips."""
import numpy as np


def geometry(gates, ids):
    rows = [gates[i] for i in ids]
    points = np.array([[float(g.find('position').get(c)) for c in 'xyz'] for g in rows])
    normals = np.array([[float(g.find('normal').get(c)) for c in 'xyz'] for g in rows])
    lengths = {}
    for i, gate in enumerate(rows):
        for w in gate.findall('waypoints/waypoint'):
            name = w.get('type')
            if name == 'racing_line':
                continue
            if name not in lengths:
                lengths[name] = np.full(len(rows), np.nan)
            lengths[name][i] = float(w.get('length'))
    return {name: points + normals * values[:,None] for name,values in lengths.items()}


def per_gate(original, candidate):
    """Bound both polylines, including old corners between two new gate samples.

    Map each new knot to the nearest point of its two incident old segments.
    Match linearly in old arc length along each new segment. The difference
    of the paired XYZ curves is linear between matched knots so its maximum
    norm occurs at an endpoint or an intervening old knot.
    """
    errors = None
    if original.keys() != candidate.keys():
        raise ValueError('The set of measured gate boundaries changed.')
    for name,p in original.items():
        q = candidate[name]
        valid = np.isfinite(p).all(axis=1)
        if not np.array_equal(valid,np.isfinite(q).all(axis=1)):
            raise ValueError('Measured boundary points changed for '+name)
        n = len(p)
        if errors is None:
            errors = np.zeros(n)
        # A missing side at one gate must never link its two neighbours.
        seg = np.roll(p,-1,axis=0)-p
        length = np.linalg.norm(seg,axis=1)
        good = valid & np.roll(valid,-1) & (length > 1e-10)
        along = np.zeros(n)
        distance = np.where(valid,np.linalg.norm(q-p,axis=1),0.)
        for direction in (1,-1):
            edge = seg if direction==1 else -np.roll(seg,1,axis=0)
            scale = length if direction==1 else np.roll(length,1)
            usable = good if direction==1 else np.roll(good,1)
            fraction = np.clip(np.divide(np.sum((q-p)*edge,axis=1),scale*scale,
                               out=np.zeros(n),where=usable),0.,1.)
            d = np.linalg.norm(q-(p+fraction[:,None]*edge),axis=1)
            # Endpoints of a partial strip stay anchored; sliding a terminal
            # point along its only segment would silently remove measured geometry.
            better = usable & good & np.roll(good,1) & (d < distance)
            along[better] = direction*fraction[better]*scale[better]
            distance[better] = d[better]
        errors = np.maximum(errors,distance)
        # Relative old stations of the two ends of each new segment, unwrapped at the seam.
        start, end = along, length+np.roll(along,-1)
        new_edge = np.roll(q,-1,axis=0)-q
        ordered = good & (end > start+1e-10)
        span_error = np.where(good & ~ordered, np.inf,0.)
        for station, vertex in ((np.zeros(n),p),(length,np.roll(p,-1,axis=0))):
            inside = ordered & (station > start) & (station < end)
            t = np.divide(station-start,end-start,out=np.zeros(n),where=inside)
            d = np.linalg.norm(q+t[:,None]*new_edge-vertex,axis=1)
            span_error = np.maximum(span_error,np.where(inside,d,0.))
        errors = np.maximum(errors,np.maximum(span_error,np.roll(span_error,1)))
    if errors is None:
        raise ValueError('Missing measured route boundaries.')
    return errors
