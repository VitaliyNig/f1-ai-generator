"""Anonymous, descriptive AI contact counts for an existing qualifying comparison.

All cutoffs here are conservative review filters. They are not game rules, fault
attribution, proof of lap validity, or estimates of the effect of an AISpline.
Only bounded COLL records and temporary local motion windows are retained.
"""
import numpy as np


_MAX_EVENTS = 512
_MAX_SPOTS = 1024
_MAX_LOCAL_FRAMES = 8192
_ROLES = {(3, 3): 'out_out', (1, 3): 'out_flying', (2, 3): 'out_in',
          (1, 1): 'flying_flying', (1, 2): 'flying_in', (2, 2): 'in_in'}
_INVALID = (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, FloatingPointError)


def collect(state, t, frame, pair):
    """The first two payload bytes are slots in both supported packet formats."""
    events = state.setdefault('collisions', [])
    if len(events) < _MAX_EVENTS:
        events.append((t, frame, tuple(sorted(pair))))
    else:
        state['collision_overflow'] = True


def _active(d, span, car):
    rows = d['lap'][span, car]
    status = d[7][span, car]
    return (d['valid'][span] & (rows['pitStatus'] == 0) & (rows['pitLaneTimerActive'] == 0)
            & (rows['driverStatus'] != 0) & (rows['resultStatus'] == 2)
            & (status['pitLimiterStatus'] == 0) & (status['networkPaused'] == 0))


def _xyz(d, span, car):
    rows = d[0][span, car]
    return np.column_stack([rows['worldPosition' + key] for key in 'XYZ']).astype(float)


def _contact(d, cars, t, frame, context):
    """Require coverage on both sides. A transition in driverStatus has no single role."""
    times = d['times']
    lo = int(np.searchsorted(times, t, side='left')) - 1
    hi = int(np.searchsorted(times, t, side='right'))
    span = slice(lo, hi + 1)
    if (lo < 0 or hi >= len(times) or not d['frames'][lo] <= frame <= d['frames'][hi]
            or np.diff(times[span]).max() > .1):
        raise ValueError('stale contact')
    if not all(_active(d, span, car).all() for car in cars):
        if not d['valid'][span].all():
            raise ValueError('unaligned contact')
        return None
    length = context(cars, times[lo], times[hi])
    roles, positions, distances = [], [], []
    for car in cars:
        rows = d['lap'][span, car]
        role = rows['driverStatus']
        roles.append(int(role[0]) if np.ptp(role) == 0 else -1)
        xyz = _xyz(d, span, car)
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        if not np.isfinite(xyz).all() or np.any(steps > 130 * np.diff(times[span]) + .2):
            raise ValueError('motion jump')
        positions.append(np.array([np.interp(t, times[span], axis) for axis in xyz.T]))
        # Out laps can be negative and share a lap number with a subsequent flying lap.
        distance = float(rows['lapDistance'][0])
        if not -length - 20 <= distance <= length + 20:
            raise ValueError('bad station')
        distances.append(distance)
    delta = positions[0] - positions[1]
    gap = abs((distances[0] - distances[1] + length / 2) % length - length / 2)
    if not (gap <= 20 and abs(delta[1]) <= 2 and .5 <= np.linalg.norm(delta) <= 9):
        raise ValueError('unconfirmed proximity')
    return lo, hi, _ROLES.get(tuple(sorted(roles)), 'unknown'), (positions[0] + positions[1]) / 2


def _section(d, car, lo, hi, sections, hit):
    """Only one observed forward interval strictly enclosing the event is admissible."""
    times = d['times']
    start, stop = np.searchsorted(times, [times[lo] - 25., times[hi] + 25.])
    if stop - start > _MAX_LOCAL_FRAMES:
        return None
    span = slice(start, stop)
    t = times[span]
    xyz = _xyz(d, span, car)
    ok = _active(d, span, car) & np.isfinite(xyz).all(axis=1)
    dt = np.diff(t)
    breaks = np.flatnonzero(~ok[:-1] | ~ok[1:] | (dt > .1) |
                            (np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 130 * dt + .2))
    cut = np.searchsorted(breaks, lo - start)
    left = breaks[cut - 1] + 1 if cut else 0
    right = breaks[cut] + 1 if cut < len(breaks) else len(t)
    t, xyz = t[left:right], xyz[left:right]
    found = None
    for i, section in enumerate(sections):
        if 'start_xyz' not in section:
            continue
        def cross(edge):
            center = np.asarray(section[edge + '_xyz'], dtype=float)
            normal = np.asarray(section[edge + '_tangent_xyz'], dtype=float)[[0, 2]]
            return hit(t, xyz, center, normal, 20.)
        try:
            a, b = cross('start'), cross('end')
        except _INVALID:
            continue
        if a < times[lo] and times[hi] < b:
            if found is not None:
                return None
            found = i, a, b
    return found


def _repeat_sessions(points):
    """Largest distinct-run count within 10 m XZ and 2 m Y of an observed midpoint."""
    if len(points) < 2:
        return 0
    samples = np.asarray(points, dtype=float)
    best = 1
    for _, x, y, z in samples:
        near = ((samples[:, 1] - x)**2 + (samples[:, 3] - z)**2 <= 100.) & (abs(samples[:, 2] - y) <= 2.)
        best = max(best, len(np.unique(samples[near, 0])))
    return best if best >= 2 else 0


class Side:
    """One bounded accumulator for each side. Positions and run ordinals stay private."""
    def __init__(self, sections):
        self.sections = sections
        self.counts = [dict.fromkeys(('sessions', 'contacts', 'unknown', *_ROLES.values()), 0)
                       for _ in sections]
        self.points = [[] for _ in sections]
        self.sessions = self.incomplete = self.contacts = self.unassigned = self.spots = 0

    def observe(self, state, d, context, hit):
        self.sessions += 1
        incomplete = bool(state.get('collision_overflow'))
        last, seen = {}, set()
        for t, frame, cars in sorted(state.get('collisions', ())):
            if (cars[0] == cars[1] or cars[1] >= d['lap'].shape[1]
                    or t < 0 or t > state['session_end']):
                incomplete = True
                continue
            if any(car in state['players'] for car in cars):
                continue
            try:
                obs = _contact(d, cars, t, frame, context)
            except _INVALID:
                incomplete = True
                continue
            if obs is None:
                continue
            previous = last.get(cars)
            last[cars] = t
            if previous is not None and t - previous <= 1.:
                continue
            self.contacts += 1
            lo, hi, role, point = obs
            if not self.sections:
                self.unassigned += 1
                continue
            try:
                a, b = (_section(d, car, lo, hi, self.sections, hit) for car in cars)
                if a is None or b is None or a[0] != b[0]:
                    self.unassigned += 1
                    continue
                # Identity and session context must cover both complete traversals.
                context(cars, min(a[1], b[1]), max(a[2], b[2]))
            except _INVALID:
                self.unassigned += 1
                continue
            i = a[0]
            row = self.counts[i]
            row['contacts'] += 1
            row[role] += 1
            if i not in seen:
                row['sessions'] += 1
                seen.add(i)
            if self.spots < _MAX_SPOTS:
                self.points[i].append((self.sessions, *point))
                self.spots += 1
            else:
                incomplete = True
        self.incomplete += int(incomplete)

    def report(self):
        return dict(sessions=self.sessions, incomplete_sessions=self.incomplete, contacts=self.contacts,
                    unassigned=self.unassigned, segments=[
                        dict(counts, repeat_sessions=_repeat_sessions(points))
                        for counts, points in zip(self.counts, self.points)])
