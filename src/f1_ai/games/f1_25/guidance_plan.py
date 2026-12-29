"""Translate the final main route and native VP clocks into driver cue windows.

Distance domains remain distinct. The exported clocks use 5 m on the gate
centres. The rendered line follows the racing waypoints. Markup interpolates by
TrackSpace knot index. Timing margins and modifier bins are authoring heuristics.
"""

from dataclasses import dataclass

import numpy as np

from . import analysis, corner_events, corner_guard, layout_guards, vp_times


@dataclass
class KnotAxis:
    points: np.ndarray
    arc: np.ndarray

    @classmethod
    def read(cls, ts, name):
        if len(ts.findall(f"TrackSpaceSpline[@name='{name}']")) != 1:
            raise ValueError(f"Expected a single {name} spline for driver guidance")
        points = layout_guards.spline(ts, name)
        if (not 2 <= len(points) <= 50000 or points.shape != (len(points), 3)
                or not np.isfinite(points).all()):
            raise ValueError("Invalid TrackSpace axis for driver guidance")
        if name == "maintrack" and np.linalg.norm(points[0]-points[-1]) > 1.e-6:
            points = np.vstack((points, points[0]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if np.any(np.diff(arc) <= 1.e-6):
            raise ValueError("Ambiguous coincident TrackSpace knots in driver guidance")
        return cls(points, arc)

    @property
    def length(self):
        return float(self.arc[-1])

    def knot(self, distance):
        fraction = np.interp(distance, self.arc, np.arange(len(self.arc))) / (len(self.arc)-1)
        return float(fraction)

    def distance(self, fraction):
        return float(np.interp(fraction*(len(self.arc)-1), np.arange(len(self.arc)), self.arc))

    def project_lap(self, points):
        """3D projection on the closing chord too. Require one ordered circuit."""
        if len(points)*len(self.points) > 20_000_000:
            raise ValueError("Driver guidance projection exceeds the bounded search")
        base, delta = self.points[:-1], np.diff(self.points, axis=0)
        length = np.diff(self.arc)
        result = []
        errors = []
        for point in points:
            phase = np.clip(((point-base)*delta).sum(1)/length**2, 0., 1.)
            distance = np.linalg.norm(point-base-phase[:, None]*delta, axis=1)
            i = int(distance.argmin())
            at = self.arc[:-1] + phase*length
            matches = at[distance <= distance[i]+1.e-6]
            separation = np.abs(matches-at[i])
            if distance[i] > 25. or np.any(np.minimum(separation, self.length-separation) > .01):
                raise ValueError("Main racing waypoint has no unique nearby TrackSpace projection")
            result.append(at[i] % self.length)
            errors.append(distance[i])
        step = np.diff(np.r_[result, result[0]]) % self.length
        if np.min(step) < .001 or abs(step.sum()-self.length) > .001:
            raise ValueError("Racing waypoints do not follow one ordered TrackSpace lap")
        return np.array(result), float(max(errors))


def dry_profile(entries):
    """One vote per car, irrespective of how many dry rows the game provides."""
    rows = [t for head, t in entries if head is not None and not head[0]]
    if not rows:
        raise ValueError("Driver guidance needs dry VP rows for each vehicle")
    speeds = vp_times.speeds(np.asarray(rows, float))*3.6
    if not np.isfinite(speeds).all() or np.min(speeds) <= 0.:
        raise ValueError("Invalid dry VP speed in driver guidance")
    return np.median(speeds, axis=0), len(rows)


def _windows(root, routes):
    """Use native event order. START and END with equal IDs need not be a pair."""
    associations = corner_events.association(root, routes)
    if associations["status"] == "unsupported":
        raise ValueError("Unsupported corner association for driver guidance")
    main = associations["routes"]["track"]
    order = {gid: i for i, gid in enumerate(routes["track"])}
    windows = {}
    for pair in main["spans"]:
        a, b = pair["start"]["index"], pair["end"]["index"]
        if a == b or (a, b) in windows:
            raise ValueError("Driver guidance cannot infer a unique turn from a full-lap or duplicate zone")
        windows[a, b] = []
    for line in root.find("brake_lines"):
        marker = int(line.get("id"))
        if not 0 <= marker < 900:
            continue
        i = order.get(int(line.get("gate_id")))
        if i is None:
            raise ValueError("Main driver cue has no corresponding gate")
        hit = corner_events.query_closed(main, corner_events.native_position(main, i))
        if not hit["inside"]:
            raise ValueError("Unassociated main braking marker in driver guidance")
        zone = hit["start"]["index"], hit["end"]["index"]
        if zone not in windows:
            raise ValueError("Unresolved driver cue zone")
        windows[zone].append((i, marker))
    if not any(windows.values()):
        raise ValueError("No braking zones for driver guidance")
    return windows


def _approach(speed, length, start, span, markers):
    """Find a dry speed trough near a braking reference and the start of the approach.

    All losses pair each car's own approach and minimum. Use the same 250 m
    lookback as the coverage audit. Keep the final partial interval at the seam.
    """
    s = (np.arange(speed.shape[1])+.5)*vp_times.STEP
    relative = (s-start) % length
    rows = np.flatnonzero(relative <= span)
    if not len(rows):
        raise ValueError("Corner too short to sample the final VP grid")
    median = np.median(speed, axis=0)
    near = np.minimum.reduce([abs(relative[rows]-brake) for brake in markers])
    pool = rows[near <= 110.]
    if not len(pool):
        raise ValueError("No VP sample near braking marker")
    apex = int(pool[np.argmin(median[pool])])
    prior = (s[apex]-s) % length
    before = np.flatnonzero(prior <= min(250., length/2))
    peak = int(before[np.argmax(median[before])])
    loss = float(np.median(np.max(speed[:, before], axis=1) - speed[:, apex]))
    # Nearest point on the approach still within 5 km/h of the approach peak.
    plateau = before[(prior[before] <= prior[peak]) & (median[before] >= median[peak]-5.)]
    onset = relative[apex] - prior[plateau].min()
    return float(relative[apex]), float(onset), float(median[apex]), loss


def _merge(intervals, length, gap=40.):
    """Union on a circle, split at the start line for non-wrapping DRL markup."""
    pieces = []
    for start, end in intervals:
        if not 0. < end-start < length:
            raise ValueError("Invalid DRL span")
        a = start % length
        b = a + (end-start)
        pieces.append((a, min(length, b)))
        if b > length + 1.e-7:
            pieces.append((0., b-length))
    merged = []
    for a, b in sorted(pieces):
        if merged and a-merged[-1][1] <= gap:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    if merged and merged[0][0]+length-merged[-1][1] <= gap:
        merged[0][0], merged[-1][1] = 0., length
    if len(merged) == 1 and merged[0] == [0., length]:
        if gap:
            return _merge(intervals, length, 0.)
        raise ValueError("Corner-only DRL would cover an entire lap")
    return merged


def _separate(hints, length):
    """Shorten overlaps at a shared approach without losing any brake reference."""
    hints.sort(key=lambda item: item["first"])
    for i, current in enumerate(hints):
        prev = hints[i-1]
        previous_end = prev["last"] - (length if i == 0 else 0.)
        if current["first"]-previous_end < .3:
            raise ValueError("Overlapping native brake windows in driver guidance")
        current["begin"] = max(current["begin"], previous_end+.2)
    for i, current in enumerate(hints):
        after = hints[(i+1) % len(hints)]["begin"] + (length if i == len(hints)-1 else 0.)
        current["end"] = min(max(current["end"], current["last"]+.05), after-.05)
        if not current["begin"] < current["first"] <= current["last"] < current["end"]:
            raise ValueError("Gear prompt would omit its brake reference")


def derive(root, ts, profiles):
    """One adaptive suggestion per annotated turn containing a main brake."""
    routes, positions = corner_guard.routes(root)
    centres = positions(routes["track"])
    vp_s, vp_length = corner_guard.stations(centres, True)
    main = KnotAxis.read(ts, "maintrack")
    s, error = main.project_lap(analysis.route(root)[0])
    length = main.length
    vp_knots = np.r_[vp_s, vp_length]
    arc = np.r_[s[0], s[0]+np.cumsum(np.diff(np.r_[s, s[0]]) % length)]

    def project(x):
        return float(np.interp(x % vp_length, vp_knots, arc) % length)

    cars = np.array([profile for profile, _ in profiles], float)
    if cars.ndim != 2 or not len(cars) or cars.shape[1] != int(vp_length/vp_times.STEP):
        raise ValueError("Dry VP clocks do not belong to the final main route")
    drl = []
    hints = []
    for (a, b), lines in _windows(root, routes).items():
        span = float((s[b]-s[a]) % length)
        vp_span = (vp_s[b]-vp_s[a]) % vp_length
        start = float(s[a])
        lead = 95.
        if lines:
            lines.sort(key=lambda row: (row[0]-a) % len(s))
            markers = [(vp_s[i]-vp_s[a]) % vp_length for i, _ in lines]
            if max(markers) > vp_span + .001:
                raise ValueError("Brake reference outside its native turn")
            trough, onset, speed, drop = _approach(cars, vp_length, vp_s[a], vp_span, markers)
            anchor = project(vp_s[a]+trough)
            approach = project(vp_s[a]+onset)
            lead = max(lead, (start-approach+length/2) % length-length/2+35.)
            first = float(s[lines[0][0]])
            tail = float((s[lines[-1][0]]-first) % length)
            approach_lead = (first-approach+length/2) % length-length/2
            trough_at = (anchor-start) % length
            from_first = trough_at - (first-start) % length
            begin = first+min(0., from_first)
            end = first+max(tail, from_first)
            hints.append(dict(
                first=begin, last=end, begin=min(begin-45., first-approach_lead-45.),
                end=first+float((s[b]-first) % length), apex_m=anchor,
                brake_ids=[marker for _, marker in lines],
                brake_m=[float(s[i]) for i, _ in lines],
                apex_kph=round(speed, 2), drop_kph=round(drop, 2),
                gear="", modifier="0.9" if drop >= 95. else ("0.95" if drop >= 45. else "1.0"),
            ))
        drl.append((start-lead, start+span+25.))
    _separate(hints, length)
    spans = _merge(drl, length)
    for row in hints:
        row["start"] = main.knot(row.pop("begin") % length)
        row["stop"] = main.knot(row.pop("end") % length)
        row.pop("first")
        row.pop("last")
    display = [(main.knot(a), main.knot(b)) for a, b in spans]
    evidence = dict(vehicles=len(cars), dry_rows=sum(n for _, n in profiles),
                    vp_length_m=float(vp_length), trackspace_m=length, max_projection_m=error,
                    source="per-vehicle dry VP medians at 5 m, final brake markers and racing waypoints")
    return main, display, hints, evidence


def overlay(root, ts, report):
    """Project the verified TM ranges back onto the racing polyline for display only."""
    main = KnotAxis.read(ts, "maintrack")
    line = analysis.route(root)[0]
    stations, _ = main.project_lap(line)
    order = np.argsort(stations)
    at = stations[order]
    points = line[order]

    def position(x):
        return [float(np.interp(x, at, coord, period=main.length)) for coord in points.T]

    display = []
    for start, stop in report["intervals_m"]:
        inside = points[(at > start) & (at < stop)].tolist()
        display.append([position(start), *inside, position(stop)])
    markers = []
    for row in report["gears"]:
        begin = main.distance(row["start"])
        markers.append(dict(position_m=position(begin), gear=row["gear"], modifier=row["modifier"],
                            start_m=begin, apex_kph=row["apex_kph"]))
    return dict(lines_m=display, prompts=markers)
