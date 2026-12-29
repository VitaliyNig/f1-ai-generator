"""Distance and native knot coordinates on open and closed TrackSpace splines."""

from dataclasses import dataclass

import numpy as np


@dataclass
class KnotAxis:
    points: np.ndarray
    arc: np.ndarray

    @classmethod
    def read(cls, ts, name):
        if len(ts.findall(f"TrackSpaceSpline[@name='{name}']")) != 1:
            raise ValueError(f"Expected a single {name} spline for driver guidance")
        (spline,) = ts.findall(f"TrackSpaceSpline[@name='{name}']")
        points = np.array([[float(v) for v in k.get("position").split(",")] for k in spline])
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

    def project(self, points):
        """Project on all 3D segments including the closing chord."""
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
        return np.array(result), float(max(errors))

    def project_lap(self, points):
        """Require one ordered circuit of maintrack."""
        result, error = self.project(points)
        step = np.diff(np.r_[result, result[0]]) % self.length
        if np.min(step) < .001 or abs(step.sum()-self.length) > .001:
            raise ValueError("Racing waypoints do not follow one ordered TrackSpace lap")
        return result, error
