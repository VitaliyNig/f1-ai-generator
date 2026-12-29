"""Audit of the final speed sweeps over a complete VP Main lap.

Record the most recent measurement per anchor. A repeat only solves the
rows still over budget, so a subset maximum is not the final lap maximum.
"""
import numpy as np


class DeployAudit:
    def __init__(self, car, keys, indices, limit, efficiency, ds):
        self.basis = car.ers_power_basis
        self.limit = limit
        self.efficiency = efficiency
        self.rows = np.asarray(indices, dtype=np.intp)
        self.s = np.cumsum(np.r_[0., ds[:-1]])
        masses = np.array([k[0] for k in keys])
        self.physical = ((masses >= car.base_mass_kg - .001)
                         & (masses <= car.base_mass_kg + car.fuel_capacity_kg + .001))
        self.delivered = np.full(len(keys), np.nan)
        self.required = np.full(len(keys), np.nan)
        self.shortfall = np.zeros(len(keys))
        self.segment = np.zeros(len(keys), dtype=np.intp)
        self.hits = np.zeros(len(keys), dtype=np.intp)
        self.seam = np.zeros(len(keys), dtype=bool)
        self.report = dict(budget_j=limit, basis=self.basis, deploy_efficiency=efficiency,
                           gross_mguk=True, anchors=len(self.rows),
                           mass_in_range=int(self.physical[self.rows].sum()), zero=0)

    def record(self, rows, motor_work, request, delivered=None):
        """Input arrays are mechanical work in J in the selected traction model."""
        if delivered is None:
            delivered = np.sum(motor_work / self.efficiency, axis=1)
        self.delivered[rows] = delivered
        self.required[rows] = np.sum(np.maximum(request, 0.) / self.efficiency, axis=1)
        # Work not covered by the motor envelope is not battery discharge.
        missing = np.maximum(request - motor_work, 0.)
        self.shortfall[rows] = missing.max(axis=1)
        self.segment[rows] = np.argmax(missing, axis=1)
        self.hits[rows] = (missing > .001).sum(axis=1)
        self.seam[rows] = missing[:, -1] > .001

    def pass_complete(self, iteration):
        work = self.delivered[self.rows]
        if not np.isfinite(work).all():
            raise ValueError('Non-finite or incomplete QSS deploy estimate')
        count = int((work > self.limit).sum())
        peak = float(work.max())
        if iteration == 0:
            self.report.update(exceeding_initial=count, remaining_initial=count, peak_initial_j=peak)
        if iteration <= 1:
            self.report.update(remaining_after_one=count, peak_after_one_j=peak)
        self.report.update(rounds=iteration, remaining_final=count, peak_final_j=peak)

    def export(self, target):
        rows = self.rows
        real = self.physical[rows]
        used = self.delivered[rows]
        needed = self.required[rows]
        if not np.isfinite(needed).all():
            raise ValueError('Invalid QSS demand before clipping')
        i = int(rows[self.shortfall[rows].argmax()])
        j = int(self.segment[i])
        worst = float(self.shortfall[i])
        target.update(self.report, remaining_physical=int(np.sum(real & (used > self.limit))),
                      peak_physical_j=float(used[real].max()) if real.any() else None,
                      peak_required_j=float(needed.max()),
                      required_exceeding=int((needed > self.limit + .001).sum()),
                      required_physical=int(np.sum(real & (needed > self.limit + .001))),
                      unmet_peak_j=worst, unmet_segments=int(self.hits[rows].sum()),
                      unmet_last=int(self.seam[rows].sum()),
                      unmet_index=[i,j] if worst > .001 else None,
                      unmet_station_m=float(self.s[j]) if worst > .001 else None)
