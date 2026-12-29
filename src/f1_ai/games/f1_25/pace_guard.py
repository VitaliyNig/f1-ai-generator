"""Direct AISpline pace checks, localised in the native cubic basis.

A legacy warning may survive *only* on identical four-point stencils.
A different phase of the uniform distance grid must never clear a warning
on a segment that has changed. Always re-probe the actual cubic as well.
"""
from __future__ import annotations

import numpy as np

from . import line_metrics as metrics
from . import native_ai_curve as curve
from . import terrain as trn


def supporting_gates(segments):
    """Segment i interpolates i to i+1, with rescaled neighbours i-1 and i+2."""
    return segments | np.roll(segments, -1) | np.roll(segments, 1) | np.roll(segments, 2)


def _exact(points, step=.2, *, with_phase=False, segments=None):
    samples = curve.sample(np.vstack((points[-1:], points, points[:2])), step=step,
                           segments=segments, with_curvature=False)
    tangent = samples['tangent'][:, [0, 2]]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    grid = dict(points_3d=samples['points'], tangent_xz=tangent, segment=samples['segment'] - 1)
    if with_phase:
        grid['native_phase'] = samples['phase'] - 1.
    if segments is not None:
        grid['skipped_stations'] = int(samples['counts'][~segments].sum())
    return grid


def _bezier(points):
    """Native four-control cubics as horizontal Bernstein control polygons."""
    coeff = curve.coefficients(np.vstack((points[-1:], points, points[:2])))
    a, d = curve.evaluate(coeff, 0.), curve.evaluate(coeff, 1.)
    b = a + curve.evaluate(coeff, 0., 1)/3.
    c = d - curve.evaluate(coeff, 1., 1)/3.
    return np.stack((a, b, c, d), axis=1)[:, :, [0, 2]]


def _split(poly):
    left, right = poly[:, 0], poly[:, 3]
    ab, bc, cd = .5*(poly[:, :-1]+poly[:, 1:]).transpose(1, 0, 2)
    a, b = .5*(ab+bc), .5*(bc+cd)
    mid = .5*(a+b)
    return np.concatenate((np.stack((left, ab, a, mid), axis=1),
                           np.stack((mid, b, cd, right), axis=1)))


def _rail_risks(line, rail, normals, side, limit):
    """Bound signed lateral distance on the whole cubic, including the seam.

    The projected distance is dot(rail-line, oriented perpendicular to
    rail derivative) / speed. Every product lies in the convex hull of
    the pairwise control products. Subdivide only ambiguous intervals.
    This is a conservative static planning test at shared native phase.
    """
    tangent = np.diff(rail, axis=1)
    orient = tangent[:, 0, 0]*normals[:, 1] - tangent[:, 0, 1]*normals[:, 0]
    following = np.roll(normals, -1, axis=0)
    end = tangent[:, -1, 0]*following[:, 1]-tangent[:, -1, 1]*following[:, 0]
    failed = (orient*end <= 0.) | ~np.isfinite(orient+end)
    ids = np.flatnonzero(~failed)
    relative = (rail-line)[ids]*(side*np.sign(orient[ids]))[:, None, None]
    boundary = rail[ids]
    for depth in range(13):
        if not len(ids):
            break
        d = np.diff(boundary, axis=1)
        chord = boundary[:, -1]-boundary[:, 0]
        axis = chord/np.maximum(np.linalg.norm(chord, axis=1)[:, None], 1.e-14)
        minimum = np.einsum('ijk,ik->ij', d, axis).min(axis=1)
        speed = np.linalg.norm(d, axis=2)
        projected = (relative[:, :, None, 1]*d[:, None, :, 0]
                     - relative[:, :, None, 0]*d[:, None, :, 1])
        denominator = speed.max(axis=1) if limit >= 0. else minimum
        clear = ((minimum > 1.e-10) &
                 (projected.min(axis=(1, 2)) >= (limit-1.e-7)*denominator))
        bad = ((projected[:, 0, 0] < (limit-1.e-7)*speed[:, 0]) |
               (projected[:, -1, -1] < (limit-1.e-7)*speed[:, -1]))
        failed[ids[bad]] = True
        pending = ~clear & ~failed[ids]
        ids = ids[pending]
        if depth == 12 or not len(ids):
            failed[ids] = True
            break
        boundary = _split(boundary[pending])
        relative = _split(relative[pending])
        ids = np.tile(ids, 2)
    return failed


def planning_risks(geometry, width=1., kerb=.4):
    """Apply the same W planning cap and R/T envelope between native gates.

    W is only an authored waypoint. Sporting decisions require an independent
    paint/contact witness and are never inferred from this projection.
    """
    points = geometry['points']
    normals = geometry['normals']
    line = _bezier(geometry['racing_points'])
    failed = np.zeros(len(line), bool)
    for name in ('white_line', 'racing_limit', 'track_limit'):
        lanes = geometry.get(name)
        if lanes is None or lanes.shape != (len(line), 2) or not np.isfinite(lanes).all():
            return np.ones(len(line), bool)
        limit = -(kerb+.02) if name == 'white_line' else width-.02
        for index, direction in enumerate((-1., 1.)):
            rail = _bezier(points+normals*lanes[:, index, None])
            failed |= _rail_risks(line, rail, normals[:, [0, 2]], direction, limit)
    return failed


class _ApronHits:
    """5 cm tyre witnesses scoped to one solve, bound to the exact input.

    Keep only contacts on paved runoff, not every station. At a knot the
    two samples can have the same phase, so the owning segment is explicit.
    """
    def __init__(self, geometry, terrain, width, grid, contacts, reuse):
        self.terrain = terrain
        self.width = width
        self.signature = self._signature(geometry)
        chunks = [(grid['segment'][ids], grid['native_phase'][ids], codes)
                  for ids, codes in contacts]
        if reuse is not None:
            changed, _, source = reuse
            keep = ~changed[source.segments]
            chunks.append((source.segments[keep], source.phases[keep], source.codes[keep]))
        if chunks:
            self.segments, self.phases, self.codes = (np.concatenate(v) for v in zip(*chunks))
        else:
            self.segments = np.empty(0, int)
            self.phases = np.empty(0, float)
            self.codes = np.empty(0, 'U4')

    @staticmethod
    def _signature(geometry):
        return tuple((v.shape, v.dtype.str, v.tobytes())
                     for v in (geometry['racing_points'], geometry['points']))

    def matches(self, geometry, terrain, width):
        return self.terrain is terrain and self.width == width and self.signature == self._signature(geometry)


def _static_terrain(terrain):
    return trn.has_native_query(terrain)


def _probe(geometry, terrain, width, kerb, *, quick=False, fine=True, stop_on_risk=False,
           remember=None, reuse=None, survey=None, tyres=None):
    p, ref = geometry['racing_points'], geometry['points']
    masks = {key: np.zeros(len(p), bool) for key in ('unsupported', 'raised', 'missing', 'gates')}
    results = []
    masks['planning'] = np.zeros(len(p), bool)
    if not quick and fine:
        try:
            masks['planning'] = planning_risks(geometry, width, kerb)
        except (ValueError, FloatingPointError):
            return masks, results, False
        if stop_on_risk and masks['planning'].any():
            return masks, results, True
    for step in ((1.5,) if quick else (1.5, .2, None, .05) if fine else (1.5, .2, None)):
        probes = {}
        if step is None or step == .05:
            spacing = step or .2
            # Uniform-distance samples change phase when lap length changes.
            # Only exact native cubics have independent sampling counts.
            # On the search path re-use the original counts for identical
            # four-point stencils. The decoded output always runs in full.
            changed = None if reuse is None else reuse[0]
            capture = (step == .05 and survey is not None and _static_terrain(terrain)
                       and (reuse is None or reuse[2] is not None))
            contacts = [] if capture else None
            grid = _exact(p, spacing, segments=changed, with_phase=capture)
            segment = grid['segment']
            counters = {} if remember is not None else None
            audit = metrics._audit_corridor_trn(p, ref, terrain, width, spacing,
                                               probes=probes, grid=grid, sample_counts=counters,
                                               paved_contacts=contacts)
            if counters is not None:
                remember[spacing] = {
                    key: np.bincount(segment, weights=counters[key], minlength=len(p)).astype(int)
                    for key in ('missing_samples', 'paved_edge_samples') if key in counters}
            if reuse is not None:
                skipped = 3*grid['skipped_stations']
                skipped_counts = reuse[1][spacing]
                missing = int(skipped_counts['missing_samples'][~changed].sum())
                if 'paved_edge_samples' in skipped_counts:
                    audit['trn_paved_edge_hits'] += int(skipped_counts['paved_edge_samples'][~changed].sum())
                audit['trn_expected_samples'] += skipped
                audit['trn_checked_samples'] += skipped-missing
                audit['trn_missing_samples'] += missing
                if missing and audit['trn_reason'] is None:
                    audit.update(trn_complete=False, trn_reason='missing_samples')
            if capture and audit['trn_reason'] in (None, 'missing_samples'):
                hits = _ApronHits(geometry, terrain, width, grid, contacts, reuse)
                if len(hits.codes) == audit['trn_paved_edge_hits']:
                    survey['after'] = hits
        else:
            audit = metrics.evaluate_corridor_safety(
                p, ref, geometry['normals'], white_lim_lr=geometry['white_line'],
                racing_lim_lr=geometry['racing_limit'], track_lim_lr=geometry['track_limit'],
                trn_source=terrain, car_half_width_m=width, max_kerb_encroach_m=kerb,
                trn_step_m=step, native_signed=True,
                racing_line_known=np.isfinite(geometry['racing_line']), probes=probes)
            masks['gates'] |= probes['gates']
        results.append(audit)
        if 'segment' in probes:
            for key in ('unsupported', 'raised', 'missing'):
                masks[key][probes['segment'][probes[key]]] = True
            if tyres is not None:
                for key in ('left', 'right'):
                    tyres.setdefault(key, np.zeros(len(p), bool))[probes['segment'][probes[key]]] = True
        if not audit.get('geometry_complete', True) or audit['trn_reason'] not in (None, 'missing_samples'):
            return masks, results, False
        if stop_on_risk and any(np.any(a) for a in masks.values()):
            break
    return masks, results, True


def absolute_check(geometry, terrain, width=1., kerb=.4, *, evidence=None, survey=None):
    """Apply the same four audits to every promoted correction and readback."""
    if survey is not None:
        survey.pop('after', None)
    masks, audits, valid = _probe(geometry, terrain, width, kerb, stop_on_risk=True, survey=survey)
    if not valid or not all(audit['trn_complete'] for audit in audits):
        return 'surface'
    if any(np.any(a) for a in masks.values()):
        return 'corridor'
    if evidence is not None:
        evidence['paved_edge_probes'] = sum(audit.get('trn_paved_edge_hits', 0) for audit in audits)
    return 'accepted'


def source_guard(original, terrain, width=1., kerb=.4, *, cache=None):
    """Reuse only an input audit within a solve on the very same loaded TRN.

    The geometry must match the independent decoder byte for byte. Never
    reuse a candidate audit, another file or a different surface instance.
    """
    if cache is None or not isinstance(terrain, trn.TrnRoadSource):
        return NativeCorridor(original, terrain, width, kerb)
    key = (width, kerb, tuple(original['ids']), tuple(
        (name, value.shape, value.dtype.str, value.tobytes())
        for name, value in sorted(original.items()) if isinstance(value, np.ndarray)))
    prior = cache.get('source')
    if prior is not None and prior.terrain is terrain and cache.get('key') == key:
        return prior
    guard = NativeCorridor(original, terrain, width, kerb)
    cache.update(source=guard, key=key)
    return guard


class NativeCorridor:
    """Hold the input's measured risks for all candidates of this one solve."""

    def __init__(self, original, terrain, width=1., kerb=.4):
        self.original = original
        self.terrain = trn.load_road_source(terrain)
        self.width = width
        self.kerb = kerb
        self.counts = {}
        survey = {}
        self.before, self.audits, self.valid = _probe(original, self.terrain, width, kerb,
                                                      remember=self.counts, survey=survey)
        self.apron = survey.get('after') if self.valid else None
        blocked = (self.before['unsupported'] | self.before['raised'] | self.before['missing']
                   | self.before['planning'])
        self.pinned = supporting_gates(blocked | np.roll(blocked, 1) | np.roll(blocked, -1))
        self.pinned |= self.before['gates']
        if not self.valid:
            self.pinned[:] = True

    def preview(self, x, q, failures=None, tyres=None):
        """Fast coarse filter during search. The final audit is mandatory."""
        g = self.original
        normal = g['normals']
        shift = x[:, None] / np.linalg.norm(normal[:, [0, 2]], axis=1)[:, None]
        points = np.where((x != 0.)[:, None], q - normal * g['racing_line'][:, None], g['points'])
        moved = dict(g, racing_points=q, points=points)
        for key in ('white_line', 'track_limit', 'racing_limit'):
            moved[key] = g[key] - shift
        return self.check(moved, quick=True, failures=failures, tyres=tyres)[0]

    def check(self, candidate, *, quick=False, reuse_exact=False, failures=None, survey=None, tyres=None):
        old = self.original
        if survey is not None:
            survey.clear()
            survey['before'] = self.apron
        if not self.valid or old['ids'] != candidate['ids']:
            return 'surface', {}
        reuse = None
        if reuse_exact and not quick and _static_terrain(self.terrain):
            # Real TrnRoadSource has a fixed classification policy (kinds).
            # Never reuse projections for unknown or stateful samplers.
            changed = np.any(old['racing_points'] != candidate['racing_points'], axis=1)
            changed = changed | np.roll(changed, 1) | np.roll(changed, -1) | np.roll(changed, -2)
            if changed.any() and not changed.all():
                reuse = changed, self.counts, self.apron
        masks, results, valid = _probe(candidate, self.terrain, self.width, self.kerb,
                                      quick=quick, reuse=reuse, survey=survey, tyres=tyres)
        if not valid:
            return 'surface', {}
        # A changed four-point stencil must be clean on its own. The input's
        # warnings remain acceptable only where all four controls are identical.
        moved = np.zeros(len(old['racing_points']), bool)
        for key in ('racing_points', 'points', 'normals', 'racing_line',
                    'white_line', 'track_limit', 'racing_limit', 'run_off', 'wall'):
            a, b = old[key], candidate[key]
            if a is None and b is None:
                continue
            if a is None or b is None or a.shape != b.shape:
                return 'corridor', {}
            moved |= ((a != b) & ~(np.isnan(a) & np.isnan(b))).reshape(len(moved), -1).any(axis=1)
        moved_segments = moved | np.roll(moved, 1) | np.roll(moved, -1) | np.roll(moved, -2)
        # Gate warnings belong to the gate itself, not to its interpolation.
        # Audit stations are spread over the whole lap. Any change of its
        # length moves them, and they may then find a millimetre gap or an edge
        # that the audit of the input stepped over. With four identical
        # controls that finding describes the input, so report it as inherited.
        fresh = {key: mask & (moved if key == 'gates' else moved_segments)
                 for key, mask in masks.items()}
        found = np.zeros(len(moved), bool)
        for key, mask in masks.items():
            found |= mask & ~fresh[key] & ~self.before[key]
        if failures is not None:
            # Segment *indices* in closed Main order. The caller pins a full
            # stencil and solves again, without changing any pass criterion.
            for mask in fresh.values():
                failures.update(np.flatnonzero(mask).tolist())
        # A local gap in the input is never evidence of a safe surface.
        # Only the original, exactly identical four controls may retain it.
        # A moved gap or a failed query invalidates the candidate, even if
        # total misses decrease.
        if np.any(fresh['missing']):
            return 'surface', {}
        for key in ('unsupported', 'raised', 'gates', 'planning'):
            if np.any(fresh[key]):
                return 'corridor', {}
        report = self._report(results, quick=quick)
        if not quick:
            report['unchanged_new_finding_gate_ids'] = np.asarray(old['ids'])[found].tolist()
        return 'accepted', report

    def source_report(self):
        if not self.valid:
            raise ValueError('Incomplete native corridor audit')
        return self._report(self.audits, quick=False)

    def _report(self, results, *, quick):
        old = self.original
        violations = self.before['unsupported'] | self.before['raised'] | self.before['planning']
        inherited = violations | self.before['missing']
        absolute = not any(np.any(m) for m in self.before.values())
        summary = dict(absolute_passed=absolute, scope='lap' if absolute else 'changed_segments',
                       unchanged_missing_segments=int(self.before['missing'].sum()),
                       unchanged_risk_segments=int(inherited.sum()),
                       unchanged_violation_segments=int(violations.sum()),
                       unchanged_gate_warnings=int(self.before['gates'].sum()),
                       unchanged_planning_segments=int(self.before['planning'].sum()),
                       frozen_gates=int(self.pinned.sum()),
                       paved_edge_probes=sum(r.get('trn_paved_edge_hits', 0) for r in results),
                       checked_probes=sum(r['trn_checked_samples'] for r in results),
                       missing_probes=sum(r['trn_missing_samples'] for r in results))
        if not quick:
            summary['unchanged_missing_gate_ids'] = np.asarray(old['ids'])[self.before['missing']].tolist()
            summary['unchanged_segment_gate_ids'] = np.asarray(old['ids'])[inherited].tolist()
            summary['unchanged_violation_gate_ids'] = np.asarray(old['ids'])[violations].tolist()
            summary['unchanged_warning_gate_ids'] = np.asarray(old['ids'])[self.before['gates']].tolist()
            summary['unchanged_planning_gate_ids'] = np.asarray(old['ids'])[self.before['planning']].tolist()
        return summary
