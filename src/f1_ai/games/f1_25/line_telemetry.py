"""Compare measured AI speed to one VTF reference without modifying the solver."""
import csv
import hashlib
from pathlib import Path

import numpy as np


class CaptureError(ValueError):
    """Stable rejection reason that can be translated by a client."""

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.details = details


def _sha(path):
    with path.open("rb") as stream:
        if stream.seek(0, 2) > 256 << 20:
            raise ValueError("AI CSV exceeds 256 MiB")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()



def require_peloton(peloton, *, all_teams=False):
    """The editor and CLI must never use the numerical test fleet."""
    from . import ocp
    classes = ('f1_2025_vehicle_package', 'f1_2026_vehicle_package', 'f2_2025_vehicle_package')
    for package in classes:
        cars = (peloton or {}).get(package, ())
        if (not cars or len({v.car for v in cars}) != len(cars)
                or any(v.package != package or not v.vtf_source or v.vtf_source == 'synthetic fallback'
                       for v in cars)):
            raise CaptureError('missing_profile', f'Missing or ambiguous VTF data for {package}.', package=package)
    if all_teams:
        from . import dynamics
        _, coverage = dynamics._race_roster(peloton, use_provided_roster=False)
        missing = [f"{category}/{name}" for category, group in coverage.items()
                   for name in group['missing_stock']]
        if missing:
            raise CaptureError('missing_teams', 'The trajectory needs VTF data for ' + ', '.join(missing) + '.', names=', '.join(missing))
    selected = ocp.default_representative_ensemble(peloton)
    if {car.package for _, car in selected} != set(classes):
        raise CaptureError('incomplete_ensemble', 'Incomplete vehicle ensemble for the shared line.')
    return selected


def vehicle(peloton, package, car):
    found = [v for v in peloton.get(package, ()) if v.car == car and v.package == package]
    if len(found) != 1 or not found[0].vtf_source or found[0].vtf_source == 'synthetic fallback':
        raise CaptureError('missing_car', f'Expected exactly one VTF profile for {package}/{car}.', package=package, car=car)
    return found[0]


UDP_FORMULA = {
    'f1_2025_vehicle_package': 0, 'f1_2026_vehicle_package': 13,
    'f2_2024_vehicle_package': 2, 'f2_2025_vehicle_package': 2, 'f2_2026_vehicle_package': 2,
}


def _session_uid(raw):
    value = (raw or '').strip()
    if not value:
        return ''
    try:
        uid = int(value, 16 if value.lower().startswith('0x') else 10)
    except ValueError:
        raise CaptureError('invalid_uid', 'Invalid session_uid in recorded AI data.') from None
    if not 0 <= uid < 2**64:
        raise CaptureError('invalid_uid', 'Invalid session_uid in recorded AI data.')
    return str(uid) if uid else ''


def read_capture(path, length, *, package=None, require_session=False):
    """Select complete AI laps by session and physical car slot, using only in-lap points."""
    if not np.isfinite(length) or not 1 <= length <= 50000:
        raise ValueError("Expected a finite route length of 1 to 50000 m")
    if Path(path).stat().st_size > 256 << 20:
        raise ValueError("AI CSV exceeds 256 MiB")
    sessions, sizes, grouped = set(), set(), {}
    indexed = None
    if package is not None and package not in UDP_FORMULA:
        raise CaptureError('unknown_formula', 'Unknown AI recording category.')
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError("Duplicate CSV column")
        if package is not None and 'formula' not in (reader.fieldnames or ()):
            raise CaptureError('missing_formula', 'AI recording lacks a formula column.')
        for number, row in enumerate(reader):
            if number >= 2_000_000 or None in row:
                raise ValueError("Too many rows or unexpected CSV fields")
            selected = row.get('role') == 'ai' and row.get('quality') == 'candidate_for_review'
            if package is not None and (selected or (row.get('formula') or '').strip()):
                try:
                    actual = float(row.get('formula') or 'nan')
                except ValueError:
                    actual = np.nan
                if actual != UDP_FORMULA[package]:
                    raise CaptureError('wrong_formula', 'Recorded formula differs from the selected vehicle category.')
            if selected or row.get('track_length_m'):
                size = float(row.get('track_length_m') or 0)
                if not np.isfinite(size) or size <= 0. or abs(size/length-1.) > .02:
                    raise CaptureError('wrong_length', 'Recorded length differs from the source line by over two percent.')
            if not selected:
                continue
            if size > 51000:
                raise ValueError('Recorded route is too long')
            sizes.add(size)
            sessions.add(_session_uid(row.get('session_uid')))
            slot = (row.get('car_index') or '').strip()
            if indexed is not None and indexed != bool(slot):
                raise CaptureError('mixed_drivers', 'Do not mix records with and without car_index in one session.')
            indexed = bool(slot)
            driver = int(slot) if slot else (row.get('participant') or '').strip()
            if driver == '' or not row.get('epoch') or not row.get('lap'):
                raise CaptureError('invalid_lap', 'Incomplete AI lap identity.')
            key = driver, int(row['epoch']), int(row['lap'])
            d, v = float(row['distance_m']), float(row['speed_kmh'])
            if not np.isfinite(d) or not np.isfinite(v) or not 0. <= v <= 65535.:
                raise CaptureError('invalid_sample', 'Invalid speed or distance in recorded AI data.')
            if 0. <= d < size:
                if len(grouped) >= 50000 and key not in grouped:
                    raise ValueError("Too many distinct laps")
                grouped.setdefault(key, []).append((d, v))
    if len(sessions) > 1:
        raise CaptureError('mixed_sessions', 'One session_uid per file is required.')
    if require_session and (not sessions or '' in sessions):
        raise CaptureError('missing_uid', 'Independent runs need a nonzero session_uid.')
    if len(sizes) != 1:
        raise CaptureError('ambiguous_length', 'Ambiguous recorded track length.')
    size, = sizes
    laps = {}
    covered = np.zeros(int(np.ceil(size / 5.)), dtype=bool)
    # Match the capture tool's minimum sample count and span after filtering.
    for key, samples in grouped.items():
        if len(samples) < 300:
            continue
        d, v = np.asarray(samples).T
        if np.ptp(d) < .95*size:
            continue
        covered[(d/5.).astype(int)] = True
        laps[key] = d, v
    if not laps:
        raise CaptureError('incomplete_laps', 'No complete AI laps remain after filtering.')
    if covered.mean() < .95:
        raise CaptureError('incomplete_coverage', 'At least 95 percent coverage of the five-metre bins is required.')
    return sessions.pop(), size, laps, float(covered.mean())


def register_laps(seen, uid, laps):
    """Deduplicate within the real UDP session, even across legacy CSV exports."""
    known = seen.setdefault(uid, set())
    if known and type(next(iter(known))[0]) is not type(next(iter(laps))[0]):
        raise CaptureError('mixed_drivers', 'Do not mix records with and without car_index in one session.')
    if not known.isdisjoint(laps):
        raise CaptureError('duplicate_lap', 'The same AI lap occurs in multiple files.')
    known.update(laps)


def _observations(files, stations, speed, length, *, require_session, package, trace=None):
    """One vote per lap per occupied bin. Never infer speed in an unobserved bin."""
    sessions, rows, counted = set(), [], {}
    bins = int(np.ceil(length / 5.))
    for file in files:
        uid, size, laps, _ = read_capture(file, length, package=package,
                                         require_session=require_session or len(files) > 1)
        if uid:
            sessions.add(uid)
        register_laps(counted, uid, laps)
        coverage = np.zeros(bins, dtype=bool)
        for d, v in laps.values():
            # Compare at the recorded fraction of the lap with no fitted shift.
            x = d * (length / size)
            model = np.interp(x, stations, speed, period=length)
            group = np.minimum((x/5.).astype(int), bins-1)
            coverage[group] = True
            order = np.argsort(group)
            ordered = group[order]
            first = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
            last = np.r_[first[1:], len(order)]
            row = np.full((bins, 2), np.nan)
            # Most bins have one sample. Compute medians only where needed.
            row[ordered[first]] = np.column_stack((v, v-model))[order[first]]
            for a, b in zip(first[last-first > 1], last[last-first > 1]):
                indices = order[a:b]
                row[ordered[a]] = np.median(v[indices]), np.median(v[indices]-model[indices])
            if (len(rows)+1)*bins > 8_000_000:
                raise ValueError('Recording exceeds comparison budget')
            rows.append(row)
        if coverage.mean() < .95:
            raise CaptureError('incomplete_coverage', 'At least 95 percent coverage of the five-metre bins is required.')
    if not rows:
        raise CaptureError('missing_data', 'No observations for speed comparison.')
    observed = np.asarray(rows)
    present = np.isfinite(observed[:, :, 0]).any(axis=0)
    actual, error = np.nanmedian(observed[:, present], axis=0).T
    if np.ptp(actual) <= 1.e-6:
        raise CaptureError('flat_profile', 'Constant recorded speed cannot establish agreement.')
    if trace is not None:
        occupied = np.flatnonzero(present)
        trace.update(bin_start_m=(occupied * 5.).tolist(), measured_kmh=actual.tolist(),
                     residual_kmh=error.tolist())
    return dict(clean_laps=len(rows), sessions=sorted(sessions), observed_bins=int(present.sum()),
                total_bins=bins, rms_kmh=float(np.sqrt(np.mean(error**2))),
                mae_kmh=float(np.mean(abs(error))), bias_kmh=float(np.mean(error)))


def compare_samples(live, stations_m, speed_mps, length_m, *, validation=(), package=None, traces=None, progress=None):
    """Speed error against the unchanged baseline, positive if the bots are faster."""
    stations, speed = np.asarray(stations_m, float), 3.6 * np.asarray(speed_mps, float)
    if (not np.isfinite(length_m) or not 1 <= length_m <= 50000. or stations.ndim != 1 or stations.size < 2
            or stations.shape != speed.shape or not np.isfinite(stations).all()
            or not np.isfinite(speed).all() or (speed < 0.).any()
            or stations[0] != 0. or (np.diff(stations) <= 0.).any() or stations[-1] > length_m):
        raise CaptureError('invalid_axis', 'Invalid VTF speed axis.')
    mask = stations < length_m
    stations, speed = stations[mask], speed[mask]
    if stations.size < 2:
        raise CaptureError('invalid_axis', 'Invalid VTF speed axis.')
    if progress:
        progress(0, 0, "Verifying AI recordings")
    if len(live)+len(validation) > 32:
        raise ValueError("Use at most 32 recordings")
    digests = {str(Path(p).resolve()): _sha(Path(p)) for p in (*live, *validation)}
    if len(set(digests.values())) != len(live)+len(validation):
        raise CaptureError('duplicate_hash', 'AI recordings have identical SHA-256 values.')
    if progress:
        progress(0, 0, "Comparing AI training laps")
    data = _observations(live, stations, speed, length_m, require_session=bool(validation), package=package,
                         trace=traces.setdefault('train', {}) if traces is not None else None)
    if validation:
        if progress:
            progress(0, 0, "Checking independent AI laps")
        second = _observations(validation, stations, speed, length_m, require_session=True, package=package,
                               trace=traces.setdefault('validation', {}) if traces is not None else None)
        if set(data['sessions']).intersection(second['sessions']):
            raise CaptureError('session_overlap', 'Independent validation requires a distinct session_uid.')
        data['validation'] = second
    if any(_sha(Path(p)) != h for p, h in digests.items()):
        raise CaptureError('changed_recording', 'A recording changed during comparison.')
    return dict(data, applied=False, axis='lap_fraction', reference_length_m=float(length_m),
                method='observed_5m_median_error', inputs=digests)


def evaluate(before, after, profile, settings, *, live=(), validation=()):
    """Report one explicitly requested native car, never a package mean labelled as a car."""
    from . import line_metrics as LM
    from . import dynamics as VD

    def solve(root):
        geometry = LM.read_aispline_corridor_geometry(root)
        grid = LM.build_qss_grid_with_banking(root, trn_source=settings.get('trn_source'),
                                              normals_3d=geometry['normals'])
        wing = VD.ai_wing_setup(profile.package, settings['wing_setup'])
        solution = VD.solve_qss_3d(
            grid, profile, wing, xmode_map=settings.get('xmode_source'),
            fuel_kg=settings.get('fuel_kg', 40.), barometric_pressure=settings['barometric_pressure'],
            maintrack_spline_pts=settings.get('maintrack_spline_pts'))
        if not np.isfinite(solution.lap_time_s) or solution.lap_time_s <= 0.:
            raise CaptureError('invalid_prediction', 'The vehicle solver returned an invalid lap time.')
        return solution, grid['length_m']

    base, length = solve(before)
    final = base if before is after else solve(after)[0]
    telemetry = compare_samples(live, base.stations_m, base.speed_mps, length, validation=validation,
                                package=profile.package) if live else None
    diff = round(final.lap_time_s - base.lap_time_s, 4)
    return dict(solver='vtf_qss_3d', package=profile.package, car=profile.car, vtf_source=profile.vtf_source,
                lap_base_s=round(base.lap_time_s, 4), lap_s=round(final.lap_time_s, 4),
                lap_delta_s=diff, predicted_no_regression=diff <= 0., telemetry=telemetry)
