"""Read-only comparison of recorded F1 25 qualifying runs.

Inputs per run: samples.csv + summary.json + its original ai-udp-capture/1,
the original capture directly, or F1QUDP01 packets.bin.gz. Bind each run to
one session using the capture .context.json fields, capture_sha256, session_uid and
line_sha256. Paths may repeat for an archive containing several sessions.
The installed mod cannot be authenticated by UDP. Positive gain means faster.
No inferred lap time from speeds, partial times or synthetic classifications.
"""
import argparse
import base64
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from statistics import median
import zlib

import numpy as np

from . import telemetry_layout as T, pace_incidents as incidents


_FORMULAS = {'f1_2025_vehicle_package': 0, 'f1_2026_vehicle_package': 13,
             **{f'f2_{year}_vehicle_package': 2 for year in (2024, 2025, 2026)}}
_VERSION = ('baseline_zip_sha256', 'baseline_erp_sha256', 'line_sha256')
_FRAME = struct.Struct('<dHH')
_HISTORY = struct.Struct('<IHBHBHBB')
_CONDITIONS = ('trackId', 'trackLength', 'sector2LapDistanceStart', 'sector3LapDistanceStart',
               'formula', 'sessionType', 'sessionDuration', 'gameMode', 'ruleSet', 'aiDifficulty',
               'equalCarPerformance', 'weather', 'trackTemperature', 'airTemperature',
               'cornerCuttingStringency', 'surfaceType', 'carDamage', 'collisions', 'tyreTemperature')
_ARRAYS = {0: 'carMotionData', 2: 'lapData', 4: 'participants', 5: 'carSetupData',
           6: 'carTelemetryData', 7: 'carStatusData', 10: 'carDamageData'}


class _Reject(ValueError):
    """A stable, non-identifying exclusion reason for the report."""


def _check(ok, reason):
    if not ok:
        raise _Reject(reason)


def _sha(path):
    with path.open('rb') as src:
        _check(src.seek(0, 2) <= (2 << 30), "oversized_input")
        src.seek(0)
        return hashlib.file_digest(src, 'sha256').hexdigest()


def _unique(items):
    result = {}
    for key, value in items:
        _check(key not in result, "duplicate_key")
        result[key] = value
    return result


def _json(value):
    if isinstance(value, dict):
        return value
    with Path(value).open(encoding="utf-8-sig") as file:
        raw = file.read((8 << 20) + 1)
    _check(len(raw) <= 8 << 20, "oversized_metadata")
    result = json.loads(raw, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
    _check(isinstance(result, dict), 'invalid_metadata')
    return result


def _number(x):
    value = float(x)
    _check(math.isfinite(value), 'nonfinite_value')
    return value


def _vec(x, n=3):
    v = np.asarray(x, dtype=float)
    _check(v.shape == (n,) and np.all(np.isfinite(v)), 'invalid_plane')
    return v


def _corner_report(source):
    """Unwrap a preparation receipt, preserving its final post-alignment hashes."""
    rec = _json(source)
    _check(not ('line_result' in rec and 'e9' in rec), 'invalid_corner_report')
    entry = rec.get('line_result', rec.get('e9', rec))
    _check(isinstance(entry, dict), 'invalid_corner_report')
    model = entry.get('model_report', entry)
    _check(isinstance(model, dict), 'invalid_corner_report')
    doc = model.get('corner_pace', model)
    _check(isinstance(doc, dict), 'invalid_corner_report')
    applied = model.get('applied_line')
    if applied is not None:
        _check(isinstance(applied, dict) and doc.get('racing_xyz_sha256') and
               applied.get('racing_xyz_sha256') == doc['racing_xyz_sha256'], 'corner_geometry_mismatch')
    return doc


def segments_from_report(report, package):
    """Use common world-space sections on both runs. BuildGraph 0 is not UDP 0."""
    doc = _corner_report(report)
    _check(doc.get('schema') == 'race-ai-corner-pace/1' and doc.get('status') == 'modelled',
           'invalid_corner_report')
    _check(doc.get('package', package) == package and package in doc.get('class_deltas_s', {}),
           'corner_package_mismatch')
    length = _number(doc['length_m'])
    old_length = _number(doc['baseline_length_m'])
    _check(length > 0 and old_length > 0, 'corner_length_mismatch')
    gates = doc['gate_ids']
    _check(len(gates) >= 4 and len(set(gates)) == len(gates)
           and all(type(g) is int and g >= 0 for g in gates), 'invalid_corner_gates')
    _check(doc['corners'], 'missing_corners')
    binding = dict(package=package, track_code=doc.get('track_code'), length_m=length,
                   baseline_length_m=old_length, line_sha256=doc.get('line_sha256'),
                   input_line_sha256=doc.get('input_line_sha256'))
    result = []
    seen = set()
    for r in doc['corners']:
        ident = r['id']
        gate = r['gate_id']
        _check(type(gate) is int and gate in gates and isinstance(ident, str) and ident not in seen
               and re.fullmatch(r'(?:B[0-9]+|G[0-9]+(?:[.][0-9]+)?)', ident), 'invalid_corner_id')
        seen.add(ident)
        if ident.startswith('G'):
            _check(ident.split('.')[0] == 'G' + str(gate), 'invalid_corner_id')
        elif 'brake_id' in r:
            _check(ident == 'B' + str(r['brake_id']), 'invalid_corner_id')
        _check(package in r.get('class_deltas_s', {}), 'corner_package_mismatch')
        a, b = _number(r['start_m']), _number(r['end_m'])
        _check(0 <= a < length and 0 <= b < length and (a != b or len(doc['corners']) == 1),
               'invalid_corner_interval')
        section = dict(label=str(r['name']), id=ident, gate_id=gate, from_m=a, to_m=b,
                       binding=binding, predicted_gain_s=-_number(r['class_deltas_s'][package]))
        # In the model exit_delta_s already includes the following straight.
        prediction = r.get('class_metrics', {}).get(package, {})
        if all(prediction.get(k) is not None for k in ('entry_delta_s', 'exit_delta_s', 'carry_delta_s')):
            entry, exit_, carry = (_number(prediction[k]) for k in
                                    ('entry_delta_s', 'exit_delta_s', 'carry_delta_s'))
            _check(abs(entry + exit_ + section['predicted_gain_s']) <= .0002, 'phase_prediction_mismatch')
            section['phase_gains_s'] = dict(entry=-entry, exit=carry - exit_, carry=-carry)
        for key in ('start_xyz', 'start_tangent_xyz', 'end_xyz', 'end_tangent_xyz'):
            section[key] = _vec(r[key]).tolist()
        for edge in ('brake_search', 'apex', 'exit'):
            for suffix in ('_xyz', '_tangent_xyz'):
                if edge + suffix in r:
                    section[edge + suffix] = _vec(r[edge + suffix]).tolist()
        for key in ('start_tangent_xyz', 'end_tangent_xyz'):
            _check(np.linalg.norm(_vec(section[key])[[0, 2]]) > .1, 'invalid_plane')
        result.append(section)
    return result


def _bind_sections(supplied, result, length):
    """Keep lap evidence usable even if an unrelated corner report was supplied."""
    doc = supplied if isinstance(supplied, dict) else None
    try:
        if doc is not None:
            doc = _corner_report(doc)
        sections = segments_from_report(doc, result['package']) if doc is not None else list(supplied)
        if not sections:
            return [], dict(status='not_requested', reasons=[])
        ids = set()
        missing = False
        for i, s in enumerate(sections):
            ident = s.get('id', str(i))
            _check(isinstance(s.get('label'), str) and isinstance(ident, str) and ident not in ids,
                   'invalid_section')
            ids.add(ident)
            if s.get('predicted_gain_s') is not None:
                _number(s['predicted_gain_s'])
            meta = s.get('binding')
            if not meta:
                missing = True
                continue
            _check(meta['package'] == result['package'], 'corner_package_mismatch')
            _check(meta.get('track_code') in (None, result['track']), 'corner_track_mismatch')
            for key in ('length_m', 'baseline_length_m'):
                _check(abs(_number(meta[key]) / length - 1.) <= .02, 'corner_length_mismatch')
            for key, side in (('input_line_sha256', 'before'), ('line_sha256', 'after')):
                actual = meta.get(key)
                if actual is None or result[side]['line_sha256'] is None:
                    missing = True
                else:
                    _check(actual == result[side]['line_sha256'], 'corner_' + side + '_line_mismatch')
        if missing:
            return sections, dict(status='unverified', reasons=['unbound_sections'])
        if doc is not None and result['predicted_gain_s'] is None:
            result['predicted_gain_s'] = -_number(doc['class_deltas_s'][result['package']])
        return sections, dict(status='matched', reasons=[])
    except (_Reject, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as e:
        reason = str(e) if isinstance(e, _Reject) else 'invalid_corner_report'
        return [], dict(status='invalid', reasons=[reason])


def _items(x):
    return list(x) if isinstance(x, (list, tuple)) else ([] if x is None else [x])


def _source(path, context, track, package, sha, capture_resolver=None):
    path = Path(path).resolve()
    if path.is_dir():
        options = [path / f for f in ('samples.csv', 'packets.bin.gz', 'capture.jsonl')
                   if (path / f).is_file()]
        _check(len(options) == 1, 'select_one_recording')
        path, = options
    if context is None:
        candidates = [path.with_suffix('.context.json'), path.parent / 'capture_context.json']
        context = next((p for p in candidates if p.is_file()), None)
    _check(context is not None, 'missing_context')
    meta = _json(context)
    _check(meta.get('track_code') == track and meta.get('package') == package, 'wrong_track_or_package')
    _check(not meta.get('synthetic'), 'synthetic_capture')
    samples = None
    digest = meta.get('capture_sha256')
    if path.suffix.lower() == '.csv':
        samples = path
        with samples.open("rb") as stream:
            _check(stream.seek(0, 2) <= (256 << 20), "oversized_samples")
        summary_path = path.parent / 'summary.json'
        _check(summary_path.is_file(), 'csv_needs_summary_and_original_capture')
        summary = _json(summary_path)
        _check(summary.get('schema') == 'ai-lap-comparison/1' and summary.get('layout_matches_capture')
               and not summary.get('decode_errors'), 'invalid_csv_analysis')
        _declaration(summary.get('declared_context', {}), meta)
        _check(digest in (None, summary.get('capture_sha256')), 'csv_capture_hash_mismatch')
        digest = summary.get('capture_sha256')
        if capture_resolver is not None:
            path = Path(capture_resolver(samples, meta, summary)).resolve()
        else:
            # Never follow an arbitrary path, share or parent reference supplied by CSV metadata.
            reference = Path(meta.get("capture") or summary["capture"])
            _check(not reference.anchor and len(reference.parts) == 1
                   and not any(token in str(reference) for token in ("\\", "/", ":")), "use_sibling_capture")
            path = (samples.parent / reference).resolve()
            _check(path.parent == samples.parent, "use_sibling_capture")
        _check(path.is_file(), 'csv_needs_original_capture')
        if 'samples_sha256' in meta:
            _check(sha(samples) == meta['samples_sha256'], 'csv_hash_mismatch')
    _check(digest and digest == sha(path), 'missing_or_wrong_capture_hash')
    for field in _VERSION[:2]:
        _check(re.fullmatch('[a-f0-9]{64}', str(meta.get(field, ''))), 'missing_version_hash')
    if 'line_sha256' in meta:
        _check(re.fullmatch('[a-f0-9]{64}', str(meta['line_sha256'])), 'invalid_line_hash')
    if 'exe_sha256' in meta:
        digest_exe = meta['exe_sha256']
        _check(isinstance(digest_exe, str) and re.fullmatch('[a-f0-9]{64}', digest_exe), 'invalid_exe_hash')
    uid = int(str(meta['session_uid'])) if 'session_uid' in meta else None
    _check(uid is None or 0 < uid < 2**64, 'invalid_session_uid')
    return dict(raw=path, samples=samples, session_uid=uid, meta=meta, capture_sha256=digest)


def _declaration(declared, meta):
    _check(not declared.get('synthetic'), 'synthetic_capture')
    for field in (*_VERSION, 'track_code', 'package', 'session_uid', 'track_id', 'exe_sha256'):
        if field in declared and field in meta:
            _check(str(declared[field]) == str(meta[field]), 'contradictory_declaration')


def _packets(path, sources):
    if path.suffix.lower() == '.gz':
        with gzip.open(path, 'rb') as f:
            _check(f.read(8) == b'F1QUDP01', 'unsupported_archive')
            while row := f.read(_FRAME.size):
                _, _, size = _FRAME.unpack(row)
                _check(0 < size <= 8192, "invalid_packet_size")
                packet = f.read(size)
                _check(len(packet) == size, 'truncated_archive')
                yield packet
        return
    with path.open(encoding='utf-8-sig') as f:
        header = f.readline(65537)
        _check(len(header) <= 65536, "oversized_metadata")
        head = json.loads(header, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
        _check(head.get('schema') == 'ai-udp-capture/1' and head.get('kind') == 'meta'
               and T.layout_matches(head.get('layout_sha256')), 'unsupported_capture')
        for src in sources:
            _declaration(head.get('declared_context', {}), src['meta'])
            _declaration(head, src['meta'])
            _check(head.get('declared_track', src['meta']['track_code']) == src['meta']['track_code'],
                   'contradictory_declaration')
        while line := f.readline(65537):
            _check(len(line) <= 65536, "oversized_packet_record")
            row = json.loads(line, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
            _check(row.get('kind') == 'packet' and _number(row['elapsed_s']) >= 0, 'bad_packet_record')
            yield base64.b64decode(row['base64'], validate=True)


_dtype = T.dtype


def _history(data, slots):
    _check(len(data) == T.HEADER.size + 7 + 100 * _HISTORY.size + 24, 'bad_history_size')
    slot, count, stints = struct.unpack_from('<3B', data, T.HEADER.size)
    _check(slot < slots and count <= 100 and stints <= 8, 'bad_history_counts')
    return slot, {i + 1: _HISTORY.unpack_from(data, T.HEADER.size + 7 + i * _HISTORY.size)
                  for i in range(count)}


def _read(path, sources, *, budget=None, progress=None):
    if budget is None:
        budget = [1 << 30, 1_500_000]
    wanted = {s['session_uid'] for s in sources}
    states = {}
    for count, data in enumerate(_packets(path, sources)):
        _check(T.HEADER.size <= len(data) <= 8192, "invalid_packet_size")
        budget[0] -= len(data)
        budget[1] -= 1
        _check(min(budget) >= 0, "capture_budget_exceeded")
        if progress and count % 16384 == 0:
            progress(count, 0, "Decoding recorded packets")
        fmt, year, major, minor, version, pid, uid, t, sim, frame, player, secondary = T.HEADER.unpack_from(data)
        if not uid or (None not in wanted and uid not in wanted):
            continue
        if pid not in (*_ARRAYS, 1, 3, 8, 11):
            continue
        _check(T.supported(fmt) and math.isfinite(t), 'unsupported_packet_header')
        build = (fmt, year, major, minor)
        if uid not in states:
            _check(len(states) < 16, "too_many_sessions")
            states[uid] = dict(build=build, packets=defaultdict(dict), players=set(),
                               history={}, classified=(), events=[], session_end=None)
        s = states[uid]
        _check(build == s['build'], 'mixed_build_in_session')
        slots = 22 if fmt == 2025 else 24
        if pid == 11:
            _check(version == 1, 'bad_history_version')
            slot, history = _history(data, slots)
            # Classification re-sends histories with frame zero. Simulation time then
            # capture order, never the largest frame, decides the final validity flags.
            if slot not in s['history'] or t >= s['history'][slot][0]:
                s['history'][slot] = (t, history)
        elif pid == 8:
            _check(version == 1 and len(data) == T.HEADER.size + 1 + slots * 46
                   and 0 < data[T.HEADER.size] <= slots, 'bad_classification')
            count = data[T.HEADER.size]
            s['classified'] = tuple(data[T.HEADER.size + 1 + slot * 46 + 6] for slot in range(count))
            s['classification_time'] = t
        elif pid == 3:
            _check(version == 1 and len(data) == 45, 'bad_event_packet')
            event = data[T.HEADER.size:T.HEADER.size + 4]
            _check(event != b'FLBK', 'flashback')
            if event == b'SEND':
                s['session_end'] = t
            elif event in (b'SCAR', b'RDFL'):
                s['events'].append(t)
            elif event == b'COLL':
                incidents.collect(s, t, frame, data[T.HEADER.size + 4:T.HEADER.size + 6])
        elif not s['classified'] and frame:
            dtype = _dtype(fmt, T.PACKETS[pid])
            _check(version == 1 and len(data) == dtype.itemsize, 'invalid_packet_layout')
            s['players'].update((player, secondary))
            buf = s['packets'][pid]
            if frame in buf:
                _check(buf[frame] == data, 'conflicting_frames')
            else:
                buf[frame] = data
    for src in sources:
        uid = src['session_uid']
        if uid is None:
            candidates = [u for u, s in states.items() if s['packets'].get(2)]
            _check(len(candidates) == 1, 'select_session_uid')
            uid = src['session_uid'] = candidates[0]
        _check(uid in states, 'missing_session')
        src['state'] = states[uid]


def _table(state, pid):
    fmt = state['build'][0]
    buf = state['packets'].pop(pid, None)
    _check(buf, f'missing_packet_{pid}')
    return np.frombuffer(b''.join(buf[i] for i in sorted(buf)), dtype=_dtype(fmt, T.PACKETS[pid]))


def _aligned(state):
    base = _table(state, 2)
    h = base['header']
    frames, times = h['overallFrameIdentifier'], h['sessionTime'].astype(float)
    _check(len(base) > 2 and np.all(np.diff(times) > 0) and
           np.all(np.diff(h['frameIdentifier'].astype('i8')) > 0), 'timeline_reset_or_flashback')
    d = dict(times=times, frames=frames, sim=h['frameIdentifier'], lap=base['lapData'],
             valid=np.ones(len(frames), dtype=bool))
    for pid in (0, 6, 7):
        table = _table(state, pid)
        head = table['header']
        idx = np.minimum(np.searchsorted(head['overallFrameIdentifier'], frames), len(table) - 1)
        for field in ('overallFrameIdentifier', 'frameIdentifier', 'sessionTime'):
            d['valid'] &= head[field][idx] == h[field]
        d[pid] = table[_ARRAYS[pid]][idx]
    for pid in (1, 4, 5, 10):
        tab = _table(state, pid)
        stamps = tab['header']['sessionTime'].astype(float)
        _check(np.all(np.diff(stamps) >= 0), 'context_time_reset')
        d[pid] = (stamps, tab)
    return d


def _csv_match(path, uid, d, fmt):
    """Samples are only a locator. Verify AI rows against the actual per-slot raw trace."""
    seen = np.zeros(d['lap'].shape, dtype=bool)
    frames = {int(f): i for i, f in enumerate(d['frames'])}
    lookups = {pid: np.searchsorted(d[pid][1]['header']['overallFrameIdentifier'],
                                   d['frames'], side='right') - 1 for pid in (1, 4)}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['session_uid'] != str(uid) or r['role'] != 'ai' or r['distance_method'] != 'exact':
                continue
            i = frames.get(int(r['overall_frame']))
            if i is None or not d['valid'][i]:
                continue
            car = int(r['car_index'])
            _check(0 <= car < seen.shape[1], 'csv_wrong_car')
            lap = d['lap'][i, car]
            p = d[4][1]['participants'][lookups[4][i], car]
            context = d[1][1][lookups[1][i]]
            _check(lookups[4][i] >= 0 and p['aiControlled'] == 1
                   and int(r['driver_id']) == p['driverId'] and int(r['team_id']) == p['teamId']
                   and int(r['race_number']) == p['raceNumber'], 'csv_wrong_driver')
            for name, field in (('formula', 'formula'), ('session_type', 'sessionType'),
                                ('track_length_m', 'trackLength'), ('ai_difficulty', 'aiDifficulty'),
                                ('weather', 'weather'), ('equal_performance', 'equalCarPerformance')):
                if r.get(name):
                    _check(lookups[1][i] >= 0 and _number(r[name]) == context[field], 'csv_wrong_conditions')
            _check(not seen[i, car] and int(r['packet_format']) == fmt
                   and int(r['simulation_frame']) == d['sim'][i]
                   and abs(_number(r['session_time_s']) - d['times'][i]) < .002
                   and abs(_number(r['distance_m']) - lap['lapDistance']) < .01
                   and int(r['lap']) == lap['currentLapNum']
                   and int(r['lap_invalid']) == lap['currentLapInvalid']
                   and int(r['driver_status']) == lap['driverStatus']
                   and _number(r['lap_time_ms']) == lap['currentLapTimeInMS']
                   and _number(r['speed_kmh']) == d[6]['speed'][i, car], 'csv_raw_mismatch')
            seen[i, car] = True
    _check(seen.any(), 'csv_no_matching_ai')
    d['csv'] = seen


def _window(series, start, end, gap):
    t, rows = series
    lo, hi = np.searchsorted(t, start, side='right') - 1, np.searchsorted(t, end)
    _check(0 <= lo < hi < len(t) and np.all(np.diff(t[lo:hi + 1]) <= gap), 'context_coverage')
    return rows[lo:hi + 1]


def _finish_geometry(plane):
    plane = plane.get('plane', plane)
    left, right = _vec(plane['left']), _vec(plane['right'])
    direction = (_vec(plane['normal_xz'], 2) if 'normal_xz' in plane
                 else _vec(plane['tangent'])[[0, 2]])
    width = (right - left)[[0, 2]]
    normal = np.array([-width[1], width[0]])
    sign = np.sign(normal @ direction)
    _check(sign and np.linalg.norm(normal) > 1., 'invalid_finish_plane')
    return (left + right) / 2, normal * sign, np.linalg.norm(normal) / 2


def _hit(t, xyz, center, normal, width, near=None):
    # Forward crossing only. Refuse parallel roads, a different level or multiple hits.
    side = (xyz[:, (0, 2)] - center[[0, 2]]) @ normal
    hits = []
    for i in np.flatnonzero((side[:-1] <= 0) & (side[1:] > 0)):
        alpha = -side[i] / (side[i + 1] - side[i])
        pos = xyz[i] + alpha * (xyz[i + 1] - xyz[i])
        at = t[i] + alpha * (t[i + 1] - t[i])
        if (abs(pos[1] - center[1]) <= 4 and np.linalg.norm((pos - center)[[0, 2]]) <= width
                and (near is None or abs(at - near) <= .25)):
            hits.append(float(at))
    _check(len(hits) == 1, 'ambiguous_or_missing_plane_crossing')
    return hits[0]


_METRICS = ('entry_kmh', 'apex_kmh', 'exit_kmh', 'minimum_kmh', 'brake_peak',
            'brake_onset_before_apex_m', 'brake_duration_s', 'throttle_at_apex', 'throttle_at_exit',
            'throttle_duration_s', 'full_throttle_duration_s', 'throttle_onset_after_apex_m')
_PHASES = ('entry', 'exit', 'carry')
_FUEL_SPREAD_KG = .5
_TIGHT_FUEL_KG = .1


def _pedal_seconds(t, pedal, a, b, threshold):
    """Linear threshold crossings between samples, clipped to one continuous interval."""
    i, j = np.searchsorted(t, (a, b))
    knots = np.r_[a, t[i:j], b]
    signal = np.interp(knots, t, pedal)
    lo, hi = np.minimum(signal[:-1], signal[1:]), np.maximum(signal[:-1], signal[1:])
    fraction = np.where(lo >= threshold, 1., 0.)
    crossing = (lo < threshold) & (hi >= threshold)
    fraction[crossing] = (hi[crossing] - threshold) / (hi[crossing] - lo[crossing])
    return float(np.sum(np.diff(knots) * fraction))


def _throttle_profile(values, t, xyz, throttle, start, end, apex, exit_):
    """Only direct telemetry on the lap. No extrapolation across the timing line."""
    if (throttle is None or not np.isfinite(throttle).all() or throttle.min() < 0
            or throttle.max() > 1 or np.ptp(throttle) < .001):
        return
    values['throttle_at_apex'] = float(np.interp(apex, t, throttle))
    values['throttle_at_exit'] = float(np.interp(exit_, t, throttle))
    windows = [(apex, exit_)] if exit_ >= apex else [(apex, end), (start, exit_)]
    if any(a < t[0] or b > t[-1] for a, b in windows):
        return
    if sum(np.count_nonzero((t >= a) & (t <= b)) for a, b in windows) < 2:
        return
    for level, key in ((.05, 'throttle_duration_s'), (.95, 'full_throttle_duration_s')):
        values[key] = sum(_pedal_seconds(t, throttle, a, b, level) for a, b in windows)
    # Already on power at apex is a reading, not an observed onset at 0 m.
    if values['throttle_at_apex'] >= .05:
        return
    arc = np.r_[0., np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    covered = 0.
    for a, b in windows:
        if np.interp(a, t, throttle) >= .05:
            return  # the pedal was open on the other side of a splice
        indices = np.flatnonzero((t > a) & (t <= b))
        pressed = throttle[indices] >= .05
        hits = np.flatnonzero(pressed[:-1] & pressed[1:])
        if len(hits):
            i = indices[hits[0]]
            if i and throttle[i-1] < .05:
                # The same convention as brake onset: first sample of a sustained press.
                values['throttle_onset_after_apex_m'] = float(covered + arc[i] - np.interp(a, t, arc))
            return
        covered += np.interp(b, t, arc) - np.interp(a, t, arc)


def _profile(crossing, t, xyz, speed, brake, start, end, entry, duration, throttle=None):
    """Interpolate speed at measured crossings, not at predicted times.

    The diagnostic interval can cross the timing line. Use only samples from
    this lap. Search for sustained pedal use on the approach from the prior
    apex. Constant controls cannot prove an absence of braking.
    """
    period = end - start
    values = dict.fromkeys(_METRICS)
    values['entry_kmh'] = float(np.interp(entry, t, speed))
    phases = values['phases_s'] = dict.fromkeys(_PHASES)

    def boundary(edge):
        try:
            at = crossing(edge)
        except (KeyError, _Reject):
            return None, None
        offset = float((at - entry) % period)
        if edge == 'exit' and offset == 0 and abs(duration - period) < 1e-6:
            offset = duration
        if not (start <= at <= end and 0 < offset <= duration + 1e-6):
            return None, None
        return at, min(offset, duration)

    apex, to_apex = boundary('apex')
    exit_, to_exit = boundary('exit')
    if apex is not None and exit_ is not None and to_apex > to_exit:
        return values  # both hits are within the window, but their order is impossible
    if apex is not None:
        values['apex_kmh'] = float(np.interp(apex, t, speed))
        phases['entry'] = to_apex
    if exit_ is not None:
        values['exit_kmh'] = float(np.interp(exit_, t, speed))
        phases['carry'] = duration - to_exit
    if apex is None or exit_ is None:
        return values
    phases['exit'] = to_exit - to_apex
    if phases['exit'] > 0:
        _throttle_profile(values, t, xyz, throttle, start, end, apex, exit_)
    inside = (t >= start) & (t <= end)
    core = inside & ((t - entry) % period <= to_exit)
    if np.count_nonzero(core) >= 2:
        values['minimum_kmh'] = min(values['entry_kmh'], values['exit_kmh'], float(speed[core].min()))
    if not np.isfinite(brake).all() or brake.min() < 0 or brake.max() > 1 or np.ptp(brake) < .001:
        return values
    try:
        search = crossing('brake_search')
    except (KeyError, _Reject):
        return values
    approach = (apex - search) % period
    if not start <= search <= end or approach < to_apex or approach >= period:
        return values
    before_apex = (apex - t) % period
    idx = np.flatnonzero(inside & (before_apex <= approach))
    if len(idx) < 3:
        return values
    idx = idx[np.argsort(-before_apex[idx])]
    # Never infer a continuous pedal press over a splice of the two ends of a lap.
    consecutive = np.diff(idx) == 1
    pressed = brake[idx] >= .05
    sustained = pressed[:-1] & pressed[1:] & consecutive
    values['brake_peak'] = float(brake[idx].max())
    values['brake_duration_s'] = round(float(np.diff(t[idx])[sustained].sum()), 5)
    if sustained.any():
        first = int(np.flatnonzero(sustained)[0])
        if first and consecutive[first - 1] and not pressed[first - 1]:
            # Measured 3D arclength from first sustained sample to the apex plane.
            arc = np.r_[0., np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
            gap = np.interp(apex, t, arc) - arc[idx[first]]
            if gap < 0:
                gap += np.interp(end, t, arc) - np.interp(start, t, arc)
            if gap >= 0:
                values['brake_onset_before_apex_m'] = float(gap)
    return values


def _section(s, t, xyz, distance, start, end, length, speed, brake, throttle=None):
    if 'start_xyz' in s:
        def crossing(edge):
            return _hit(t, xyz, _vec(s[edge + '_xyz']), _vec(s[edge + '_tangent_xyz'])[[0, 2]], 20.)
        a, b = crossing('start'), crossing('end')
    else:
        # Explicit markers in actual game LapData metres only. No length-ratio conversion.
        a, b = (_number(s[k]) for k in ('from_m', 'to_m'))
        _check(0 <= a < length and 0 <= b <= length and a != b, 'bad_udp_interval')
        axis = np.r_[0., distance[1:-1], length]
        _check(np.all(np.diff(axis) >= 0.), 'bad_udp_interval')
        a, b = np.interp([a, b], axis, np.r_[start, t[1:-1], end])
    _check(start <= a <= end and start <= b <= end, 'section_outside_lap')
    seconds = float(b - a if b > a else end - a + b - start)
    _check(0 < seconds <= end - start, 'empty_section')
    metrics = _profile(crossing, t, xyz, speed, brake, start, end, a, seconds, throttle) if 'start_xyz' in s else {}
    return seconds, metrics


def _conditions(rows, meta, native_length, *, allow_yellow=False):
    conditions = {}
    for field in _CONDITIONS:
        vals = rows[field]
        _check(np.isfinite(vals).all() and (vals == vals[0]).all(), 'changed_conditions')
        conditions[field] = vals[0].item()
    _check(5 <= conditions['sessionType'] <= 14, 'not_qualifying')
    _check(conditions['formula'] == _FORMULAS[meta['package']], 'wrong_formula')
    _check(conditions['trackId'] >= 0 and
           ('track_id' not in meta or conditions['trackId'] == int(meta['track_id'])), 'wrong_track_id')
    _check(abs(conditions['trackLength'] / native_length - 1.) <= .02, 'wrong_length')
    _check(0 < conditions['sector2LapDistanceStart'] < conditions['sector3LapDistanceStart']
           < conditions['trackLength'], 'invalid_sector_distances')
    _check(conditions['weather'] in (0, 1, 2) and conditions['aiDifficulty'] in range(111)
           and conditions['equalCarPerformance'] in (0, 1) and conditions['sessionDuration'] > 0
           and not rows['networkGame'].any(), 'unsupported_conditions')
    _check(not rows['safetyCarStatus'].any() and not rows['gamePaused'].any() and
           np.ptp(rows['numRedFlagPeriods']) == 0, 'paused_or_neutralised')
    n = rows['numMarshalZones']
    zones = rows['marshalZones']['zoneFlag']
    _check(np.all((n > 0) & (n <= zones.shape[1])), 'missing_marshal_zones')
    flags = zones[np.arange(zones.shape[1]) < n[:, None]]
    _check(np.isin(flags, (0, 1, 2, 3) if allow_yellow else (0, 1, 2)).all(), 'yellow_or_unknown_zone')
    return conditions


def _ai_identity(d, car, start, end):
    participants = _window(d[4], start, end, 5.3)
    active = participants['numActiveCars']
    p = participants['participants'][:, car]
    _check((active > car).all() and (p['aiControlled'] == 1).all(), 'not_ai')
    identity = tuple(int(p[name][0]) for name in ('driverId', 'teamId', 'raceNumber'))
    _check(identity[0] not in (255, 65535) and identity[1] not in (255, 65535)
           and all(np.ptp(p[name]) == 0 for name in ('driverId', 'teamId', 'raceNumber')),
           'ambiguous_driver_identity')
    ids = participants['participants']['driverId']
    slots = np.arange(ids.shape[1]) < active[:, None]
    _check(((slots & (ids == identity[0])).sum(axis=1) == 1).all(), 'duplicate_driver')
    return identity


def _driver(d, car, start, end):
    identity = _ai_identity(d, car, start, end)
    setups = _window(d[5], start, end, 1.1)['carSetupData'][:, car]
    _check(all(np.isfinite(setups[k]).all() and (setups[k] == setups[k][0]).all()
               for k in setups.dtype.names), 'changed_setup')
    damage = _window(d[10], start, end, .3)['carDamageData'][:, car]
    fault = ('frontLeftWingDamage', 'frontRightWingDamage', 'rearWingDamage', 'floorDamage',
             'diffuserDamage', 'sidepodDamage', 'drsFault', 'ersFault', 'engineBlown', 'engineSeized',
             'engineDamage', 'gearBoxDamage')
    _check(not any(damage[k].any() for k in fault), 'damage_or_fault')
    wear = damage['tyresWear']
    _check(np.isfinite(wear).all() and (wear >= 0).all() and (wear < 100).all()
           and not (damage['tyresDamage'] >= 100).any(), 'tyre_damage')
    return identity, hashlib.sha256(setups[0].tobytes()).hexdigest()


def _limits(d, car, number, length):
    rows = d['lap'][:, car]
    lap, dist = rows['currentLapNum'].astype(int), rows['lapDistance'].astype(float)
    near = (dist[1:] >= 0) & (dist[1:] <= 20)
    # The first out lap has negative distances with the SAME lap number.
    wrap = near & (abs(dist[:-1] - length) <= 20) & (np.diff(lap) == 1)
    launch = near & (dist[:-1] < 0) & (dist[:-1] >= -20) & (np.diff(lap) == 0)
    # After an in/garage/out cycle the number also stays the same, this time
    # wrapping a positive distance. The preceding in-lap is not the measured lap.
    relaunch = near & (abs(dist[:-1] - length) <= 20) & (np.diff(lap) == 0)
    starts = np.flatnonzero((launch | relaunch) & (lap[1:] == number)
                            & (rows['driverStatus'][:-1] == 3) & (rows['driverStatus'][1:] == 1))
    if not len(starts):
        starts = np.flatnonzero(wrap & (lap[1:] == number))
    ends = np.flatnonzero(wrap & (lap[:-1] == number)) + 1
    _check(len(starts) == len(ends) == 1 and starts[0] + 3 < ends[0], 'no_two_observed_crossings')
    return int(starts[0]), int(ends[0])


def _lap(d, state, meta, native_length, car, number, history, sections, plane):
    ms, s1, m1, s2, m2, s3, m3, flags = history
    sectors = [s1 + m1 * 60000, s2 + m2 * 60000, s3 + m3 * 60000]
    _check(flags & 15 == 15 and max(s1, s2, s3) < 60000 and min(sectors) > 0 and abs(ms - sum(sectors)) <= 3,
           'invalid_final_history')
    length = int(d[1][1]['trackLength'][-1])
    lo, hi = _limits(d, car, number, length)
    span = slice(lo, hi + 1)
    t = d['times'][span]
    dt = np.diff(t)
    _check(d['valid'][span].all() and dt.max() <= .1, 'incomplete_samples')
    if 'csv' in d:
        _check(d['csv'][span, car].mean() >= .95, 'csv_coverage')
    grid = d['lap'][span]
    row = grid[:, car]
    fly = row[1:-1]
    _check(row['lastLapTimeInMS'][-1] == ms, 'history_lapdata_mismatch')
    _check((fly['currentLapNum'] == number).all() and not fly['currentLapInvalid'].any()
           and not row['pitStatus'].any() and not row['pitLaneTimerActive'].any()
           and (fly['driverStatus'] == 1).all() and (fly['resultStatus'] == 2).all()
           and not np.ptp(row['cornerCuttingWarnings']) and not np.ptp(row['penalties']),
           'invalid_pit_or_nonflying')
    dist = row['lapDistance'].astype(float)
    if dist[0] > 0:
        dist[0] -= length
    dist[-1] += length
    _check(np.isfinite(dist).all() and np.all(np.diff(dist) >= 0)
           and np.all(np.diff(dist) <= 130 * dt + 2), 'distance_jump')
    start, end = np.interp([0., length], dist, t)
    motion = d[0][span, car]
    xyz = np.column_stack([motion['worldPosition' + axis] for axis in 'XYZ']).astype(float)
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    _check(np.isfinite(xyz).all() and (steps <= 130 * dt + .2).all()
           and abs(steps.sum() / length - 1) <= .08, 'motion_jump')
    if plane is not None:
        # LapData may wrap one frame after the physical crossing (trackLength is integral).
        pad = slice(max(lo - 1, 0), hi + 2)
        tt, points = d['times'][pad], d[0][pad, car]
        positions = np.column_stack([points['worldPosition' + axis] for axis in 'XYZ']).astype(float)
        start = _hit(tt, positions, *plane, near=start)
        end = _hit(tt, positions, *plane, near=end)
        brackets = np.searchsorted(tt, [start, end])
        _check(np.all((brackets > 0) & (brackets < len(tt))), 'incomplete_crossings')
        for j in brackets:
            gap_s = tt[j] - tt[j - 1]
            _check(d['valid'][pad][j-1:j+1].all() and gap_s <= .1 and
                   np.linalg.norm(positions[j] - positions[j - 1]) <= 130 * gap_s + .2,
                   'incomplete_crossings')
    clock = fly['currentLapTimeInMS'].astype(float) / 1000.
    _check(abs(end - start - ms / 1000.) <= .1 and np.all(np.diff(clock) >= 0)
           and np.all(np.abs(clock - (t[1:-1] - start)) <= .1),
           'inconsistent_clock')
    cond = _conditions(_window(d[1], t[0], t[-1], .8), meta, native_length)
    _check(cond['trackLength'] == length and start < cond['sessionDuration']
           and not any(t[0] <= event <= t[-1] for event in state['events']), 'outside_session_or_event')
    identity, setup = _driver(d, car, t[0], t[-1])
    status = d[7][span, car]
    _check(not status['pitLimiterStatus'].any() and not status['networkPaused'].any(), 'limiter_or_paused')
    active = ((grid['pitStatus'] == 0) & (grid['resultStatus'] == 2) & (grid['driverStatus'] != 0))
    _check(np.isin(d[7]['vehicleFIAFlags'][span][active], (0, 1, 2)).all(), 'yellow_or_unknown_car')
    speed = d[6]['speed'][span, car]
    _check(((speed > 0) & (speed <= 450)).all(), 'bad_speed')
    # A classification delta is not a physical traffic gap in qualifying.
    active[:, car] = False
    _check(np.isfinite(grid['lapDistance'][active]).all(), 'bad_traffic_position')
    gap = (grid['lapDistance'] - row['lapDistance'][:, None]) % length
    traffic = bool(np.any(active & (gap < 1.5 * np.maximum(speed / 3.6, 10.)[:, None])))
    compound = int(status['actualTyreCompound'][1])
    fuel = status['fuelInTank']
    _check(compound not in (0, 255) and np.ptp(status['actualTyreCompound']) == 0 and
           np.isfinite(fuel).all() and fuel.min() > 0 and not (np.diff(fuel) > .05).any(), 'tyre_or_fuel')
    durations, profiles = [], []
    for s in sections:
        try:
            seconds, metrics = _section(s, t, xyz, dist, start, end, length, speed,
                                        d[6]['brake'][span, car], d[6]['throttle'][span, car])
        except _Reject:
            seconds, metrics = None, {}
        durations.append(seconds)
        profiles.append(metrics)
    return dict(driver=identity, slot=car, lap=number, time_s=ms / 1000., sectors_s=[v / 1000. for v in sectors],
                start_s=round(float(start), 4), finish_s=round(float(end), 4), conditions=cond,
                setup_sha256=setup, compound=compound, age_laps=int(status['tyresAgeLaps'][1]),
                fuel_kg=round(float(fuel[1]), 3), nearby_traffic=traffic, sections_s=durations,
                section_profiles=profiles)


def _session(src, native_length, sections, plane, traffic=None):
    state = src.pop('state')
    _check(state['classified'] and state['session_end'] is not None, 'missing_session_end_or_classification')
    _check(state['history'], 'missing_session_history')
    d = _aligned(state)
    if src['samples']:
        _csv_match(src['samples'], src['session_uid'], d, state['build'][0])
    if traffic is not None:
        def context(cars, start, end):
            rows = _window(d[1], start, end, .8)
            cond = _conditions(rows, src['meta'], native_length, allow_yellow=True)
            for car in cars:
                _ai_identity(d, car, start, end)
            return cond['trackLength']
        traffic.observe(state, d, context, _hit)
    rejected = Counter()
    laps = []
    for car, (stamp, history) in state['history'].items():
        if car in state['players']:
            continue
        for number, h in history.items():
            if not h[0]:
                continue
            try:
                _check(car < len(state['classified']) and state['classified'][car] in (2, 3),
                       'not_classified')
                _check(abs(stamp - state['classification_time']) <= .1, 'stale_history')
                lap = _lap(d, state, src['meta'], native_length, car, number, h, sections, plane)
                _check(stamp >= lap['finish_s'] - .1, 'stale_history')
                laps.append(lap)
            except _Reject as e:
                rejected[str(e)] += 1
    drivers = defaultdict(set)
    for lap in laps:
        drivers[lap['driver'][0]].add((lap['driver'], lap['slot']))
    unique = [r for r in laps if len(drivers[r['driver'][0]]) == 1]
    if len(laps) != len(unique):
        rejected['duplicate_driver'] += len(laps) - len(unique)
    timed = len(unique) + sum(rejected.values())
    return dict(session_uid=str(src['session_uid']), build=list(state['build']),
                capture_sha256=src['capture_sha256'], clean_laps=len(unique),
                history_laps=timed, qualified_fraction=len(unique) / timed if timed else None,
                missing_aligned_frames=int(np.count_nonzero(~d['valid'])),
                drivers=len({r['driver'] for r in unique}), exclusions=dict(rejected),
                clear_laps=sum(not r['nearby_traffic'] for r in unique), laps=unique)


def _aggregate(values, split, blockers=(), tests=1):
    # One observation per driver. Repeats estimate run-to-run noise, not more drivers.
    gains, a_times, b_times, noise = [], [], [], []
    for row in values:
        if any(v is None for v in row):
            continue
        a, b = row[:split], row[split:]
        a_times.append(sum(a) / len(a))
        b_times.append(sum(b) / len(b))
        gains.append(round(a_times[-1] - b_times[-1], 9))
        if len(a) > 1:
            noise.append(max(max(a) - min(a), max(b) - min(b)))
    n = len(gains)
    delta = median(gains) if n else None
    spread = round(median(noise), 9) if noise else None
    positive = sum(v > 0 for v in gains)
    negative = sum(v < 0 for v in gains)
    # Count ties against a directional claim. This describes consistency among
    # paired drivers, never independence of drivers who shared the same session.
    concordant = max(positive, negative)
    p = min(1., 2 * sum(math.comb(n, k) for k in range(concordant, n + 1)) / 2**n) if n else None
    reasons = list(blockers)
    if n < 3:
        reasons.append('too_few_paired_drivers')
    if reasons:
        status = 'insufficient_data'
    else:
        if spread is None:
            reasons.append('no_baseline_repeat')
        elif abs(delta) <= max(spread, .001):
            reasons.append('within_repeat_spread')
        if p > .05 / tests:
            reasons.append('sign_test_threshold' if concordant == n else 'inconsistent_driver_directions')
        status = 'inconclusive' if reasons else ('faster' if delta > 0 else 'slower')
    return dict(status=status, reasons=reasons, paired_drivers=n, faster_drivers=positive,
                slower_drivers=negative, paired_sign_p=p, adjusted_threshold=.05/tests, gain_s=delta,
                comparisons=tests, repeat_spread_s=spread,
                before_median_s=median(a_times) if n else None, after_median_s=median(b_times) if n else None)


def _profiles(selected, split, index):
    pairs = []
    matched = {name: [] for name in _METRICS}
    for rows in selected:
        if any(r['sections_s'][index] is None for r in rows):
            continue
        series = [r['section_profiles'][index] for r in rows]
        driver, team, number = rows[0]['driver']
        record = dict(driver_id=driver, team_id=team, race_number=number, before={}, after={})
        for key in _METRICS:
            samples = [v.get(key) for v in series]
            if any(x is None for x in samples):
                continue
            a, b = sum(samples[:split]) / split, sum(samples[split:]) / (len(samples) - split)
            record['before'][key], record['after'][key] = round(a, 5), round(b, 5)
            matched[key].append((a, b, b - a))
        if record['before']:
            pairs.append(record)
    summary = {}
    for key, values in matched.items():
        a, b, delta = [round(median(v), 5) for v in zip(*values)] if values else [None] * 3
        summary[key] = dict(before=a, after=b, delta=delta, paired_drivers=len(values))
    return summary, pairs


def _phases(selected, split, index, section, blockers, tests, matched):
    """Compare independent subintervals on the very same selected laps."""
    result = {}
    for key in _PHASES:
        rows = [[r['section_profiles'][index].get('phases_s', {}).get(key) for r in driver]
                for driver in selected]
        stats = _aggregate(rows, split, blockers, tests)
        stats['predicted_gain_s'] = section.get('phase_gains_s', {}).get(key) if matched else None
        stats['unavailable_pairs'] = len(rows) - stats['paired_drivers']
        if stats['paired_drivers'] and all(v is None or v < 1e-6 for row in rows for v in row):
            stats.update(status='not_applicable', reasons=['coincident_planes'])
        result[key] = stats
    return result


def _fuel_range(rows):
    values = [r['fuel_kg'] for r in rows]
    return round(max(values) - min(values), 3)


def _cohort(runs, split, sections, blockers, binding, *, clear=False):
    # The best measured lap in each run is chosen once. Never mix a driver's
    # separately fastest sectors, pick a different pilot or retry a mismatched lap.
    best = []
    for run in runs:
        by_driver = {}
        for r in run['laps']:
            if clear and r['nearby_traffic']:
                continue
            key = r['driver']
            if key not in by_driver or r['time_s'] < by_driver[key]['time_s']:
                by_driver[key] = r
        best.append(by_driver)
    selected, excluded = [], Counter()
    for identity in sorted(set.union(*(set(b) for b in best))):
        if not all(identity in b for b in best):
            excluded['missing_run_for_driver'] += 1
            continue
        rows = [b[identity] for b in best]
        mismatch = next((k for k in ('conditions', 'compound', 'age_laps', 'setup_sha256')
                         if any(r[k] != rows[0][k] for r in rows[1:])), None)
        if mismatch:
            excluded['different_' + mismatch] += 1
            continue
        if _fuel_range(rows) > _FUEL_SPREAD_KG:
            excluded['different_start_fuel'] += 1
            continue
        selected.append(rows)
    result = _aggregate([[r['time_s'] for r in rows] for rows in selected], split, blockers)
    # These are screening thresholds, not a physical correction for mass.
    # Do not pick a different lap to obtain a better fuel match.
    tighter = [rows for rows in selected if _fuel_range(rows) <= _TIGHT_FUEL_KG]
    result['fuel_sensitivity'] = dict(
        primary_limit_kg=_FUEL_SPREAD_KG, tighter_limit_kg=_TIGHT_FUEL_KG,
        max_observed_range_kg=max(map(_fuel_range, selected), default=None),
        excluded_drivers=len(selected) - len(tighter),
        **_aggregate([[r['time_s'] for r in rows] for rows in tighter], split, blockers))
    result['cohort'] = 'clear' if clear else 'qualified'
    result['pair_exclusions'] = dict(excluded)
    result['pairs'] = [dict(driver_id=rows[0]['driver'][0], team_id=rows[0]['driver'][1],
                            race_number=rows[0]['driver'][2], laps=[r['lap'] for r in rows],
                            times_s=[r['time_s'] for r in rows], start_fuel_kg=[r['fuel_kg'] for r in rows],
                            fuel_range_kg=_fuel_range(rows)) for rows in selected]
    result['sectors'] = [dict(sector=i + 1, **_aggregate([[r['sectors_s'][i] for r in rows]
                              for rows in selected], split, blockers, 3)) for i in range(3)]
    result['segments'] = []
    for i, section in enumerate(sections):
        values = [[r['sections_s'][i] for r in rows] for rows in selected]
        detail = _aggregate(values, split, [*blockers, *binding['reasons']], len(sections))
        detail['profile'], detail['profile_pairs'] = _profiles(selected, split, i)
        detail['phases'] = _phases(selected, split, i, section, [*blockers, *binding['reasons']],
                                   len(_PHASES) * len(sections), binding['status'] == 'matched')
        detail.update(label=section['label'], id=section.get('id', str(i)),
                      gate_id=section.get('gate_id'), binding_status=binding['status'],
                      predicted_gain_s=section.get('predicted_gain_s') if binding['status'] == 'matched' else None,
                      axis='world_motion' if 'start_xyz' in section else 'lap_distance_m',
                      planes={k:v for k,v in section.items() if k.endswith('_xyz')},
                      unavailable_pairs=len(selected) - detail['paired_drivers'])
        result['segments'].append(detail)
    return result


def compare(before=(), after=(), *, track, package, native_length, segments=(), predicted_gain_s=None,
            before_context=None, after_context=None, before_zip_sha=None, before_erp_sha=None,
            after_zip_sha=None, after_erp_sha=None, before_line_sha=None, after_line_sha=None,
            finish_plane=None, progress=None, capture_resolver=None):
    """Compare qualifying observations only. Missing evidence is a JSON result, never a gain."""
    result = dict(schema='ai-pace-evidence/1', status='insufficient_data', gain_s=None,
                  predicted_gain_s=None, reasons=[], before={}, after={}, paired_drivers=0,
                  track=track, package=package, segments=[], sectors=[], installed_content_verified=False,
                  protocol='best_qualified_lap_per_driver_then_median_of_paired_gains',
                  finish='motion_plane' if finish_plane is not None else 'lapdata_wrap_with_motion')
    try:
        native_length = _number(native_length)
        _check(native_length > 0 and track and package in _FORMULAS, 'invalid_track_or_package')
        if predicted_gain_s is not None:
            result['predicted_gain_s'] = _number(predicted_gain_s)
        plane = _finish_geometry(_json(finish_plane)) if finish_plane is not None else None
        items = []
        sha = lru_cache(None)(_sha)
        by_path = defaultdict(list)
        sides = (('before', before, before_context, (before_zip_sha, before_erp_sha, before_line_sha)),
                 ('after', after, after_context, (after_zip_sha, after_erp_sha, after_line_sha)))
        for side, paths, ctx, expected in sides:
            paths, contexts = _items(paths), _items(ctx)
            _check(len(paths) <= 8, "too_many_runs")
            _check(paths, 'missing_' + side)
            _check(not contexts or len(contexts) == len(paths), 'context_count_mismatch')
            versions = set()
            for path, c in zip(paths, contexts or [None] * len(paths)):
                src = _source(path, c, track, package, sha, capture_resolver)
                items.append(src)
                by_path[src['raw']].append(src)
                versions.add(tuple(src['meta'].get(k) for k in _VERSION))
            _check(len(versions) == 1, 'mixed_versions_' + side)
            version, = versions
            for actual, wanted, key in zip(version, expected, _VERSION):
                _check(wanted is None or actual == wanted, side + '_wrong_' + key)
            result[side] = dict(zip(_VERSION, version))
        for key in _VERSION[:2]:
            _check(result['before'][key] != result['after'][key], 'same_' + key)
        builds = {item['meta'].get('exe_sha256') for item in items}
        _check(len(builds-{None}) <= 1, 'different_executables')
        # A UDP version can span different game binaries. Only an explicit
        # hash in every context permits a same-build comparison against TT.
        result['exe_sha256'] = next(iter(builds)) if len(builds) == 1 else None
        blockers = []
        if not all(result[side]['line_sha256'] for side in ('before', 'after')):
            blockers.append('missing_line_binding')
        elif result['before']['line_sha256'] == result['after']['line_sha256']:
            blockers.append('unchanged_line')
        segments, binding = _bind_sections(segments, result, native_length)
        result['segment_binding'] = binding
        budget = [1 << 30, 1_500_000]
        for path, group in by_path.items():
            _read(path, group, budget=budget, progress=progress)
            _check(_sha(path) == sha(path), "capture_changed")
        if progress:
            progress(0, len(items), "Checking matched qualifying laps")
        _check(len({s['session_uid'] for s in items}) == len(items), 'duplicate_session')
        _check(len({s['state']['build'] for s in items}) == 1, 'different_build_or_packet_format')
        split = len(_items(before))
        # Traffic has independent counts, including out and in laps. It never feeds pace selection.
        mapped = segments if binding['status'] == 'matched' else []
        traffic = {side: incidents.Side(mapped) for side in ('before', 'after')}
        runs = [_session(src, native_length, segments, plane, traffic['before' if i < split else 'after'])
                for i, src in enumerate(items)]
        for side, group in (('before', runs[:split]), ('after', runs[split:])):
            result[side].update(runs=group, clean_laps=sum(run['clean_laps'] for run in group),
                                clear_laps=sum(run['clear_laps'] for run in group))
        result.update(_cohort(runs, split, segments, blockers, binding))
        result['without_nearby_traffic'] = _cohort(runs, split, segments, blockers, binding, clear=True)
        result['traffic'] = {side: data.report() for side, data in traffic.items()}
    except _Reject as e:
        result['reasons'] = [str(e)]
    except InterruptedError:
        raise
    except OSError:
        result['reasons'] = ['unreadable_input']
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, EOFError,
            csv.Error, struct.error, zlib.error):
        result['reasons'] = ['malformed_evidence']
    return result


def main(argv=None, *, capture_resolver=None):
    p = argparse.ArgumentParser(description=__doc__)
    for side in ('before', 'after'):
        p.add_argument('--' + side, nargs='*')
        p.add_argument('--' + side + '-context', nargs='*')
        for resource in ('zip', 'erp', 'line'):
            p.add_argument('--' + side + '-' + resource + '-sha')
    p.add_argument('--track', required=True)
    p.add_argument('--package', required=True, choices=tuple(_FORMULAS))
    p.add_argument('--native-length', type=float, required=True)
    p.add_argument('--finish-plane')
    p.add_argument('--report')
    p.add_argument('--predicted-gain-s', type=float)
    kwargs = vars(p.parse_args(argv))
    report = kwargs.pop('report')
    if report:
        try:
            kwargs['segments'] = _json(report)
        except (OSError, ValueError):
            kwargs['segments'] = {}
    print(json.dumps(compare(**kwargs, capture_resolver=capture_resolver), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
