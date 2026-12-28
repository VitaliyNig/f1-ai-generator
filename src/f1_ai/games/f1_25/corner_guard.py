"""Audit geometric and VP braking minima across all wet and dry roster rows."""

import numpy as np
from . import corner_events as Events
from . import vp_times as V
from .brake_geometry import APEX_RADIUS_M, SMOOTH

MIN_LEAD_M = 15.0  # authoring heuristic; a gate-smoothed apex is not an exact native braking-distance bound
BRAKE_AFTER_APEX_M = 15.0  # official brake lines sit up to 13 m after the detected apex (gate resolution)
VP_DROP_KMH = 30.0
VP_MAX_MIN_KMH = 250.0  # higher minima are straight-line noise / lap seam
BRAKING_RADIUS_M = 45.0  # without VP: apexes this tight always need braking
PIT_FORK_GATES = 5


def routes(root):
    gates = {int(g.get('id')): g for g in root.find('gates')}
    links = {int(e.get('id')): e for e in root.find('links')}
    out = {}
    for r in root.find('routes'):
        seq = [int(links[i].get('to_gate')) for i in range(int(r.get('from_link')), int(r.get('to_link')) + 1)]
        if r.get('type') == 'pit':
            seq = [int(links[int(r.get('from_link'))].get('from_gate'))] + seq
        out[r.get('type')] = seq
    pos = lambda seq: np.array([[float(gates[g].find('position').get(c)) for c in 'xyz'] for g in seq])
    return out, pos


from .brake_geometry import (
    signed_curvature,
    signed_apexes,
)


def stations(P, closed):
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return s[:-1] if closed else s, s[-1]


def _structure_problems(root):
    """Validate references before routes()/zone dictionaries can hide or dereference them."""
    problems = []
    tables = {}
    for name, tag in (
        ('gates', 'gate'),
        ('links', 'link'),
        ('routes', 'route'),
        ('corner_start_lines', 'corner start'),
        ('corner_end_lines', 'corner end'),
        ('brake_lines', 'brake'),
    ):
        section = root.find(name)
        if section is None:
            problems.append(dict(kind='missing AISpline section', section=name))
            continue
        table = {}
        for node in section:
            try:
                key = int(node.get('id'))
            except (TypeError, ValueError):
                problems.append(dict(kind='invalid AISpline id', section=name))
                continue
            if key in table:
                problems.append(dict(kind='duplicate AISpline id', section=name, id=key))
            table[key] = node
        tables[name] = table
    if problems:
        return problems
    gates, links = tables['gates'], tables['links']
    try:
        for gid, node in gates.items():
            p = node.find('position')
            if p is None or not np.isfinite([float(p.get(c)) for c in 'xyz']).all():
                problems.append(dict(kind='invalid gate position', gate=gid))
        for lid, node in links.items():
            for attribute in ('from_gate', 'to_gate'):
                gid = int(node.get(attribute))
                if gid not in gates:
                    problems.append(dict(kind='dangling link gate', link=lid, attribute=attribute, gate=gid))
        kinds = []
        sequences = {}
        for rid, node in tables['routes'].items():
            kind = node.get('type')
            kinds.append(kind)
            first, last = int(node.get('from_link')), int(node.get('to_link'))
            if first > last:
                problems.append(dict(kind='reversed route link range', route=kind, id=rid))
                continue
            if first < 0 or last - first + 1 > len(links):
                problems.append(
                    dict(kind='route link range exceeds available links', route=kind, first=first, last=last)
                )
                continue
            missing = [i for i in range(first, last + 1) if i not in links]
            if missing:
                problems.append(dict(kind='missing route links', route=kind, links=missing))
                continue
            chain = [links[i] for i in range(first, last + 1)]
            for left, right in zip(chain, chain[1:]):
                if int(left.get('to_gate')) != int(right.get('from_gate')):
                    problems.append(dict(kind='disconnected route links', route=kind, link=int(right.get('id'))))
            seq = [int(chain[0].get('from_gate'))] + [int(x.get('to_gate')) for x in chain]
            if kind == 'track' and seq[0] != seq[-1]:
                problems.append(dict(kind='main route not closed'))
            sequences[kind] = seq
        for kind in ('track', 'pit'):
            if kinds.count(kind) != 1:
                problems.append(dict(kind='route type not unique', route=kind, count=kinds.count(kind)))
        if 'track' in sequences and 'pit' in sequences:
            main = set(sequences['track'])
            pit = sequences['pit']
            if pit[0] not in main or pit[-1] not in main:
                problems.append(dict(kind='pit fork or join not on main route'))
        for section in ('corner_start_lines', 'corner_end_lines', 'brake_lines'):
            for key, node in tables[section].items():
                gid = int(node.get('gate_id'))
                if gid not in gates:
                    problems.append(dict(kind='dangling annotation gate', section=section, id=key, gate=gid))
                if node.get('pair_id') is not None:
                    pair = int(node.get('pair_id'))
                    if pair not in gates:
                        problems.append(dict(kind='dangling annotation pair', section=section, id=key, gate=pair))
    except (TypeError, ValueError, OverflowError) as error:
        problems.append(dict(kind='invalid AISpline numeric field', detail=str(error)))
    return problems


def _corner_association(root, seqs):
    """Raw validation precedes bounded open-PIT/legacy-closed association."""
    return Events.association(root, seqs)


def _in_zone(index, start, end, closed):
    return start <= index <= end if not closed or start <= end else index >= start or index <= end


class BrakingEvidence:
    """Reduce VP rows by station, never combining a peak and trough from different cars."""

    def __init__(self, closed):
        self.closed = closed
        self.drop = None
        self.witness = []
        self.minima = {}
        self.sources = []

    def __len__(self):
        return 0 if self.drop is None else len(self.drop)

    def at(self, station_m):
        i = int(station_m / 5.0)
        if not len(self) or (not self.closed and not 0 <= i < len(self)):
            return None, None
        return float(self.drop[i % len(self)]), self.witness[i % len(self)]

    def add(self, source, entries):
        from scipy.ndimage import maximum_filter1d, minimum_filter1d, median_filter

        mode = 'wrap' if self.closed else 'nearest'
        if not entries:
            raise ValueError(f'{source}: empty VP roster')
        counts = dict(source=str(source), rows=len(entries), dry=0, wet=0, isolated_segments=0)
        for head, _ in entries:
            if head is not None:
                counts['wet' if head[0] else 'dry'] += 1
        for start in range(0, len(entries), 128):
            batch = entries[start : start + 128]
            times = np.asarray([t for h, t in batch], dtype=float)
            if times.ndim == 2:
                dt = np.diff(times, axis=1)
                if not dt.shape[1] or not np.isfinite(times).all() or np.any(dt <= 0):
                    raise ValueError(
                        f'{source}: invalid VP elapsed times at rows {start}..{start + len(batch) - 1}'
                    )
                # One bad 5 m interval becomes three apparent slow segments after
                # V.speeds smoothing. Repair only isolated jumps larger than the
                # braking threshold before that smoothing, including at the seam.
                speed = 18.0 / dt
                if np.any(abs(np.diff(speed, axis=1)) >= VP_DROP_KMH):
                    typical = median_filter(speed, size=(1, 5), mode='wrap' if self.closed else 'mirror')
                    isolated = abs(speed - typical) >= VP_DROP_KMH
                    if isolated.any():
                        counts['isolated_segments'] += int(isolated.sum())
                        dt[isolated] = 18.0 / typical[isolated]
                        times[:, 1:] = times[:, :1] + np.cumsum(dt, axis=1)
            v = V.speeds(times) * 3.6
            if self.drop is None:
                self.drop = np.full(v.shape[1], -np.inf)
                self.witness = [None] * v.shape[1]
            if v.shape[1] != len(self):
                raise ValueError(f'{source}: incompatible VP station counts {v.shape[1]} and {len(self)}')

            def witness(row):
                h = batch[row][0]
                return dict(
                    source=str(source), row=int(start + row), tyre=None if h is None else ('wet' if h[0] else 'dry')
                )

            # Match the existing [i-50, i+2] peak and [i-2, i+2] apex windows.
            drop = maximum_filter1d(v, 53, origin=24, mode=mode) - minimum_filter1d(v, 5, mode=mode)
            best = drop.argmax(axis=0)
            highest = drop[best, np.arange(len(self))]
            changed = np.flatnonzero(highest > self.drop)
            self.drop[changed] = highest[changed]
            for col in changed:
                self.witness[col] = witness(best[col])
            if self.closed:
                rows, cols = np.nonzero((v <= VP_MAX_MIN_KMH) & (v == minimum_filter1d(v, 13, mode='wrap')))
                if len(rows):
                    # The VP minimum itself must lose speed in the preceding
                    # 250 m of this row. Do not select minima of an envelope.
                    prior = maximum_filter1d(v, 50, origin=24, mode='wrap')
                    loss = prior[rows, cols - 1] - v[rows, cols]
                    for j in np.flatnonzero(loss >= VP_DROP_KMH):
                        col, row = int(cols[j]), int(rows[j])
                        if col not in self.minima or self.minima[col]['drop_kmh'] < loss[j]:
                            self.minima[col] = dict(
                                drop_kmh=float(loss[j]), kmh=float(v[row, col]), witness=witness(row)
                            )
        self.sources.append(counts)


def pit_stations(mapping, gate_count, evidence):
    """Validate the same explicit pit_1 mapping in the checker and in the editor."""
    stations = np.asarray(mapping['stations_m'], dtype=float)
    if (
        mapping['coordinate'] != 'vp_pit_1_station_m'
        or not isinstance(mapping['source'], str)
        or not mapping['source'].strip()
        or stations.shape != (gate_count,)
        or not np.isfinite(stations).all()
        or not (stations >= 0).all()
        or not (np.diff(stations) >= 0).all()
        or abs(stations[0]) > 1e-6
    ):
        raise ValueError(
            'Expected ordered finite pit_1 stations starting at zero, one per route gate, with provenance'
        )
    if evidence is not None and (
        not len(evidence) or not -1e-6 <= stations[-1] - len(evidence) * 5.0 <= 5.0 + 1e-6
    ):
        raise ValueError(
            'PIT station endpoint disagrees with VP full-segment extent (at most one partial 5 m tail)'
        )
    return stations


def check(root, vp, *, pit_phase_bounds=None, pit_vp_stations=None):
    malformed = _structure_problems(root)
    if malformed:
        return dict(
            passed=False,
            status='invalid',
            problems=malformed,
            warnings=[],
            apexes={},
            coverage={},
            limits=dict(
                apex_radius_m=APEX_RADIUS_M,
                min_lead_m=MIN_LEAD_M,
                brake_after_apex_m=BRAKE_AFTER_APEX_M,
                vp_drop_kmh=VP_DROP_KMH,
            ),
        )
    seqs, pos = routes(root)
    association = _corner_association(root, seqs)
    if association['status'] == 'unsupported':
        coverage = {}
        for kind in ('track', 'pit'):
            points = pos(seqs[kind])
            _, length = stations(points, kind == 'track')
            coverage[kind] = dict(
                length_m=float(length),
                full_branch=False,
                gate_count=len(points),
                candidate_apexes=len(signed_apexes(points, kind == 'track')),
                considered_apexes=0,
                excluded_connector=0,
                phase_counts={},
                assessment='corner association unsupported',
                audited_station_range_m=None,
                geometry_station_range_m=[0.0, float(length)],
            )
        return dict(
            passed=False,
            status='incomplete',
            problems=[dict(kind='corner association unsupported')],
            warnings=[],
            corner_association=association,
            apexes={},
            coverage=coverage,
            limits=dict(
                apex_radius_m=APEX_RADIUS_M,
                min_lead_m=MIN_LEAD_M,
                brake_after_apex_m=BRAKE_AFTER_APEX_M,
                vp_drop_kmh=VP_DROP_KMH,
            ),
        )
    starts = [(int(e.get('id')), int(e.get('gate_id')), e.get('pair_id')) for e in root.find('corner_start_lines')]
    ends = {int(e.get('id')): int(e.get('gate_id')) for e in root.find('corner_end_lines')}
    brakes = [(int(e.get('id')), int(e.get('gate_id'))) for e in root.find('brake_lines')]
    problems = []
    warnings = []
    invalid_input = False
    incomplete_assessment = False
    ids = [c for c, _, _ in starts]
    gate_of = {c: g for c, g, _ in starts}
    pairs = {g: int(p) for _, g, p in starts if p is not None}
    for g, p in pairs.items():
        if pairs.get(p) != g:
            problems.append(dict(kind='pair_id not reciprocal', start_gate=g, pair=p))

    report = {}
    coverage = {}
    covered_brakes = set()
    for kind in ('track', 'pit'):
        seq = seqs[kind]
        P = pos(seq)
        closed = kind == 'track'
        s, length = stations(P, closed)
        where = {g: i for i, g in enumerate(seq)}
        route_association = association['routes'][kind]
        zones = [
            (row['start']['id'], row['start']['index'], row['end']['index']) for row in route_association['spans']
        ]
        lines = [(b, where[g]) for b, g in brakes if g in where]
        phase_definition = None
        mapped_vp = None
        if closed:
            for window in route_association.get('full_lap_windows', []):
                warnings.append(
                    dict(
                        kind='full lap without native brake curve',
                        route='track',
                        source_start_id=window['start']['id'],
                        source_end_id=window['end']['id'],
                        gate=window['start']['gate'],
                        full_lap_native_curve_unavailable=True,
                        basis=route_association['full_lap_construction']['basis'],
                        scope=route_association['full_lap_construction']['scope'],
                    )
                )
        if closed and route_association.get('origin_alias', {}).get('differs'):
            alias = route_association['origin_alias']
            warnings.append(
                dict(
                    kind='main seam alias differs',
                    origin_gate=route_association['native_origin_gate'],
                    canonical_raw_query=0.0,
                    positive_lap_raw_query=route_association['period'],
                    canonical_inside=alias['canonical']['inside'],
                    positive_lap_inside=alias['positive_lap']['inside'],
                    coordinate='native_origin_gate_order_reference',
                    basis='Literal signed normalization preserves q=0 versus positive whole-lap aliases',
                )
            )
        if kind == 'pit':
            roles = {bid: float(s[j]) for bid, j in lines if bid in (910, 911)}
            phase_definition = dict(
                source='AISpline brake 910/911 placement only',
                coordinate='aispline_pit_station_m',
                actual_service_or_limiter_bounds=False,
                role_marker_stations_m={str(k): v for k, v in roles.items()},
            )
            if pit_phase_bounds is not None:
                try:
                    a, b = float(pit_phase_bounds['entry_end_m']), float(pit_phase_bounds['exit_start_m'])
                    if (
                        pit_phase_bounds['coordinate'] != 'aispline_pit_station_m'
                        or not isinstance(pit_phase_bounds['source'], str)
                        or not pit_phase_bounds['source'].strip()
                        or not np.isfinite([a, b]).all()
                        or not 0 <= a <= b <= length
                    ):
                        raise ValueError('Explicit phase bounds need an ordered AI-station domain and provenance')
                    phase_definition = dict(
                        pit_phase_bounds, entry_end_m=a, exit_start_m=b, actual_service_or_limiter_bounds=True
                    )
                except (KeyError, TypeError, ValueError):
                    invalid_input = True
                    problems.append(dict(kind='invalid explicit pit phase bounds'))
            if pit_vp_stations is not None:
                try:
                    mapped_vp = pit_stations(pit_vp_stations, len(seq), vp.get('pit'))
                except (KeyError, TypeError, ValueError) as error:
                    mapped_vp = None
                    invalid_input = True
                    problems.append(dict(kind='invalid explicit pit VP station map', detail=str(error)))
            if 'pit' in vp and mapped_vp is None:
                warnings.append(
                    dict(
                        kind='pit VP station mapping unavailable',
                        detail='PIT VP samples use pit_1 stations; AI route arc includes fork/join. Radius fallback is used, not an inferred VP drop.',
                    )
                )
        found = []
        excluded = []
        candidates = signed_apexes(P, closed)
        for i, radius in candidates:
            if kind == 'pit' and i == len(seq) - 1:
                # Open-curve smoothing can put a maximum at its endpoint even
                # though no outgoing PIT segment exists there. Only the shared
                # MAIN join endpoint is excluded; the last owned PIT gate stays.
                excluded.append(
                    dict(
                        gate=seq[i],
                        station_m=float(s[i]),
                        radius_m=float(radius),
                        reason='MAIN join endpoint has no outgoing PIT segment',
                    )
                )
                continue
            # the first pit gates after the fork are the lateral hop off the main line, not a corner
            if kind == 'pit' and i < PIT_FORK_GATES:
                excluded.append(
                    dict(
                        gate=seq[i],
                        station_m=float(s[i]),
                        radius_m=float(radius),
                        reason='fork connector gate window',
                    )
                )
                continue
            marker_query = (
                Events.query_closed(route_association, Events.native_position(route_association, i))
                if closed
                else Events.query_open(route_association, i)
            )
            inside = (
                [(marker_query['start']['id'], marker_query['start']['index'], marker_query['end']['index'])]
                if marker_query['inside']
                else []
            )
            drop, witness = (
                vp[kind].at(mapped_vp[i] if kind == 'pit' else s[i])
                if kind in vp and (closed or mapped_vp is not None)
                else (None, None)
            )
            needs = drop >= VP_DROP_KMH if drop is not None else radius < BRAKING_RADIUS_M
            entry = dict(
                route=kind,
                gate=seq[i],
                station_m=round(float(s[i]), 1),
                radius_m=round(float(radius), 1),
                braking_kmh=None if drop is None else round(drop),
                needs_braking=bool(needs),
                braking_basis=(
                    'VP drop in explicitly mapped pit_1 station domain'
                    if kind == 'pit'
                    else 'MAIN VP drop in existing AI-station domain'
                )
                if drop is not None
                else 'radius fallback; VP braking not established',
                covered_by_zone=bool(inside),
                braking_witness=witness,
            )
            if kind == 'pit':
                entry.update(
                    on_end_marker=marker_query['on_end_marker'],
                    associated_query=dict(
                        status=marker_query['status'],
                        source_start_id=None if marker_query['start'] is None else marker_query['start']['id'],
                        source_end_id=None if marker_query['end'] is None else marker_query['end']['id'],
                        lookahead_only=marker_query.get('lookahead_only', False),
                        inside=marker_query['inside'],
                    ),
                )
                if phase_definition.get('actual_service_or_limiter_bounds'):
                    entry['phase'] = (
                        'entry'
                        if s[i] <= phase_definition['entry_end_m']
                        else 'service'
                        if s[i] < phase_definition['exit_start_m']
                        else 'exit'
                    )
                elif 910 in roles and s[i] < roles[910]:
                    entry['phase'] = 'before_910'
                elif 911 in roles and s[i] >= roles[911]:
                    entry['phase'] = 'from_911'
                elif 910 in roles and 911 in roles:
                    entry['phase'] = 'between_910_911'
                else:
                    entry['phase'] = 'unclassified'
            else:
                entry.update(
                    on_end_marker=marker_query['on_end_marker'],
                    associated_query=dict(
                        status=marker_query['status'],
                        inside=marker_query['inside'],
                        source_start_id=None if marker_query['start'] is None else marker_query['start']['id'],
                        source_end_id=None if marker_query['end'] is None else marker_query['end']['id'],
                        raw_query=marker_query['query_position'],
                        normalized_query=marker_query['normalized_query'],
                        raw_start_distance=marker_query.get('raw_start_distance'),
                        start_distance=marker_query['start_distance'],
                        end_distance=marker_query['end_distance'],
                        distance_sentinel_used=marker_query.get('distance_sentinel_used', False),
                        end_used_terminal=marker_query.get('end_used_terminal', False),
                        start_used_predecessor=marker_query.get('start_used_predecessor', False),
                        coordinate=marker_query['coordinate'],
                        native_origin_gate=route_association['native_origin_gate'],
                    ),
                )
            if not inside:
                if needs or kind == 'track':
                    problems.append(dict(kind=f'{kind} apex without corner zone', **entry))
                else:
                    warnings.append(dict(kind='pit bend without corner annotation', **entry))
                found.append(entry)
                continue

            # Association supplies one source-selected window. MAIN brake/lead
            # construction retains its inspection-polyline metric and allowance.
            def zone_quality(zone):
                _, a, b = zone
                lead = float(s[i] - s[a]) if i >= a else float(s[i] + length - s[a])
                after = 0.0 if kind == 'pit' else BRAKE_AFTER_APEX_M
                span = float(s[b] - s[a]) if b >= a else float(s[b] + length - s[a])
                ok = [
                    bid
                    for bid, j in lines
                    if (
                        (float(s[j] - s[a]) if j >= a else float(s[j] + length - s[a])) <= span
                        if closed
                        else a <= j < b
                    )
                    and (float(s[j] - s[a]) if j >= a else float(s[j] + length - s[a])) <= lead + after
                    and (kind != 'pit' or bid != 910)
                ]
                return lead, ok

            c, a, b = inside[0]
            lead = float(s[i] - s[a]) if s[i] >= s[a] else float(s[i] + length - s[a])
            entry.update(zone=c, zone_start_gate=seq[a], lead_m=round(lead, 1))
            entry['zone_end_id'] = marker_query['end']['id']
            full_lap = closed and marker_query['start']['gate'] == marker_query['end']['gate']
            if full_lap:
                entry.update(
                    construction_kind='source_assessed_full_lap',
                    full_lap_native_curve_unavailable=True,
                    brake_selection=Events.query_closed_brakes(route_association, marker_query['query_position']),
                    lead_basis='Forward START-to-apex distance in the existing inspection polyline; no invented full-period lead or native braking occurrence',
                    native_curve_basis=route_association['full_lap_construction']['basis'],
                )
            if needs and lead < MIN_LEAD_M:
                if kind == 'pit' and drop is None and lead > 0:
                    warnings.append(
                        dict(
                            kind='pit zone lead below heuristic minimum',
                            **entry,
                            heuristic_min_lead_m=MIN_LEAD_M,
                            lead_m_exact=lead,
                            lead_basis=f'signed-curvature apex smoothed over {2 * SMOOTH + 1} AI gates; no mapped VP braking demand',
                            lead_uncertainty='Apex location depends on gate spacing and smoothing; this is not an exact native braking-distance bound',
                        )
                    )
                else:
                    problems.append(dict(kind=f'{kind} zone starts too close to the apex', **entry))
            # For same-Gate S/E, only a brake at that Gate survives the source
            # raw filter. Its START slot makes the builder skip the per-route
            # curve; a PRIOR pointer or another lap cannot supply that curve.
            ok = [] if full_lap else zone_quality((c, a, b))[1]
            entry['geometric_brake_ids'] = ok
            if needs and not ok:
                problems.append(dict(kind=f'{kind} apex without brake line before it', **entry))
            found.append(entry)
        report[kind] = found
        coverage[kind] = dict(
            length_m=float(length),
            full_branch=True,
            gate_count=len(seq),
            audited_station_range_m=[0.0, float(length)],
            candidate_apexes=len(candidates),
            considered_apexes=len(found),
            excluded_connector=len(excluded),
            excluded_connector_apexes=excluded,
            excluded_join_endpoint=sum(
                e['reason'] == 'MAIN join endpoint has no outgoing PIT segment' for e in excluded
            ),
            phase_definition=phase_definition,
            phase_counts={
                phase: sum(e.get('phase') == phase for e in found)
                for phase in sorted({e.get('phase') for e in found if e.get('phase')})
            },
            corner_association_basis=route_association['basis'],
            corner_query_mode=route_association['query_mode'],
            pit_vp_station_mapping='explicit'
            if mapped_vp is not None
            else 'unavailable'
            if kind == 'pit'
            else None,
        )
        if closed:
            coverage[kind].update(
                inspection_station_origin_gate=seq[0],
                native_origin_gate=route_association['native_origin_gate'],
                native_origin_inspection_station_m=float(s[route_association['native_origin_legacy_index']]),
                metric_basis='Existing inspection/VP 3D polyline frame is preserved; marker query uses separate native-origin gate-order reference',
            )
        for bid, j in lines:
            inside = (
                Events.query_closed(route_association, Events.native_position(route_association, j))['inside']
                if closed
                else Events.query_open(route_association, j)['inside']
            )
            if inside:
                covered_brakes.add((bid, seq[j]))

    for bid, gate in brakes:
        # Shared fork/join gates can legitimately carry a MAIN annotation. It
        # needs a covering zone in its owning route, not a duplicate PIT zone.
        if (bid, gate) not in covered_brakes:
            problems.append(dict(kind='brake line outside zones', brake=bid, gate=gate))

    if 'track' in vp:
        seq = seqs['track']
        P = pos(seq)
        s, length = stations(P, True)
        route_association = association['routes']['track']
        for m, minimum in sorted(vp['track'].minima.items()):
            detail = dict(
                kmh=round(minimum['kmh']), drop_kmh=round(minimum['drop_kmh']), braking_witness=minimum['witness']
            )
            st = m * 5.0
            if not 0 <= st <= length:
                incomplete_assessment = True
                problems.append(
                    dict(
                        kind='main VP station outside inspection domain',
                        station_m=st,
                        inspection_length_m=float(length),
                    )
                )
                continue
            extended = np.r_[s, length]
            index = min(len(s) - 1, int(np.searchsorted(extended, st, side='right') - 1))
            fraction = (st - extended[index]) / (extended[index + 1] - extended[index])
            query = Events.query_closed(
                route_association, Events.native_position(route_association, index + fraction)
            )
            if not query['inside']:
                problems.append(dict(kind='VP braking minimum outside zones', station_m=st, **detail))
            elif query['start']['gate'] == query['end']['gate']:
                problems.append(
                    dict(
                        kind='VP braking minimum without native brake curve',
                        station_m=st,
                        **detail,
                        full_lap_native_curve_unavailable=True,
                        source_start_id=query['start']['id'],
                        source_end_id=query['end']['id'],
                        brake_selection=Events.query_closed_brakes(route_association, query['query_position']),
                        basis=route_association['full_lap_construction']['basis'],
                    )
                )
    status = (
        'invalid'
        if invalid_input
        else 'incomplete'
        if incomplete_assessment
        else 'failed'
        if problems
        else 'passed_with_warnings'
        if warnings
        else 'passed'
    )
    return dict(
        passed=not problems,
        status=status,
        problems=problems,
        warnings=warnings,
        apexes=report,
        coverage=coverage,
        corner_association=association,
        vp_profiles={route: x.sources for route, x in vp.items()},
        limits=dict(
            apex_radius_m=APEX_RADIUS_M,
            min_lead_m=MIN_LEAD_M,
            brake_after_apex_m=BRAKE_AFTER_APEX_M,
            vp_drop_kmh=VP_DROP_KMH,
        ),
    )
