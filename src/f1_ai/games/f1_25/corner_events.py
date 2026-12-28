"""Bounded START/END association for offline AI-corner inspection.

The visible open-route consumer selects the first END strictly after the query,
then the last START strictly before that END (66df70); the wrapper clears an
unassociated result (66de50). Lookahead metadata is not point containment.
No engine code runs here. Closed queries reproduce the source's real-arithmetic
normalization, packed-pointer selection and distance flags, not a universal
circular half-open rule. Gate-order units are not native spline metres.
"""

from bisect import bisect_left, bisect_right
import math

DISTANCE_SENTINEL = 9.999999680285692e37


def normalize_closed(query, period):
    """Source signed trunc-remainder: zero/negative whole laps map to period."""
    q, length = float(query), float(period)
    if not math.isfinite(q) or not math.isfinite(length) or not 0 < length < DISTANCE_SENTINEL:
        raise ValueError('Finite query and positive period below the distance sentinel required')
    return math.fmod(q, length) + (length if q <= 0 else -0.0)


def _packed_closed(markers, period):
    rows = sorted(markers, key=lambda row: row['position'])
    if any(not math.isfinite(row['position']) or not 0 <= row['position'] < period for row in rows):
        raise ValueError('Closed marker position must lie in [0, period)')
    if len({row['position'] for row in rows}) != len(rows):
        raise ValueError('Closed marker coordinates must identify distinct source slots')
    if not rows:
        return None
    initial = rows[0]['position'] == 0
    real = [dict(position=row['position'], pointer=row) for row in rows]
    if initial:
        real.append(dict(position=period, pointer=rows[0]))
    skip_duplicate = initial and len(real) != 1
    return dict(
        real=real,
        initial_marker=initial,
        predecessor=real[-1 - int(skip_duplicate)]['pointer'],
        successor=real[int(skip_duplicate)]['pointer'],
    )


def query_closed(route, query_position):
    """Literal q1=q2 closed marker reference, with explicit source distances."""
    length = float(route['period'])
    q = float(query_position)
    normalized = normalize_closed(q, length)
    starts, ends = _packed_closed(route['starts'], length), _packed_closed(route['ends'], length)
    physical_alias = 0.0 if normalized == length else normalized
    result = dict(
        query_position=q,
        normalized_query=normalized,
        period=length,
        coordinate='native_origin_gate_order_reference',
        available=False,
        inside=False,
        start=None,
        end=None,
        status='cleared',
        start_distance=DISTANCE_SENTINEL,
        end_distance=DISTANCE_SENTINEL,
        on_end_marker=any(row['position'] == physical_alias for row in route['ends']),
    )
    if not starts or not ends:
        return result
    future = [row for row in ends['real'] if row['position'] > normalized]
    end = future[0]['pointer'] if future else ends['successor']
    pivot = normalize_closed(end['position'], length)
    prior = [row for row in starts['real'] if row['position'] < pivot]
    start = prior[-1]['pointer'] if prior else starts['predecessor']

    def distance(marker):
        delta = normalize_closed(marker['position'], length) - normalized
        return delta + length if delta < 0 else delta

    de, ds = distance(end), distance(start)
    filtered = DISTANCE_SENTINEL if ds <= 0 or ds >= de else ds
    return dict(
        result,
        available=True,
        status='associated',
        start=start,
        end=end,
        raw_start_distance=ds,
        start_distance=filtered,
        end_distance=de,
        distance_sentinel_used=filtered == DISTANCE_SENTINEL,
        inside=filtered > de,
        selected_end_normalized_position=pivot,
        end_used_terminal=not bool(future),
        start_used_predecessor=not bool(prior),
    )


def query_closed_brakes(route, query_position):
    """Source 66e830 per-point (q1=q2) selection, separate from curve credit.

    Raw outgoing-preferred gate coordinates bound each strict neighbor once;
    rejection does not search for another brake. Reference gate-order distances
    are not native spline metres. A START slot is one proven builder exclusion,
    not a complete model of curve eligibility or vehicle braking.
    """
    pair = query_closed(route, query_position)
    result = dict(
        corner_query=pair,
        status='wrapper_pair_unavailable_cleared',
        next_candidate=None,
        prior_candidate=None,
        next_brake=None,
        prior_brake=None,
        next_distance=DISTANCE_SENTINEL,
        prior_distance=DISTANCE_SENTINEL,
        next_rejection=None,
        prior_rejection=None,
        next_before_end_flag=False,
        next_curve_builder_known_skip=None,
        prior_curve_builder_known_skip=None,
        coordinate=pair['coordinate'],
        query_mode='source_closed_brake_query_q1_equals_q2',
    )
    if not pair['available']:
        return result
    table = _packed_closed(route.get('brakes', []), route['period'])
    if table is None:
        return dict(result, status='no_brake_table')
    q = pair['normalized_query']
    length = route['period']
    future = [row for row in table['real'] if row['position'] > q]
    previous = [row for row in table['real'] if row['position'] < q]
    selected = dict(
        next=future[0]['pointer'] if future else table['successor'],
        prior=previous[-1]['pointer'] if previous else table['predecessor'],
    )
    result.update(next_used_terminal=not bool(future), prior_used_predecessor=not bool(previous))
    lo, hi = pair['start']['position'], pair['end']['position']
    for label, brake in selected.items():
        result[label + '_candidate'] = brake
        raw = brake['position']
        if raw < lo:
            result[label + '_rejection'] = 'before_raw_start'
            continue
        if raw > hi:
            result[label + '_rejection'] = 'after_raw_end'
            continue
        at = normalize_closed(raw, length)
        distance = at - q if label == 'next' else q - at
        if distance < 0:
            distance += length
        result[label + '_brake'] = brake
        result[label + '_distance'] = distance
        if any(start['gate'] == brake['gate'] for start in route['starts']):
            result[label + '_curve_builder_known_skip'] = (
                'START slot: builder clears then skips per-route brake curve'
            )
    result['next_before_end_flag'] = pair['end_distance'] > result['next_distance']
    return dict(result, status='queried')


def native_position(route, legacy_order):
    """Map a bounded legacy inspection point to canonical native-origin order."""
    q = float(legacy_order)
    count = route['gate_count']
    if not math.isfinite(q) or not 0 <= q <= count:
        raise ValueError('Legacy point must be in the closed inspection gate-order domain')
    if q == count:
        q = 0.0
    index = int(q)
    fraction = q - index
    value = route['legacy_to_native_order'][index] + fraction
    return 0.0 if value == count else value


def _closed_route(root, seq, starts, ends, brakes, reasons):
    """Keep the public legacy sequence/metric; map markers to native from-gate order."""
    route = next(row for row in root.find('routes') if row.get('type') == 'track')
    first, last = int(route.get('from_link')), int(route.get('to_link'))
    links = [row for row in root.find('links') if first <= int(row.get('id')) <= last]
    origin = int(links[0].get('from_gate'))
    source_order = [origin] + [int(row.get('to_gate')) for row in links]
    native = source_order[:-1]
    lookup = {gate: i for i, gate in enumerate(native)}
    if (
        len(native) != len(seq)
        or len(set(native)) != len(native)
        or set(native) != set(seq)
        or source_order[-1] != origin
    ):
        reasons.append(dict(reason='closed source origin cannot be mapped to the inspection route', route='track'))
        return dict(
            gate_count=len(seq),
            starts=starts,
            ends=ends,
            spans=[],
            query_mode='source_closed_marker_query',
            literal_query_supported=False,
            basis='Source-order mapping is unavailable',
            source_gate_order_with_closing_duplicate=source_order,
        )
    data = dict(
        gate_count=len(seq),
        period=float(len(seq)),
        native_origin_gate=origin,
        native_origin_legacy_index=seq.index(origin),
        source_gate_order_with_closing_duplicate=source_order,
        legacy_to_native_order=[lookup[gate] for gate in seq],
        starts=[dict(row, position=float(lookup[row['gate']])) for row in starts],
        ends=[dict(row, position=float(lookup[row['gate']])) for row in ends],
        spans=[],
        brakes=[dict(row, position=float(lookup[row['gate']])) for row in brakes],
        query_mode='source_closed_marker_query',
        basis='Literal closed marker normalization/pointers/distance flags in native-origin gate-order reference units; not native spline metres',
        canonical_initial_gate_alias='raw query 0, normalized to period; positive whole-lap alias is kept distinct',
        literal_query_supported=True,
        full_lap_windows=[],
    )
    if len(seq) < 2:
        reasons.append(dict(reason='closed MAIN has no positive ordered construction period', route='track'))
        return data
    if bool(starts) != bool(ends):
        reasons.append(
            dict(
                reason='closed marker category has no counterpart; source query clears but construction assessment is incomplete',
                route='track',
            )
        )
    try:
        packed = _packed_closed(data['starts'], data['period'])
        data['collected_ends'] = _packed_closed(data['ends'], data['period'])
    except ValueError as error:
        reasons.append(
            dict(
                reason='closed marker table is outside the supported source domain',
                route='track',
                detail=str(error),
            )
        )
        data['literal_query_supported'] = False
        return data
    data['collected_starts'] = packed
    for end in data['ends']:
        if packed is None:
            break
        pivot = normalize_closed(end['position'], data['period'])
        prior = [row for row in packed['real'] if row['position'] < pivot]
        start = prior[-1]['pointer'] if prior else packed['predecessor']
        data['spans'].append(dict(start=start, end=end))
        if start['gate'] == end['gate']:
            data['full_lap_windows'].append(dict(start=start, end=end, span_order_units=data['period']))
    if data['full_lap_windows']:
        data['full_lap_construction'] = dict(
            status='source_assessed',
            native_brake_curve_available=False,
            basis='Raw S<=B<=E admits only a brake on the shared START/END gate; builder skips its per-route curve because the gate carries START; observed NEXT consumer does not rebuild it',
            scope='Explicit selected brake-curve credit only; other controller/VP fallbacks and vehicle physics are not assessed',
        )
        examples = {0.0, data['period']} | {row['start']['position'] for row in data['full_lap_windows']}
        data['construction_query_examples'] = [query_closed(data, q) for q in sorted(examples)]
    if any(row['position'] == 0 for row in data['starts'] + data['ends']):
        zero, lap = query_closed(data, 0.0), query_closed(data, data['period'])
        pair = lambda q: (
            None if q['start'] is None else q['start']['id'],
            None if q['end'] is None else q['end']['id'],
        )
        data['origin_alias'] = dict(
            canonical=zero, positive_lap=lap, differs=zero['inside'] != lap['inside'] or pair(zero) != pair(lap)
        )
    return data


def _events(rows, where):
    return sorted(
        (
            dict(id=int(row['id']), gate=int(row['gate_id']), index=where[int(row['gate_id'])])
            for row in rows
            if int(row['gate_id']) in where
        ),
        key=lambda row: row['index'],
    )


def query_open(route, query_index):
    """One source-derived marker window; never union several END→START spans."""
    q = float(query_index)
    if not math.isfinite(q) or not 0 <= q <= route['gate_count'] - 1:
        raise ValueError('Query must be a finite position in this ordered gate domain')
    starts, ends = route['starts'], route['ends']
    end_at = bisect_right([row['index'] for row in ends], q)
    result = dict(
        query_index=q, inside=False, on_end_marker=any(row['index'] == q for row in ends), start=None, end=None
    )
    if end_at == len(ends):
        return dict(result, status='no_future_end')
    end = ends[end_at]
    start_at = bisect_left([row['index'] for row in starts], end['index']) - 1
    result['end'] = end
    if start_at < 0:
        return dict(result, status='end_without_local_start')
    start = starts[start_at]
    result.update(start=start, inside=start['index'] <= q < end['index'])
    return dict(result, status='associated', lookahead_only=q < start['index'])


def association(root, sequences):
    """Validated raw XML -> raw provenance plus bounded per-route marker tables.

    The caller validates raw numeric fields, unique row IDs and references first.
    Unsupported domains stay explicit. Rows are never renamed or auto-repaired.
    A leading END without START is a known empty local association, not a clone
    of MAIN state. Unclosed STARTs still block a complete authoring assessment.
    """
    starts = [dict(row.attrib) for row in root.find('corner_start_lines')]
    ends = [dict(row.attrib) for row in root.find('corner_end_lines')]
    brakes = [dict(row.attrib) for row in root.find('brake_lines')]
    reasons = []
    if set(sequences) - {'track', 'pit'}:
        reasons.append(
            dict(
                reason='additional route types are outside the supported event domain',
                routes=sorted(set(sequences) - {'track', 'pit'}),
            )
        )
    mapped_gates = set(sequences['track']) | set(sequences['pit'])
    for name, rows in (('START', starts), ('END', ends), ('BRAKE', brakes)):
        if any(not 0 <= int(row['id']) <= 0xFFFFFFFF for row in rows):
            reasons.append(
                dict(reason='annotation ID is outside the supported nonnegative uint32 domain', table=name)
            )
        for row in rows:
            if int(row['gate_id']) not in mapped_gates:
                reasons.append(
                    dict(
                        reason='annotation is not on either supported route',
                        table=name,
                        id=int(row['id']),
                        gate=int(row['gate_id']),
                    )
                )
    if [int(row.get('id')) for row in root.find('gates')] != list(range(len(root.find('gates')))):
        reasons.append(dict(reason='source gate-index correspondence requires ordinal gate rows'))
    link_ids = [int(row.get('id')) for row in root.find('links')]
    if link_ids != sorted(set(link_ids)):
        reasons.append(dict(reason='source route filtering requires ordered unique link IDs'))
    for name, rows in (('START', starts), ('END', ends), ('BRAKE', brakes)):
        gates = [int(row['gate_id']) for row in rows]
        if len(gates) != len(set(gates)):
            reasons.append(dict(reason='multiple rows target one source Gate annotation slot', table=name))
    positions = {
        int(row.get('id')): tuple(float(row.find('position').get(c)) for c in 'xyz') for row in root.find('gates')
    }
    route_data = {}
    for kind, seq in sequences.items():
        if kind not in ('track', 'pit'):
            continue
        marker_gates = {int(row['gate_id']) for row in starts + ends + brakes}
        repeated_boundary = (
            kind == 'pit' and seq[0] == seq[-1] and len(set(seq)) == len(seq) - 1 and seq[0] not in marker_gates
        )
        if len(seq) != len(set(seq)) and not repeated_boundary:
            reasons.append(
                dict(reason='repeated Gate in one route is outside the ordered query domain', route=kind)
            )
        ambiguous_zero = any(
            math.dist(positions[a], positions[b]) == 0
            and not (kind == 'pit' and i in (0, len(seq) - 2) and not ({a, b} & marker_gates))
            for i, (a, b) in enumerate(zip(seq, seq[1:]))
        )
        if ambiguous_zero:
            reasons.append(
                dict(reason='coincident consecutive gates do not establish strict marker positions', route=kind)
            )
        if kind == 'track' and math.dist(positions[seq[-1]], positions[seq[0]]) == 0:
            reasons.append(
                dict(reason='coincident closing gates do not establish a positive MAIN inspection edge', route=kind)
            )
        where = {gate: i for i, gate in enumerate(seq)}
        ss, ee = _events(starts, where), _events(ends, where)
        data = dict(gate_count=len(seq), starts=ss, ends=ee, spans=[])
        if kind == 'track':
            data = _closed_route(root, seq, ss, ee, _events(brakes, where), reasons)
        else:
            data.update(
                query_mode='source_open_marker_query',
                basis='First END strictly after query; latest START strictly before that END; local [START, END) containment',
                prefix_end_rows=[],
                unclosed_start_rows=[],
                shadowed_start_rows=[],
            )
            used = set()
            for end in ee:
                at = bisect_left([row['index'] for row in ss], end['index']) - 1
                if at < 0:
                    data['prefix_end_rows'].append(
                        dict(
                            end=end,
                            status='end_without_local_start',
                            provenance='Open source consumer returns false; wrapper clears result',
                        )
                    )
                else:
                    start = ss[at]
                    used.add(start['id'])
                    data['spans'].append(dict(start=start, end=end))
            for start in ss:
                if not any(end['index'] > start['index'] for end in ee):
                    data['unclosed_start_rows'].append(start)
                elif start['id'] not in used:
                    data['shadowed_start_rows'].append(start)
            if data['unclosed_start_rows']:
                reasons.append(
                    dict(
                        reason='open PIT START has no strictly later END',
                        route=kind,
                        start_ids=[row['id'] for row in data['unclosed_start_rows']],
                    )
                )
        route_data[kind] = data
    return dict(
        status='unsupported' if reasons else 'supported_event_schema',
        basis='Source-derived open PIT and literal closed MAIN marker queries; separate inspection/VP metric domains',
        start_count=len(starts),
        end_count=len(ends),
        start_section_attributes=dict(root.find('corner_start_lines').attrib),
        end_section_attributes=dict(root.find('corner_end_lines').attrib),
        raw_start_lines=starts,
        raw_end_lines=ends,
        raw_brake_lines=brakes,
        reasons=reasons,
        routes=route_data,
    )
