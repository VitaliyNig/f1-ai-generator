"""Check and relink pit junctions without moving any gate, width or racing line."""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET

import numpy as np

from . import native_ai_curve as NC

MIN_AHEAD = 8.0  # m target forward chord along main/pit tangent
MIN_AHEAD_PRESERVE = 7.0  # m lower bound for preserved junctions
MAX_ENTRY_TURN = 12.0  # deg target peel-off angle
MAX_EXIT_TURN = 6.0  # deg target merge angle when relinking
MAX_PRESERVE_TURN = 14.0  # deg tolerated for preserved junctions
MAX_FALLBACK_TURN = 26.0  # deg street hairpin fallback
MIN_ENTRY_RADIUS = 35.0  # m BuildGraph minimum junction radius on normal/fast approaches
MIN_JUNCTION_RADIUS = 8.0  # m project floor for an already assembled fork/join
SEARCH = 12  # main gates searched upstream/downstream
JUNCTION_TAGS = ('corner_start_line', 'corner_end_line', 'brake_line')


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip((u @ v) / (nu * nv), -1.0, 1.0))))


def _route_data(root: ET.Element) -> dict:
    gates = {int(g.get('id')): g for g in root.find('gates')}
    links_el = list(root.find('links'))
    links_by_id = {int(e.get('id')): e for e in links_el}
    routes = {r.get('type'): r for r in root.find('routes')}
    main_r = routes['track']
    pit_r = routes['pit']
    main_edges = [links_by_id[i] for i in range(int(main_r.get('from_link')), int(main_r.get('to_link')) + 1)]
    pit_edges = [links_by_id[i] for i in range(int(pit_r.get('from_link')), int(pit_r.get('to_link')) + 1)]
    main_ids = [int(e.get('to_gate')) for e in main_edges]
    pit_interior = [int(e.get('to_gate')) for e in pit_edges[:-1]]
    entry_link_id = int(pit_r.get('from_link'))
    exit_link_id = int(pit_r.get('to_link'))
    entry_gate = int(pit_edges[0].get('from_gate'))
    exit_gate = int(pit_edges[-1].get('to_gate'))

    P3 = {gid: np.array([float(g.find('position').get(c)) for c in 'xyz'], dtype=float) for gid, g in gates.items()}
    exact_markers = set()
    hard_2gate_markers = set()
    for tag in JUNCTION_TAGS:
        for el in root.iter(tag):
            gid = int(el.get('gate_id'))
            exact_markers.add(gid)
            if tag in ('brake_line', 'corner_start_line'):
                hard_2gate_markers.add(gid)
    return dict(
        gates=gates,
        P3=P3,
        main_ids=main_ids,
        pit_interior=pit_interior,
        entry_link_id=entry_link_id,
        exit_link_id=exit_link_id,
        entry_gate=entry_gate,
        exit_gate=exit_gate,
        exact_markers=exact_markers,
        hard_2gate_markers=hard_2gate_markers,
    )


def _main_tangent_xz(P3: dict, main_ids: list[int], idx: int) -> np.ndarray:
    n = len(main_ids)
    d = P3[main_ids[(idx + 1) % n]][[0, 2]] - P3[main_ids[(idx - 1) % n]][[0, 2]]
    norm = float(np.linalg.norm(d))
    return d / max(norm, 1e-9)


def _local_main_radius(P3: dict, main_ids: list[int], idx: int) -> float:
    n = len(main_ids)
    if n < 5:
        return 500.0
    pts = np.array([P3[main_ids[(idx + o) % n]] for o in (-2, -1, 0, 1, 2)], dtype=float)
    try:
        kap = NC.coefficient_max_curvature(NC.coefficients(pts))['curvature']
        return float(1.0 / max(kap, 1e-9))
    except ValueError:
        return 500.0


def _junction_buildgraph_min_radius(chain_3d: np.ndarray) -> float:
    try:
        kap = NC.coefficient_max_curvature(NC.coefficients(chain_3d))['curvature']
        return float(1.0 / max(kap, 1e-9))
    except ValueError:
        return 0.0


def _marker_clearance_ok(
    main_ids: list[int], idx: int, exact_markers: set[int], hard_2gate_markers: set[int], *, moved: bool
) -> bool:
    n = len(main_ids)
    gid = main_ids[idx]
    if gid in exact_markers:
        return False
    if not moved:
        return True
    for step in (-2, -1, 1, 2):
        if main_ids[(idx + step) % n] in hard_2gate_markers:
            return False
    return True


def _braking_margin_before_limiter(
    fork_pos: np.ndarray,
    pit_pts: np.ndarray,
    ts_root,
    tm_root,
    main_radius_m: float,
    pit_speed_limit_kph: float = 80.0,
) -> float | None:
    """Available distance minus required braking distance to reach pitSpeedLimit >= 5 m before pit_lim_on."""
    if ts_root is None or tm_root is None:
        return None
    from . import layout_guards as PG

    lim_el = PG._find_limiter_element(tm_root)
    if lim_el is None:
        return None
    P_ts = PG.spline(ts_root, lim_el.get('SplineName') or 'pit_1')
    lim_start_m = PG.knot_station(P_ts, float(lim_el.get('Start')))
    p0_st = PG.station(P_ts, pit_pts[0])
    avail_m = float(np.linalg.norm((pit_pts[0] - fork_pos)[[0, 2]]) + max(0.0, lim_start_m - p0_st))
    v_lim = float(pit_speed_limit_kph) / 3.6
    # Estimate realistic peel-off approach speed (capped by local main corner radius)
    v_est = min(68.0, math.sqrt(max(1.0, min(main_radius_m, 250.0) * 18.0)))
    if v_est <= v_lim:
        return avail_m
    # Conservative F2/wet-safe pit-entry deceleration (~22 m/s^2)
    req_m = (v_est * v_est - v_lim * v_lim) / (2.0 * 22.0)
    return float(avail_m - req_m)


def _select_entry_index(
    data: dict, *, ts_root=None, tm_root=None, pit_speed_limit_kph: float = 80.0
) -> tuple[int, dict]:
    P3 = data['P3']
    main_ids = data['main_ids']
    pit_ids = data['pit_interior']
    n = len(main_ids)
    m0_idx = main_ids.index(data['entry_gate'])
    p0 = P3[pit_ids[0]]
    p1 = P3[pit_ids[1]]
    p2 = P3[pit_ids[2]]

    def evaluate(k: int) -> dict:
        idx = (m0_idx - k) % n
        mg = main_ids[idx]
        m_prev = main_ids[(idx - 1) % n]
        t_m = _main_tangent_xz(P3, main_ids, idx)
        d = p0[[0, 2]] - P3[mg][[0, 2]]
        along = float(d @ t_m)
        ang = _angle(d, t_m)
        r_main = _local_main_radius(P3, main_ids, idx)
        chain = np.array([P3[m_prev], P3[mg], p0, p1, p2], dtype=float)
        r_min = _junction_buildgraph_min_radius(chain)
        # Required radius scales down on low-speed hairpin entries (e.g. Monaco Rascasse R_main ~ 22 m -> R_req ~ 15 m)
        v_est = min(62.0, math.sqrt(max(1.0, min(r_main, 220.0) * 14.0)))
        r_req = min(MIN_ENTRY_RADIUS, max(12.0, (v_est * v_est) / (1.35 * 9.80665) * 0.45))
        chord_prev = float(np.linalg.norm((P3[mg] - P3[m_prev])[[0, 2]]))
        l_min = MIN_AHEAD if k > 0 else min(MIN_AHEAD, max(5.5, 0.85 * chord_prev))
        brk_margin = _braking_margin_before_limiter(
            P3[mg], np.array([p0, p1]), ts_root, tm_root, r_main, pit_speed_limit_kph
        )
        clean = _marker_clearance_ok(
            main_ids, idx, data['exact_markers'], data['hard_2gate_markers'], moved=(k > 0)
        )
        return dict(
            k=k,
            idx=idx,
            gate=mg,
            along_m=along,
            turn_deg=ang,
            r_min_m=r_min,
            r_req_m=r_req,
            l_min_m=l_min,
            braking_margin_m=brk_margin,
            marker_clean=clean,
        )

    cands = [evaluate(k) for k in range(0, min(SEARCH + 1, n))]
    # Tier 1: Strict T-04 criteria (if k==0 already meets preserved baseline bounds, keep k==0!)
    c0 = cands[0]
    if (
        c0['along_m'] >= c0['l_min_m']
        and c0['turn_deg'] <= MAX_PRESERVE_TURN
        and c0['r_min_m'] >= c0['r_req_m']
        and c0['marker_clean']
        and (c0['braking_margin_m'] is None or c0['braking_margin_m'] >= 5.0)
    ):
        return c0['idx'], c0

    tier1 = [
        c
        for c in cands[1:]
        if c['along_m'] >= MIN_AHEAD
        and c['turn_deg'] <= MAX_ENTRY_TURN
        and c['r_min_m'] >= c['r_req_m']
        and c['marker_clean']
        and (c['braking_margin_m'] is None or c['braking_margin_m'] >= 5.0)
    ]
    if tier1:
        return tier1[0]['idx'], tier1[0]

    # Tier 2: Relaxed angle/radius for tight street/hairpin entries while strictly forbidding backward edges & markers
    tier2 = [
        c
        for c in cands
        if c['along_m'] >= 4.0 and c['turn_deg'] <= MAX_FALLBACK_TURN and c['r_min_m'] >= 8.0 and c['marker_clean']
    ]
    if tier2:
        return tier2[0]['idx'], tier2[0]

    # Tier 3: Legacy compatibility fallback (strictly preserving >=2-gate marker clearance whenever available)
    tier3_clean = [c for c in cands if c['along_m'] > 1.0 and c['turn_deg'] < 35.0 and c['marker_clean']]
    if tier3_clean:
        return tier3_clean[0]['idx'], tier3_clean[0]
    tier3 = [
        c for c in cands if c['along_m'] > 1.0 and c['turn_deg'] < 35.0 and c['gate'] not in data['exact_markers']
    ]
    if not (tier3):
        raise ValueError('no forward main gate behind the first pit gate within search window')
    return tier3[0]['idx'], tier3[0]


def _select_exit_index(data: dict) -> tuple[int, dict]:
    P3 = data['P3']
    main_ids = data['main_ids']
    pit_ids = data['pit_interior']
    n = len(main_ids)
    m1_idx = main_ids.index(data['exit_gate'])
    p_last = P3[pit_ids[-1]]
    p_prev1 = P3[pit_ids[-2]]
    p_prev2 = P3[pit_ids[-3]] if len(pit_ids) >= 3 else p_prev1 - (p_last - p_prev1)
    u_pit = p_last[[0, 2]] - p_prev1[[0, 2]]
    u_pit /= max(float(np.linalg.norm(u_pit)), 1e-9)

    def evaluate(k: int) -> dict:
        idx = (m1_idx + k) % n
        mg = main_ids[idx]
        m_next = main_ids[(idx + 1) % n]
        t_m = _main_tangent_xz(P3, main_ids, idx)
        d = P3[mg][[0, 2]] - p_last[[0, 2]]
        along_main = float(d @ t_m)
        along_pit = float(d @ u_pit)
        ang_main = _angle(d, t_m)
        ang_pit = _angle(d, u_pit)
        chain = np.array([p_prev2, p_prev1, p_last, P3[mg], P3[m_next]], dtype=float)
        r_min = _junction_buildgraph_min_radius(chain)
        clean = _marker_clearance_ok(
            main_ids, idx, data['exact_markers'], data['hard_2gate_markers'], moved=(k > 0)
        )
        return dict(
            k=k,
            idx=idx,
            gate=mg,
            along_m=min(along_main, along_pit),
            along_main_m=along_main,
            turn_deg=max(ang_main, ang_pit),
            ang_main_deg=ang_main,
            ang_pit_deg=ang_pit,
            r_min_m=r_min,
            marker_clean=clean,
        )

    cands = [evaluate(k) for k in range(0, min(SEARCH + 1, n))]
    c0 = cands[0]
    if (
        c0['along_m'] >= MIN_AHEAD_PRESERVE
        and c0['turn_deg'] <= MAX_PRESERVE_TURN
        and c0['r_min_m'] >= 25.0
        and c0['marker_clean']
    ):
        return c0['idx'], c0

    tier1 = [
        c
        for c in cands[1:]
        if c['along_m'] >= MIN_AHEAD
        and c['ang_main_deg'] <= MAX_EXIT_TURN
        and c['turn_deg'] <= 12.0
        and c['r_min_m'] >= 35.0
        and c['marker_clean']
    ]
    if tier1:
        return tier1[0]['idx'], tier1[0]

    tier2 = [
        c
        for c in cands
        if c['along_m'] >= 5.0 and c['turn_deg'] <= MAX_FALLBACK_TURN and c['r_min_m'] >= 15.0 and c['marker_clean']
    ]
    if tier2:
        return tier2[0]['idx'], tier2[0]

    tier3_clean = [c for c in cands if c['along_m'] > 1.0 and c['turn_deg'] < 35.0 and c['marker_clean']]
    if tier3_clean:
        return tier3_clean[0]['idx'], tier3_clean[0]
    tier3 = [
        c for c in cands if c['along_m'] > 1.0 and c['turn_deg'] < 35.0 and c['gate'] not in data['exact_markers']
    ]
    if not (tier3):
        raise ValueError('no forward main gate ahead of the last pit gate within search window')
    return tier3[0]['idx'], tier3[0]


class InsufficientGates(ValueError):
    """There are too few native gates to evaluate a junction."""


class InvalidGateCoordinates(ValueError):
    """A junction contains a nonfinite coordinate."""


def inspect_connectors(root: ET.Element, *, ts_root=None, tm_root=None, pit_speed_limit_kph: float = 80.0) -> dict:
    """Verify pit entry/exit connectors for forward progress, BuildGraph junction curvature, and marker separation."""
    data = _route_data(root)
    P3 = data['P3']
    main_ids = data['main_ids']
    pit_ids = data['pit_interior']
    n = len(main_ids)
    if len(pit_ids) < 3 or n < 3:
        raise InsufficientGates("At least three main and three interior pit gates are required.")
    if not np.isfinite(list(P3.values())).all():
        raise InvalidGateCoordinates("Invalid gate coordinates at a pit connector.")

    fi = main_ids.index(data['entry_gate'])
    ji = main_ids.index(data['exit_gate'])
    tf = _main_tangent_xz(P3, main_ids, fi)
    tj = _main_tangent_xz(P3, main_ids, ji)
    u_pit = P3[pit_ids[-1]][[0, 2]] - P3[pit_ids[-2]][[0, 2]]
    u_pit /= max(float(np.linalg.norm(u_pit)), 1e-9)

    df = P3[pit_ids[0]][[0, 2]] - P3[data['entry_gate']][[0, 2]]
    dj = P3[data['exit_gate']][[0, 2]] - P3[pit_ids[-1]][[0, 2]]
    fork_dot = float(df @ tf)
    join_dot = float(min(dj @ tj, dj @ u_pit))
    fork_turn = _angle(df, tf)
    join_turn = max(_angle(dj, tj), _angle(dj, u_pit))

    entry_chain = np.array(
        [P3[main_ids[(fi - 1) % n]], P3[data['entry_gate']], P3[pit_ids[0]], P3[pit_ids[1]], P3[pit_ids[2]]]
    )
    exit_chain = np.array(
        [
            P3[pit_ids[-3]] if len(pit_ids) >= 3 else 2 * P3[pit_ids[-2]] - P3[pit_ids[-1]],
            P3[pit_ids[-2]],
            P3[pit_ids[-1]],
            P3[data['exit_gate']],
            P3[main_ids[(ji + 1) % n]],
        ]
    )
    r_entry = _junction_buildgraph_min_radius(entry_chain)
    r_exit = _junction_buildgraph_min_radius(exit_chain)
    r_main = _local_main_radius(P3, main_ids, fi)
    brk_margin = _braking_margin_before_limiter(
        P3[data['entry_gate']],
        np.array([P3[pit_ids[0]], P3[pit_ids[1]]]),
        ts_root,
        tm_root,
        r_main,
        pit_speed_limit_kph,
    )

    problems = []
    entry_issues, exit_issues = [], []
    if fork_dot <= 0.0:
        entry_issues.append('direction')
        problems.append(f"pit fork edge {data['entry_gate']}->{pit_ids[0]} steps backwards ({fork_dot:+.2f} m)")
    if join_dot <= 0.0:
        exit_issues.append('direction')
        problems.append(f"pit join edge {pit_ids[-1]}->{data['exit_gate']} steps backwards ({join_dot:+.2f} m)")
    if r_entry < MIN_JUNCTION_RADIUS:
        entry_issues.append('radius')
        problems.append(f"pit fork BuildGraph min radius {r_entry:.2f} m < {MIN_JUNCTION_RADIUS:.1f} m (cusp/kink)")
    if r_exit < MIN_JUNCTION_RADIUS:
        exit_issues.append('radius')
        problems.append(f"pit join BuildGraph min radius {r_exit:.2f} m < {MIN_JUNCTION_RADIUS:.1f} m (cusp/kink)")
    if data['entry_gate'] in data['exact_markers']:
        entry_issues.append('marker')
        problems.append(f"pit fork gate {data['entry_gate']} carries a corner/brake line")
    if data['exit_gate'] in data['exact_markers']:
        exit_issues.append('marker')
        problems.append(f"pit join gate {data['exit_gate']} carries a corner/brake line")

    return dict(
        passed=not problems,
        problems=problems,
        entry=dict(
            issues=entry_issues,
            fork_gate=data['entry_gate'],
            first_pit_gate=pit_ids[0],
            forward_dot_m=round(fork_dot, 3),
            turn_deg=round(fork_turn, 2),
            buildgraph_min_radius_m=round(r_entry, 2),
            braking_margin_m=None if brk_margin is None else round(brk_margin, 2),
        ),
        exit=dict(
            issues=exit_issues,
            last_pit_gate=pit_ids[-1],
            join_gate=data['exit_gate'],
            forward_dot_m=round(join_dot, 3),
            turn_deg=round(join_turn, 2),
            buildgraph_min_radius_m=round(r_exit, 2),
        ),
    )


def repair_root(
    root: ET.Element, *, ts_root=None, tm_root=None, pit_speed_limit_kph: float = 80.0
) -> tuple[ET.Element, dict]:
    """Repair pit entry/exit connector links on an ElementTree root."""
    out = copy.deepcopy(root)
    data = _route_data(out)
    entry_idx, entry_meta = _select_entry_index(
        data, ts_root=ts_root, tm_root=tm_root, pit_speed_limit_kph=pit_speed_limit_kph
    )
    exit_idx, exit_meta = _select_exit_index(data)
    new_entry = data['main_ids'][entry_idx]
    new_exit = data['main_ids'][exit_idx]

    # Enforce hard assertion against brake/corner_start collision on moved connectors
    if not (new_entry not in data['exact_markers']):
        raise ValueError(f'fork landed on annotated gate {new_entry}')
    if not (new_exit not in data['exact_markers']):
        raise ValueError(f'join landed on annotated gate {new_exit}')

    links_by_id = {int(e.get('id')): e for e in out.find('links')}
    links_by_id[data['entry_link_id']].set('from_gate', str(new_entry))
    links_by_id[data['exit_link_id']].set('to_gate', str(new_exit))

    report = dict(
        entry=dict(
            link=data['entry_link_id'],
            from_gate=[data['entry_gate'], new_entry],
            turn_deg=round(entry_meta['turn_deg'], 1),
            forward_dot_m=round(entry_meta['along_m'], 2),
            buildgraph_min_radius_m=round(entry_meta['r_min_m'], 2),
        ),
        exit=dict(
            link=data['exit_link_id'],
            to_gate=[data['exit_gate'], new_exit],
            turn_deg=round(exit_meta['turn_deg'], 1),
            forward_dot_m=round(exit_meta['along_m'], 2),
            buildgraph_min_radius_m=round(exit_meta['r_min_m'], 2),
        ),
    )
    return out, report
