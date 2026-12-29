"""Offline layout checks at the export boundary."""

import copy
import xml.etree.ElementTree as ET

import numpy as np

from . import side_markers as side, space_lines as space, connectors


def _limiter_types(item):
    return [a.get("Type") for a in item.iter("Attribute") if (a.get("Type") or "").lower() == "pit_lim_on"]


def connector_limiter(tm):
    """Match the historical geometry probe, including untyped and incomplete input.

    A missing marker gives an unknown margin. This lookup cannot authorize
    a speed profile, a repair export or a new track package.
    """
    typed = [el for el in tm.iter("MarkupElement") if _limiter_types(el)]
    rows = typed or [el for el in tm.iter("MarkupElement") if el.get("Name") == "pit_limiter_on"]
    return next((el for el in rows if (el.get("SplineName") or "pit_1") == "pit_1"), rows[0] if rows else None)


def profile_limiter(tm, *, require_type=False):
    """Bind one named pit_1 interval. A typed marker must agree with that binding."""
    rows = list(tm.iter("MarkupElement"))
    named = [el for el in rows if el.get("Name") == "pit_limiter_on" and el.get("SplineName") == "pit_1"]
    typed = [(el, kind) for el in rows for kind in _limiter_types(el)]
    if len(named) != 1:
        raise ValueError("Expected one pit_limiter_on on pit_1 matching pit_lim_on")
    if typed and (len(typed) != 1 or typed[0][0] is not named[0]):
        raise ValueError("Ambiguous pit limiter or conflicting pit_lim_on marker")
    if require_type and (not typed or typed[0][1] != "pit_lim_on"):
        raise ValueError("Export requires one explicit pit_lim_on attribute on pit_1")
    return named[0]


def _find_limiter_element(tm):
    return profile_limiter(tm, require_type=True)


def spline(ts, name):
    s = next(s for s in ts if s.get('name') == name)
    return np.array([[float(v) for v in k.get('position').split(',')] for k in s])


def station(P, q, *, spatial=False):
    """Arc distance along the open polyline P of q's nearest point in plan view."""
    a, d = P[:-1], np.diff(P, axis=0)
    axes = [0, 1, 2] if spatial else [0, 2]
    den = (d[:, axes] ** 2).sum(1)
    t = np.clip(((q - a)[:, axes] * d[:, axes]).sum(1) / np.maximum(den, 1.0e-12), 0, 1)
    error = np.linalg.norm((q - a - t[:, None] * d)[:, axes], axis=1)
    i = int(np.argmin(np.where(den > 1.0e-12, error, np.inf)))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))])
    return float(s[i] + t[i] * np.linalg.norm(d[i]))


def knot_station(P, u):
    x = u * (len(P) - 1)
    i = min(int(x), len(P) - 2)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return float(s[i] + (x - i) * (s[i + 1] - s[i]))


def passing(root, settings):
    thresholds = space.parameters(settings)
    gates, routes = side.graph(root)
    types = {}
    for gid, gate in gates.items():
        lengths = space.validate_waypoints(gate, required=True)
        types[gid] = space.classify_f32(lengths[5], lengths[6], thresholds)
    results, problems = [], []
    for route in routes:
        ids = route['gates']
        points, changes = space.anchors(ids, [types[i] for i in ids])
        others = {i for other in routes if other['id'] != route['id'] for i in other['gates']}
        internal = [i for i in ids[1:-1] if i not in others]
        # Require a branch to own its anchors, not depend on shared fork/merge
        # anchors which may be de-duplicated while the main route is created.
        owned = [i for i in points if i in internal] if not route['closed'] else list(points)
        if not points:
            problems.append(f"route {route['id']} ({route['type']}): no usable passing-space anchors")
        elif not route['closed'] and len(owned) < 2:
            problems.append(f"route {route['id']} ({route['type']}): fewer than two branch-owned anchors")
        results.append(
            dict(
                **route,
                gate_types=[types[i] for i in ids],
                anchors=[dict(gate=i, type=k) for i, k in points.items()],
                owned_anchor_gates=owned,
                transitions=changes,
            )
        )
    space.compiled_channels(results)
    for row in results:
        if row['compiled_count'] >= space.CHANNEL_LIMIT:
            problems.append(
                f"route {row['id']} ({row['type']}): ch6_passing_space "
                f"{row['compiled_count']} >= {space.CHANNEL_LIMIT}"
            )
    return dict(
        schema='passing-space-audit/1',
        passed=not problems,
        problems=problems,
        settings=settings,
        routes=results,
        runtime_verified=False,
    )


def _settings(package):
    settings = dict(space.STOCK)
    for row in package.manifest["activation"].get("track_overrides", ()):
        if row.get("path") in space.PATHS:
            settings[space.PATHS[row["path"]]] = float(row["value"])
    expected = f"tracks.Track[_metadata_={package.manifest['track_code']}]"
    for row in package.operations:
        if row.get("field") in space.PATHS:
            if row.get("select") != expected or row.get("op") != "set" or "value_from" in row:
                raise ValueError("An explicit space_lines value and track selector are required")
            settings[space.PATHS[row["field"]]] = float(row["value"])
    space.parameters(settings)
    return settings


def channels(root, settings):
    gates, routes = side.graph(root)
    if (
        len(routes) != 2
        or {r["type"] for r in routes} != {"track", "pit"}
        or len({r["id"] for r in routes}) != 2
        or any(r["closed"] != (r["type"] == "track") for r in routes)
    ):
        raise ValueError("Export requires one closed Main and one open pit route")
    main, pit = (next(r["gates"] for r in routes if r["type"] == k) for k in ("track", "pit"))
    if (
        len(main) < 6
        or len(pit) < 5
        or pit[0] not in main
        or pit[-1] not in main
        or set(pit[1:-1]).intersection(main)
    ):
        raise ValueError("Unsupported pit fork, merge or shared gate")
    report = passing(root, settings)
    if not report["passed"]:
        raise ValueError("Invalid passing-space channels. " + " ".join(report["problems"]))
    sides = side.compile_channels(root, gates, routes)
    if not sides.resolved:
        raise ValueError("Cannot establish ch0 marker ownership. " + sides.problem)

    def flags(name):
        ids = [int(el.get("gate_id")) for el in root.find(name)] if root.find(name) is not None else []
        if not set(ids) <= gates.keys():
            raise ValueError("Unknown gate in " + name)
        return ids

    entries = [
        flags(name)
        for name in ("brake_lines", "corner_end_lines", "corner_start_lines", "unused_lines", "retire_lines")
    ]
    counts = {}
    for route in report["routes"]:
        totals = [sides.count(route), *(side.flag_count(route, ids) for ids in entries), route["compiled_count"]]
        if max(totals) >= space.CHANNEL_LIMIT or not route["transitions"]:
            raise ValueError(f"Marker limit or missing space transition on {route['type']}")
        counts[route["type"]] = {f"ch{i}": n for i, n in enumerate(totals)}
    return counts


def _zones(tm):
    required = {
        ("maintrack", "safety_car_main"),
        ("maintrack", "pit_ai_yield"),
        ("pit_1", "show_pitstop_zone"),
        ("pit_1", "pit_lim_on"),
    }
    found = set()
    for element in _markup_list(tm).findall("MarkupElement"):
        name = element.get("SplineName")
        for attribute in element.iter("Attribute"):
            key = name, attribute.get("Type", "").lower()
            if key not in required:
                continue
            start, end = (float(element.get(field, "nan")) for field in ("Start", "End"))
            if not (0 <= start <= 1 and 0 <= end <= 1 and start != end and (name != "pit_1" or start < end)):
                raise ValueError("Invalid interval for " + key[1])
            found.add(key)
    return required - found


def _markup_list(tm):
    groups = tm.findall("MarkupList")
    if len(groups) != 1:
        raise ValueError("Pit checks require one TM MarkupList")
    return groups[0]


def _legacy_yield(tm):
    """Recognise only the exact misplaced marker written by earlier previews."""
    elements = set(_markup_list(tm))
    outside = [el for el in tm.iter("MarkupElement") if el not in elements]
    if not outside:
        return None
    if len(outside) == 1 and outside[0] in tm:
        item = outside[0]
        if (item.get("Name") == "ai_override_pityield" and item.get("SplineName") == "maintrack"
                and item.get("Colour") == "1.000, 0.500, 0.000, 1.000"
                and set(item.attrib) == {"Name", "Start", "End", "SplineName", "Colour"}
                and [e.tag for e in item.iter()] == ["MarkupElement", "Attributes", "Attribute", "Properties"]
                and not item[0].attrib and item[0][0].attrib == {"Type": "pit_ai_yield"}
                and not item[0][0][0].attrib):
            return item
    raise ValueError("Unexpected markup outside TM MarkupList")


def _add_yield(tm, ts, gate):
    from .track_axis import KnotAxis

    if any(e.get("Name") == "ai_override_pityield" for e in tm.iter("MarkupElement")):
        raise ValueError("Existing pit yield markup has an incompatible type")
    main = KnotAxis.read(ts, "maintrack")
    if main.length <= 120.:
        raise ValueError("Incompatible maintrack for pit yield repair")
    centre = main.project([gate])[0][0]
    start, stop = [main.knot((centre+d) % main.length) for d in (-60., 60.)]
    item = ET.SubElement(
        _markup_list(tm), "MarkupElement", Name="ai_override_pityield", SplineName="maintrack",
        Start=format(start, ".12g"), End=format(stop, ".12g"),
    )
    properties = ET.SubElement(ET.SubElement(item, "Attributes"), "Attribute", Type="pit_ai_yield")
    ET.SubElement(properties, "Properties")


def validate(package, *, repair=False, pit_kph=60.0):
    """Check all layout invariants before calculating any exportable payload.

    Repairs are opt-in and affect only in-memory roots. Use the established
    60 m approach/exit envelope around the fork in the absence of a yield.
    """
    ais, ts, tm = (package.roots[k] for k in ("AISplineData", "TrackSpace", "TM"))
    if not 0 < pit_kph <= 360:
        raise ValueError("Invalid pit speed for connector checks")
    settings = _settings(package)
    side.graph(ais)
    limiter = _find_limiter_element(tm)
    pit = spline(ts, "pit_1")
    if len(pit) < 2 or pit.shape[1:] != (3,) or not np.isfinite(pit).all():
        raise ValueError("Invalid pit_1 geometry")
    misplaced = _legacy_yield(tm)
    missing = _zones(tm)
    if misplaced is not None and (not repair or ("maintrack", "pit_ai_yield") not in missing):
        raise ValueError("Misplaced pit yield outside MarkupList. Check for duplicates or use --repair-pit")
    changes = []
    opts = dict(ts_root=ts, tm_root=tm, pit_speed_limit_kph=pit_kph)
    links = connectors.inspect_connectors(ais, **opts)
    if not links["passed"] and repair:
        proposal, edits = connectors.repair_root(ais, **opts)
        # Keep a valid junction byte-for-byte, even if a different junction
        # would give a lower turn angle.
        revised = copy.deepcopy(ais)
        table = {int(link.get("id")): link for link in revised.find("links")}
        for section, key in (("entry", "from_gate"), ("exit", "to_gate")):
            if links[section]["issues"]:
                row = edits[section]
                table[row["link"]].set(key, str(row[key][1]))
                changes.append(dict(resource="AISplineData", junction=section, **row))
        ais = revised
        links = connectors.inspect_connectors(ais, **opts)
    if not links["passed"]:
        raise ValueError(
            "Invalid pit junction. "
            + " ".join(links["problems"])
            + " Use --repair-pit to try relinking the affected end."
        )
    data = connectors._route_data(ais)
    if missing == {("maintrack", "pit_ai_yield")} and repair:
        tm = copy.deepcopy(tm)
        if misplaced is not None:
            tm.remove(_legacy_yield(tm))
        _add_yield(tm, ts, data["P3"][data["entry_gate"]])
        changes.append(dict(resource="TM", zone="pit_ai_yield", half_width_m=60.0,
                            relocated=misplaced is not None))
        missing = _zones(tm)
    if missing:
        detail = ", ".join(sorted(f"{key} on {route}" for route, key in missing))
        raise ValueError(
            "Missing mandatory markup. "
            + detail
            + (
                ". Use --repair-pit for a missing yield zone."
                if len(missing) == 1 and ("maintrack", "pit_ai_yield") in missing
                else ""
            )
        )
    start = knot_station(pit, float(limiter.get("Start")))
    first = station(pit, data["P3"][data["pit_interior"][0]], spatial=True)
    margin = links["entry"]["braking_margin_m"]
    if not first < start - 1.0e-9 or margin is None or margin < 5.0:
        raise ValueError("Pit entry must precede the limiter with adequate braking distance")
    counts = channels(ais, settings)
    if changes:
        package.roots.update(AISplineData=ais, TM=tm)
    return dict(
        pit=links,
        entry_lead_m=start - first,
        pit_speed_check_kph=pit_kph,
        channels=counts,
        space_lines=settings,
        changes=changes,
        runtime_verified=False,
    )
