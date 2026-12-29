"""Compile AISpline ch0 in gate order (Steam 1.27 BuildGraph 0x14067d550).

IDs belong to marker creation, while the per-route buffer holds occurrences of
the final gate pointers. A later branch can replace an earlier Main pointer.
This module is shared by the editor preview, the export guard and ERSBoost.
"""

from dataclasses import dataclass

from .space_lines import f32, validate_waypoints


@dataclass(frozen=True)
class Marker:
    gate: int
    route: int
    kind: str
    side: int
    previous: int | None


@dataclass(frozen=True)
class Index:
    markers: tuple[Marker, ...]
    channels: dict[int, tuple[int, ...]]
    main_ids: tuple[int, ...]
    problem: str = ""
    possible: frozenset[int] = frozenset()

    @property
    def resolved(self):
        return not self.problem

    def count(self, route):
        """For an unsupported graph each gate occurrence is an upper bound of one."""
        if self.resolved:
            return len(self.channels[route["id"]])
        return sum(g in self.possible for g in route["gates"])


def graph(root):
    """Extract gates and continuous routes from either full BXML or minimal test XML."""
    gates_node = root.find("gates")
    links_node = root.find("links")
    routes_node = root.find("routes")
    if gates_node is None or links_node is None or routes_node is None:
        raise ValueError("Missing gate, link or route sections in AISplineData.")
    for tag, attr, node in (
        ("gates", "num_gates", gates_node),
        ("links", "num_links", links_node),
        ("routes", "num_routes", routes_node),
    ):
        declared = node.get(attr)
        if declared is not None and int(declared) != len(node):
            raise ValueError("Invalid declared item count in " + tag)
    gates = {int(g.get("id")): g for g in gates_node}
    links = {int(e.get("id")): e for e in links_node}
    if len(gates) != len(gates_node) or len(links) != len(links_node):
        raise ValueError("Repeated gate or link ID in AISplineData.")
    routes = []
    for idx, route in enumerate(routes_node):
        rid = int(route.get("id", idx))
        first, last = int(route.get("from_link")), int(route.get("to_link"))
        if first > last or any(i not in links for i in range(first, last + 1)):
            raise ValueError("Route link range invalid.")
        edges = [links[i] for i in range(first, last + 1)]
        ids = [int(edges[0].get("from_gate"))]
        for edge in edges:
            if int(edge.get("from_gate")) != ids[-1]:
                raise ValueError("Disconnected route links.")
            ids.append(int(edge.get("to_gate")))
        if any(i not in gates for i in ids):
            raise ValueError("A route references missing gates.")
        closed = ids[0] == ids[-1]
        if len(set(ids)) != len(ids) - int(closed):
            raise ValueError(f"Route {rid} repeats internal gates.")
        routes.append(dict(id=rid, type=route.get("type"), gates=ids, closed=closed))
    return gates, routes


def flag_count(route, flags):
    """Count first from_gate and every to_gate, retaining the XML multiplicity guard."""
    seq = route["gates"]
    gates = set(seq)
    return sum(g in gates for g in flags) + int(route["closed"] and seq[0] in flags)


class _Unresolved(ValueError):
    """No defensible global ID ordering for this layout."""


def _arcs(main, path, closed, starts, ends):
    # BuildGraph searches forward for End, then backtracks to the corresponding
    # Start. The first End on a loop may belong to a Start before the seam.
    if closed:
        if path[0] in ends:
            raise _Unresolved("Corner ends at the origin of the main route.")
        route = main
    else:
        if path[0] not in main or path[-1] not in main:
            raise _Unresolved("A branch is disconnected from the main route.")
        route = path
    # An End can be any to_gate, including the Pit merge. A Start can
    # be any from_gate, including the fork. The converse is not true.
    cuts = [
        i
        for i, g in enumerate(route)
        if (g in starts and (closed or i < len(route) - 1)) or (g in ends and (closed or i > 0))
    ]
    for j, stop in enumerate(cuts):
        gate = route[stop]
        if j or closed:
            begin = cuts[j - 1]
            if (route[begin] in starts) == (gate in starts):
                raise _Unresolved(f"Unpaired corner boundaries before gate {gate}.")
            if gate in ends:
                yield route[begin : stop + 1] if j else route[begin:] + route[: stop + 1]
        elif gate in ends:
            fork = main.index(path[0])
            prior = main[fork:] + main[:fork]
            k = next((i for i in reversed(range(len(prior))) if prior[i] in starts), None)
            if k is None:
                raise _Unresolved("Missing main corner start for the first branch end.")
            yield prior[k:] + path[: stop + 1]
    if not closed and cuts and path[cuts[-1]] in starts:
        # The last open Start can continue past the merge to an End on Main.
        merge = main.index(path[-1])
        following = main[merge + 1 :] + main[: merge + 1]
        k = next((i for i, g in enumerate(following) if g in ends), None)
        if k is None:
            raise _Unresolved("Missing last corner end on an open branch.")
        yield path[cuts[-1] :] + following[: k + 1]


def _widths(gate):
    lengths = validate_waypoints(gate)
    if lengths is None:
        raise _Unresolved(f"Missing indexed waypoints at gate {gate.get('id')}.")
    # 0x14067ebb4..0x14067ebce. Round inputs AND differences. A tie is
    # neither a crossing nor a reason to invert the last emitted side.
    left, right, line = map(f32, lengths[2:5])
    return f32(line - left), f32(right - line)


def _compile(gates, routes, starts, ends):
    if starts & ends:
        raise _Unresolved("Corner starts and ends at the same gate.")
    if (
        not routes[0]["closed"]
        or routes[0]["type"] != "track"
        or any(r["type"] != "pit" or r["closed"] for r in routes[1:])
    ):
        raise _Unresolved("Expected a closed main route and open pit branches.")
    main = routes[0]["gates"][:-1]
    if not (starts | ends).issubset(g for r in routes for g in r["gates"]):
        raise _Unresolved("Corner gates outside the route graph.")
    markers, live, widths = [], {}, {}

    def emit(gate, rid, kind, side):
        idx = len(markers)
        markers.append(Marker(gate, rid, kind, int(side), live.get(gate)))
        live[gate] = idx

    for r in routes:
        path, rid = r["gates"], r["id"]
        for arc in _arcs(main, path, r["closed"], starts, ends):
            if not arc or arc[0] not in starts:
                raise _Unresolved("A corner arc must begin at a start gate")
            prev_left, prev_right = _widths(gates[arc[0]])
            for i, gate in enumerate(arc):
                if gate not in widths:
                    widths[gate] = _widths(gates[gate])
                left, right = widths[gate]
                if gate in starts or gate in ends:
                    side = right > left
                    emit(gate, rid, "start" if gate in starts else "end", side)
                elif arc[i - 1] not in live:
                    if (side and right > prev_right and left > right) or (
                        not side and left > prev_left and right > left
                    ):
                        side = not side
                        emit(arc[i - 1], rid, "side", side)
                prev_left, prev_right = left, right
    channels = {r["id"]: tuple(live[g] for g in r["gates"] if g in live) for r in routes}
    ids = tuple(dict.fromkeys(channels[routes[0]["id"]]))
    return Index(tuple(markers), channels, ids)


def compile_channels(root, gates, routes):
    """Take a snapshot of the final spline. Never guess addresses on an ambiguous graph."""
    starts = [int(x.get("gate_id")) for x in root.findall("./corner_start_lines/*")]
    ends = [int(x.get("gate_id")) for x in root.findall("./corner_end_lines/*")]
    if len({r["id"] for r in routes}) != len(routes):
        raise ValueError("Repeated AISplineData route ID.")
    if not starts and not ends:
        return Index((), {r["id"]: () for r in routes}, ())
    try:
        if not routes:
            raise _Unresolved("Missing routes for corner boundaries.")
        # Game_AiRoute uses one slot per route type. A link range is
        # traversed in file order. Do not assign IDs on reordered inputs.
        routes = sorted(routes, key=lambda r: r["type"] != "track")
        edges = [int(x.get("id")) for x in root.find("links")]
        for row in root.find("routes"):
            low, high = int(row.get("from_link")), int(row.get("to_link"))
            order = [i for i in edges if low <= i <= high]
            if order != sorted(order):
                raise _Unresolved("Link order and link addresses disagree.")
        if len(routes) > 2 or any(
            x.get(field, "track") != "track"
            for x in root.find("routes")
            for field in ("from_route", "to_route")
        ):
            raise _Unresolved("Ambiguous continuation after the fork.")
        if len(set(starts)) != len(starts) or len(set(ends)) != len(ends):
            raise _Unresolved("Repeated corner boundary on a single gate.")
        return _compile(gates, routes, set(starts), set(ends))
    except _Unresolved as exc:
        # A side switch at g requires increasing width on the smaller side
        # of its successor. Use this necessary condition for a safe bound,
        # without inventing addresses or trusting incomplete probes.
        possible = set(starts) | set(ends)
        try:
            widths = {g: _widths(gate) for g, gate in gates.items()}
            for route in routes:
                seq = route["gates"]
                for g, h in zip(seq, seq[1:]):
                    l0, r0 = widths[g]
                    left, right = widths[h]
                    if (left > right > r0) or (right > left > l0):
                        possible.add(g)
        except _Unresolved:
            possible.update(gates)
        return Index((), {}, (), str(exc), frozenset(possible))
