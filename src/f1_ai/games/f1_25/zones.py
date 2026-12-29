"""Audit serialized Main and pit clocks and repair measured Main gaps and pit-entry bends."""

import copy
from dataclasses import replace
import numpy as np

from . import corner_guard as guard, pit_stations, layout_guards, vp_times, brake_geometry


class Profiles:
    def __init__(self, *, guidance=False):
        self.dry = [] if guidance else None
        self.data = {name: guard.BrakingEvidence(name == "track") for name in ("track", "pit")}

    def add(self, key, payload):
        for name, block in zip(("track", "pit"), vp_times.decode(payload), strict=True):
            self.data[name].add(key, block[2])
            if name == "track" and self.dry is not None:
                from .guidance_plan import dry_profile

                self.dry.append(dry_profile(block[2]))

    def check(self, package):
        if not self.data["track"].sources or not self.data["pit"].sources:
            raise ValueError("Both routes need braking evidence")
        root = package.roots["AISplineData"]
        mapping = pit_stations.mapping(root, package.roots["TrackSpace"])
        return guard.check(root, self.data, pit_vp_stations=mapping)

    def summary(self, audit):
        if not audit["passed"]:
            raise ValueError("Unresolved corner coverage. " + str(audit["problems"][:1]))
        return dict(
            status=audit["status"],
            limits=audit["limits"],
            warnings=len(audit["warnings"]),
            minima=len(self.data["track"].minima),
            routes={
                kind: dict(
                    vehicles=len(rows.sources),
                    rows=sum(r["rows"] for r in rows.sources),
                    dry=sum(r["dry"] for r in rows.sources),
                    wet=sum(r["wet"] for r in rows.sources),
                    apexes=len(audit["apexes"][kind]),
                )
                for kind, rows in self.data.items()
            },
        )

    def repair(self, package, report, *, new_line=False, reserve=()):
        """Close a measured gap by moving adjacent bounds.

        Search at most two gates on either side. An applied OCP may also
        require a single late brake to follow its apex. Require unchanged corner
        pairing, ch0 resolution and strict reduction of uncovered minima.
        A successful proposal must pass a second full fleet solve.
        """
        if reserve and not new_line:
            raise ValueError("Approach comparison requires a new main racing line")
        edits = _pit_annotations(package, [*report['problems'], *reserve])
        report = self.check(package) if edits else report
        if new_line:
            anchors, report = _main_anchors(package, report, self.check)
            edits.extend(anchors)
        remaining = _missing(report)
        current = package
        for _ in range(8):
            if not remaining:
                break
            root = current.roots["AISplineData"]
            routes, positions = guard.routes(root)
            seq = routes["track"]
            index = {g: i for i, g in enumerate(seq)}
            where, length = guard.stations(positions(seq), True)
            axis = np.r_[where, length]
            target = min(remaining)
            idx = int(np.searchsorted(where, target, side="right") - 1)
            sides = _candidates(root, seq, index, idx)
            before = _owner(root, seq, axis)
            checked = []
            for delta, moves in sides:
                try:
                    candidate, changes = _move(root, moves, new_line=new_line)
                    if before != _owner(candidate, seq, axis):
                        continue
                    test = replace(current, roots=dict(current.roots, AISplineData=candidate))
                    layout = layout_guards.validate(test)
                    result = self.check(test)
                    after = _missing(result)
                    if not after < remaining or target in after:
                        continue
                    cost = (
                        len(after),
                        len(moves),
                        delta,
                        abs(layout["channels"]["track"]["ch0"] - len(guard_side_ids(root))),
                    )
                    checked.append((cost, changes, test, after))
                except (KeyError, ValueError, StopIteration):
                    continue
            if not checked:
                raise ValueError(f"No bounded marker adjustment covers the VP minimum at {target} m")
            _, changes, current, remaining = min(checked, key=lambda row: row[0])
            edits.append(dict(resource="AISplineData", minimum_m=target, bounds=changes))
        if remaining:
            raise ValueError("Too many gaps for a bounded corner-zone repair")
        if edits:
            package.roots["AISplineData"] = current.roots["AISplineData"]
        return edits


_LATE_BRAKE = "track apex without brake line before it"


def _main_anchors(package, report, check):
    """Correct an unambiguous late single brake after an explicit main-line change.

    Keep the marker in its original basin, at most two gates upstream. Require a
    measured VP demand and strict reduction of the complete set of problems.
    """

    def issues(info):
        return {(v["kind"], v.get("route"), v.get("gate"), v.get("station_m")) for v in info["problems"]}

    changes = []
    for _ in range(8):
        late = [r for r in report["problems"] if r["kind"] == _LATE_BRAKE]
        if not late:
            break
        issue = late[0]
        if (
            issue.get("braking_kmh") is None
            or not issue.get("needs_braking")
            or not issue.get("covered_by_zone")
            or issue.get("route") != "track"
        ):
            break
        root = package.roots["AISplineData"]
        routes, positions = guard.routes(root)
        seq = routes["track"]
        order = {gid: i for i, gid in enumerate(seq)}
        where, length = guard.stations(positions(seq), True)
        axis = np.r_[where, length]
        groups = [
            rows
            for _, start, _, rows in brake_geometry.main_brake_basins(root, seq, axis)
            if seq[start] == issue["zone_start_gate"]
        ]
        if len(groups) != 1 or len(groups[0]) != 1:
            break
        index, marker, _, _ = groups[0][0]
        gate = seq[index % len(seq)]
        offset = (index - order[issue["gate"]]) % len(seq)
        if not 1 <= offset <= 2:
            break
        owner = _owner(root, seq, axis)
        # Re-evaluate the exact native channel association after the move.
        for steps in range(1, offset + 1):
            target = seq[(index - steps) % len(seq)]
            try:
                candidate, moves = _move(root, [("brake_lines", gate, target)])
                if (
                    _owner(candidate, seq, axis) != owner
                    or moves[0]["marker"] != marker
                    or guard_side_ids(root) != guard_side_ids(candidate)
                ):
                    continue
                test = replace(package, roots=dict(package.roots, AISplineData=candidate))
                layout_guards.validate(test)
                remaining = check(test)
                if not issues(remaining) < issues(report) or any(
                    r["kind"] == _LATE_BRAKE and r["gate"] == issue["gate"] for r in remaining["problems"]
                ):
                    continue
            except (KeyError, ValueError, StopIteration):
                continue
            package.roots["AISplineData"] = candidate
            changes.append(
                dict(
                    resource="AISplineData",
                    operation="main_brake",
                    apex=issue["gate"],
                    vp_drop_kmh=issue["braking_kmh"],
                    **moves[0],
                )
            )
            report = remaining
            break
        else:
            break
    return changes, report


def guard_side_ids(root):
    from . import side_markers

    return side_markers.compile_channels(root, *side_markers.graph(root)).main_ids


def _missing(report):
    result = set()
    for problem in report["problems"]:
        if problem["kind"] != "VP braking minimum outside zones":
            raise ValueError("Corner coverage requires manual editing. " + str(problem)[:200])
        result.add(float(problem["station_m"]))
    if not result and not report["passed"]:
        raise ValueError("Corner inspection incomplete")
    return result


def _owner(root, seq, axis):
    return [
        (cid, tuple(line[1] for line in group))
        for cid, _, _, group in brake_geometry.main_brake_basins(root, seq, axis)
    ]


def _candidates(root, seq, order, idx):
    n = len(seq)
    ends, starts = ("corner_end_lines", "corner_start_lines")

    def positions(name):
        return {order[int(node.get("gate_id"))] for node in root.find(name) if int(node.get("gate_id")) in order}

    last = min(positions(ends), key=lambda i: (idx - i) % n)
    next_ = min(positions(starts), key=lambda i: (i - idx - 1) % n)
    for shift in (1, 2):
        for side in (-1, 1):
            # Extend the preceding end or advance the next start. If this
            # would consume the gap, shift both bounds. Coincident START/END
            # at a single gate is not a valid ch0 layout.
            a = (last + shift * max(side, 0)) % n
            b = (next_ + shift * min(side, 0)) % n
            if (next_ - last) % n <= shift:
                a = (last + shift * side) % n
                b = (next_ + shift * side) % n
            moves = [
                (name, seq[old], seq[new]) for name, old, new in ((ends, last, a), (starts, next_, b)) if new != old
            ]
            yield shift, moves


def _move(root, moves, *, new_line=False):
    result = copy.deepcopy(root)
    changes = []
    for name, old, new in moves:
        (node,) = (item for item in result.find(name) if int(item.get("gate_id")) == old)
        change = dict(channel=name, marker=int(node.get("id")), before=old, after=new)
        peers = [x for x in result.find(name) if x.get("pair_id") == str(old)]
        if node.get("pair_id") is not None or peers:
            if (
                not new_line
                or name != "corner_start_lines"
                or len(peers) != 1
                or node.get("pair_id") != peers[0].get("gate_id")
            ):
                raise ValueError("Preserve paired corner anchors")
            # A paired START is a cross-route reference by *gate*, not marker ID.
            # Only the main marker can advance. The PIT control stays fixed.
            routes, positions = guard.routes(result)
            partner = int(node.get("pair_id"))
            seq = routes["track"]
            if (
                old not in seq
                or new not in seq
                or partner in seq
                or partner not in routes["pit"]
                or old in routes["pit"]
                or new in routes["pit"]
                or not 1 <= (seq.index(old) - seq.index(new)) % len(seq) <= 2
            ):
                raise ValueError("Invalid paired START relocation")
            a, b, c = positions([old, new, partner])
            if np.linalg.norm(b - c) > np.linalg.norm(a - c):
                raise ValueError("Paired corner anchors would move farther apart")
            peers[0].set("pair_id", str(new))
            change.update(fixed_pit_gate=partner, reciprocal_pair=[old, new])
        node.set("gate_id", str(new))
        changes.append(change)
    return result, changes


PIT_GAPS = {"pit apex without corner zone", "pit apex without brake line before it"}


def _append_line(root, name, identity, gate):
    import xml.etree.ElementTree as ET

    table = root.find(name + "s")
    field = "num_" + name + "s"
    if int(table.get(field, "-1")) != len(table):
        raise ValueError("Invalid annotation count before repair")
    if any(int(r.get("id")) == identity or int(r.get("gate_id")) == gate for r in table):
        raise ValueError("Existing annotation occupies a proposed pit marker")
    ET.SubElement(table, name, id=str(identity), gate_id=str(gate))
    table.set(field, str(len(table)))


def _pit_annotations(package, problems):
    """Provide distinct geometric brakes for measured pit-entry bends.

    The role marker 910 must remain the limiter. Use the existing entry
    convention of IDs below 910 in gate order. Never move a service box,
    change a shared junction or reuse a foreign gate.
    """
    required = [row for row in problems if row["kind"] in PIT_GAPS]
    if not required:
        return []
    root = copy.deepcopy(package.roots["AISplineData"])
    routes, positions = guard.routes(root)
    pit = routes["pit"]
    order = {g: i for i, g in enumerate(pit)}
    stations, _ = guard.stations(positions(pit), False)
    start, end = root.find("corner_start_lines"), root.find("corner_end_lines")
    occupied = {
        order[int(node.get("gate_id"))]
        for rows in (start, end)
        for node in rows
        if int(node.get("gate_id")) in order
    }
    brakes = {int(row.get("id")): int(row.get("gate_id")) for row in root.find("brake_lines")}
    used = {order[g] for g in brakes.values() if g in order}
    if 910 not in brakes or brakes[910] not in order:
        raise ValueError("Missing pit 910 in the open route")
    existing = sorted((bid, order[g]) for bid, g in brakes.items() if 900 <= bid < 910 and g in order)
    if len(existing) + len(required) > 10:
        raise ValueError("No free pit-entry brake IDs")
    identity = max(int(n.get("id")) for section in (start, end) for n in section) + 1
    changes = []
    # Match the native generator convention. The first pit-only gate has
    # index 1 here because our inspection chain includes the Main fork.
    for issue in sorted(required, key=lambda row: order[row["gate"]]):
        i = order[issue["gate"]]
        if issue["phase"] not in ("before_910", "between_910_911") or not 5 <= i < len(pit) - 2:
            raise ValueError("Only measured pit-entry bends can be annotated automatically")
        if issue["kind"] == "pit apex without corner zone":
            if i >= order[brakes[910]]:
                raise ValueError("Cannot infer a new service or exit corner")
            first = max(2, min(i - 6, int(np.searchsorted(stations, stations[i] - 6 * 14.5))))
            last = min(len(pit) - 3, i + 7)
            first = max(first, max((j + 1 for j in occupied if j < i), default=2))
            last = min(last, min((j - 1 for j in occupied if j > i), default=len(pit) - 3))
            if not first + 1 < i < last or stations[i] - stations[first] < guard.MIN_LEAD_M:
                raise ValueError("Insufficient pit entry space for a measured bend")
            _append_line(root, "corner_start_line", identity, pit[first])
            _append_line(root, "corner_end_line", identity, pit[last])
            occupied.update((first, last))
            identity += 1
        else:
            first = order[issue["zone_start_gate"]]
        location = next((j for j in range(i - 1, first, -1) if j not in used and j not in occupied), None)
        if location is None:
            raise ValueError("No unique pit brake before the measured apex")
        used.add(location)
        changes.append(
            dict(
                resource="AISplineData",
                apex_gate=pit[i],
                new_brake_gate=pit[location],
                new_zone=issue["kind"] == "pit apex without corner zone",
            )
        )
        if "approach_evidence" in issue:
            changes[-1]["approach_evidence"] = issue["approach_evidence"]
    # Fit new IDs between any authored ones without renumbering an existing brake.
    for row in changes:
        location = order[row["new_brake_gate"]]
        lower = max((bid for bid, j in existing if j < location), default=899)
        upper = min((bid for bid, j in existing if j > location), default=910)
        ahead = sum(
            order[r["new_brake_gate"]] > location
            and order[r["new_brake_gate"]] < next((j for bid, j in existing if bid == upper), len(pit))
            for r in changes
        )
        bid = upper - 1 - ahead
        if bid <= lower or bid in brakes:
            raise ValueError("No independent brake ID fits the authored pit sequence")
        row["brake_id"] = bid
        _append_line(root, "brake_line", bid, pit[location])
        existing.append((bid, location))
    revised = replace(package, roots=dict(package.roots, AISplineData=root))
    layout_guards.validate(revised)
    package.roots["AISplineData"] = root
    return changes
