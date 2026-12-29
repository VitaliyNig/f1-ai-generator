"""Transactional DRL and suggested-gear edits in the final TM resource."""

from copy import deepcopy
import hashlib
import math
import xml.etree.ElementTree as ET

from . import bxml, guidance_plan, pit_stations
from .formats import parse_bxml


SCHEMA = "driver-guidance/1"
KINDS = {"drl", "suggested_gear"}


def _layer(records):
    """Report the common World reference and DRL instance as separate evidence."""
    world = any(row["type"] == "World" and row["id"].lower().endswith("_common.wep")
                and any(data.startswith(b"!pkgWRLD") and b"dynamic_racing_line" in data
                        for data in row["data"]) for row in records)
    instance = any(row["type"] == "WOInstances" and row["id"].lower().endswith("-dynamic_racing_line.layer")
                   and any(data.startswith(b"!pkgINST") and b"dynamic_racing_line$DRL" in data
                           for data in row["data"]) for row in records)
    return dict(world_reference=world, layer_instance=instance, present=world and instance)


def _group(root):
    groups = root.findall("MarkupList")
    if len(groups) != 1:
        raise ValueError("Driver guidance requires one TM MarkupList")
    return groups[0]


def _range(element):
    a, b = (float(element.get(key, "nan")) for key in ("Start", "End"))
    if (not (0 <= a <= 1 and 0 <= b <= 1) or a == b or (a == 1 and b == 0)
            or (element.get("SplineName") == "pit_1" and a >= b)):
        raise ValueError("Invalid driver guidance interval")
    return a, b


def _inspect(root):
    """Replace only dedicated driving elements. Do not lose other fields or attributes."""
    group = _group(root)
    result = {"drl": [], "suggested_gear": [], "pit": []}
    allowed = {"Name", "Start", "End", "SplineName"}
    for el in root.iter("MarkupElement"):
        attrs = list(el.iter("Attribute"))
        targets = [a for a in attrs if a.get("Type", "").lower() in KINDS]
        if not targets:
            continue
        if (el not in group or len(attrs) != 1 or set(el.attrib) != allowed
                or [x.tag for x in el] != ["Attributes"] or el[0].attrib or list(el[0]) != attrs):
            raise ValueError("Mixed or extended driving markup needs --keep-guidance")
        attr = targets[0]
        kind = attr.get("Type").lower()
        path = el.get("SplineName")
        if (set(attr.attrib) != {"Type"} or [e.tag for e in attr] != ["Properties"]
                or attr[0].attrib or not el.get("Name")):
            raise ValueError("Unsupported driving metadata. Use --keep-guidance")
        a, b = _range(el)
        if kind == "drl":
            if path not in ("maintrack", "pit_1") or len(attr[0]):
                raise ValueError("Unsupported DRL markup. Use --keep-guidance")
            result["pit" if path == "pit_1" else "drl"].append(el)
        else:
            props = {p.get("Type"): p.get("Value") for p in attr[0]}
            if (path != "maintrack" or len(attr[0]) != 2 or set(props) != {"gear", "radius_modifier"}
                    or any(p.tag != "Property" or set(p.attrib) != {"Type", "Value"} or len(p) for p in attr[0])
                    or props["gear"] not in ("", "2", "3")):
                raise ValueError("Unsupported suggested gear metadata. Use --keep-guidance")
            value = float(props["radius_modifier"])
            if not math.isfinite(value) or value <= 0.:
                raise ValueError("Invalid gear radius modifier. Use --keep-guidance")
            result[kind].append((el, a, b, props["gear"], props["radius_modifier"]))
    if len(result["pit"]) > 1:
        raise ValueError("Multiple pit DRL intervals require --keep-guidance")
    return result


def _keep_overrides(previous, hints, axis):
    """Preserve forced gears only when their original interval identifies one turn."""
    for el, a, b, gear, modifier in previous:
        if not gear:
            continue
        start, stop = axis.distance(a), axis.distance(b)
        width = stop-start if stop > start else stop-start+axis.length
        # A nearby turn's speed trough can fall inside the approach prompt.
        # Actual brake references take precedence over a derived trough.
        matches = [row for row in hints if any(
            (point-start) % axis.length <= width for point in row["brake_m"]
        )]
        if not matches:
            matches = [row for row in hints if (row["apex_m"]-start) % axis.length <= width]
        if len(matches) != 1 or matches[0]["gear"]:
            raise ValueError("Cannot uniquely bind a forced gear to a new turn. Use --keep-guidance")
        matches[0].update(gear=gear, modifier=modifier, override=el.get("Name"))


def _new(name, route, start, end, properties=None):
    item = ET.Element("MarkupElement", Name=name, Start=format(start, ".12g"),
                      End=format(end, ".12g"), SplineName=route)
    kind = "suggested_gear" if properties is not None else "drl"
    attrs = ET.SubElement(ET.SubElement(item, "Attributes"), "Attribute", Type=kind)
    props = ET.SubElement(attrs, "Properties")
    if properties is not None:
        ET.SubElement(props, "Property", Type="gear", Value=properties["gear"])
        ET.SubElement(props, "Property", Type="radius_modifier", Value=properties["modifier"])
    _range(item)
    return item


def _pit(spline, ts):
    """Only for missing markup. Follow the first and last exclusive mapped gate."""
    axis = guidance_plan.KnotAxis.read(ts, "pit_1")
    points = pit_stations.mapping(spline, ts)["stations_m"]
    if len(points) < 4 or points[-2] <= points[1]:
        raise ValueError("No bounded pit_1 interval for DRL")
    return _new("drl_pit", "pit_1", axis.knot(points[1]), axis.knot(points[-2]))


def _strip(root, found):
    group = _group(root)
    victims = set(found["drl"] + [entry[0] for entry in found["suggested_gear"]])
    at = min((i for i, el in enumerate(group) if el in victims), default=len(group))
    group[:] = [e for e in group if e not in victims]
    return at


def _summary(found):
    rows = found["suggested_gear"]
    return dict(main_drl=len(found["drl"]), pit_drl=len(found["pit"]), gear=len(rows),
                automatic=sum(not r[3] for r in rows), forced=sum(bool(r[3]) for r in rows))


def _digest(root):
    return hashlib.sha256(ET.tostring(root)).hexdigest()


def _check(saved, axis, display, hints, protected):
    """Check all independent bindings in the re-read data, not just XML shape."""
    clean = deepcopy(saved)
    found = _inspect(clean)
    _strip(clean, found)
    if _digest(clean) != protected:
        raise ValueError("Unrelated track markup changed during driver guidance")
    spans = [_range(el) for el in found["drl"]]
    if (len(found["pit"]) != 1 or len(spans) != len(display)
            or len(found["suggested_gear"]) != len(hints)
            or any(a >= b for a, b in spans)
            or any(e > s for (_, e), (s, _) in zip(spans, spans[1:]))
            or any(abs(u-v) > 1.e-10 for a, b in zip(spans, display) for u, v in zip(a, b))):
        raise ValueError("Lost or overlapping DRL interval after readback")
    pieces = []
    for row, (_, start, stop, gear, modifier) in zip(hints, found["suggested_gear"], strict=True):
        if (row["gear"] != gear or row["modifier"] != modifier
                or abs(start-row["start"]) > 1.e-10 or abs(stop-row["stop"]) > 1.e-10):
            raise ValueError("Changed gear hint after readback")
        pieces.extend([(start, stop)] if start < stop else [(start, 1.), (0., stop)])
        for marker in row["brake_m"] + [row["apex_m"]]:
            at = axis.knot(marker)
            if (not any(a <= at <= b for a, b in spans) or
                    not (start <= at <= stop if start < stop else at >= start or at <= stop)):
                raise ValueError("A braking marker is missing DRL or gear guidance")
    pieces.sort()
    if any(b > c for (_, b), (c, _) in zip(pieces, pieces[1:])):
        raise ValueError("Overlapping gear prompts after readback")
    return _summary(found)


def generate(package, profiles):
    """Create one validated candidate, without mutating the source or any other markup."""
    root = package.roots["AISplineData"]
    ts = package.roots["TrackSpace"]
    copied = deepcopy(package.roots["TM"])
    found = _inspect(copied)
    axis, spans, hints, evidence = guidance_plan.derive(root, ts, profiles)
    _keep_overrides(found["suggested_gear"], hints, axis)
    group = _group(copied)
    at = _strip(copied, found)
    if not found["pit"]:
        group.append(_pit(root, ts))
    protected = _digest(copied)
    created = [_new(f"drl_{i*10}", "maintrack", a, b) for i, (a, b) in enumerate(spans)]
    created.extend(_new(f"gear_{i*10}", "maintrack", hint["start"], hint["stop"], hint)
                   for i, hint in enumerate(hints))
    names = [(el.get("Name"), el.get("SplineName")) for el in copied.iter("MarkupElement")]
    if (any((el.get("Name"), el.get("SplineName")) in names for el in created)
            or names.count(("drl_pit", "pit_1")) > 1):
        raise ValueError("Driver guidance would reuse an unrelated name. Use --keep-guidance")
    group[at:at] = created
    (item,) = (row for row in package.records.values() if row["type"] == "TM")
    parts = bxml.checked_fragments(copied, item["data"])
    saved = parse_bxml(parts[0])
    after = _check(saved, axis, spans, hints, protected)
    pit = _inspect(saved)["pit"][0]
    layer = _layer(package.records.values())
    report = dict(
        schema=SCHEMA, before=_summary(found), after=after, layer=layer,
        pit_preserved=bool(found["pit"]), pit_interval=_range(pit), main_intervals=spans,
        intervals_m=[[axis.distance(a), axis.distance(b)] for a, b in spans],
        gears=hints, evidence=evidence, protected_sha256=protected,
        tm_sha256=hashlib.sha256(parts[0]).hexdigest(), readback=True,
        changed=tuple(item["data"]) != tuple(parts), applied=False, archive_readback=False,
        scope="Corner-only display intervals and turn prompts. Automatic gears remain game-selected. HUD unverified.",
    )
    return saved, item, parts, report
