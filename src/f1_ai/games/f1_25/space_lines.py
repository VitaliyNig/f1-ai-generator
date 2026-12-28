"""Native waypoint order, float precision and passing-space classes."""

import math
import struct

PREFIX = "ai_track_config.space_lines."
CHANNEL_LIMIT = 256  # exclusive
FIELDS = (
    "generation_absolute_space_requirement",
    "generation_center_space_percentage",
    "generation_side_space_percentage",
)
STOCK = dict(zip(FIELDS, (2.2, 0.35, 0.15)))
PATHS = {PREFIX + name: name for name in FIELDS}
WAYPOINTS = (
    "left_racing_limit",
    "right_racing_limit",
    "left_track_limit",
    "right_track_limit",
    "racing_line",
    "left_white_line",
    "right_white_line",
    "left_run_off",
    "right_run_off",
)
_IDS = tuple(map(str, range(len(WAYPOINTS))))
_F32 = struct.Struct("<f")


def f32(value):
    try:
        result = _F32.unpack(_F32.pack(float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as error:
        raise ValueError("Invalid space_lines float32.") from error
    if not math.isfinite(result):
        raise ValueError("Nonfinite space_lines float32.")
    return result


def parameters(settings):
    a, c, s = (f32(settings[k]) for k in FIELDS)
    if not (a > 0 and 0 < s < c < 0.5):
        raise ValueError("Use a positive minimum and 0 < side < center < 0.5.")
    return a, c, s


def classify(left, right, settings):
    return classify_f32(f32(left), f32(right), parameters(settings))


def classify_f32(left, right, thresholds):
    a, c, s = thresholds
    l, r = abs(left), abs(right)
    total = f32(l + r)
    if total <= 0:
        raise ValueError("Zero white-line span")
    lf, rf = f32(l / total), f32(r / total)
    if (l <= a and r > a) or lf < s:
        return 0
    if (r <= a and l > a) or rf < s:
        return 2
    return 4 if lf < c or rf < c else 1


def anchors(ids, types):
    """Candidate anchors for one route, before cross-route deduplication."""
    previous, last = types[0], 0
    result, transitions = {}, []
    for i, current in enumerate(types[1:], 1):
        if current == previous:
            last = i
            continue
        if current == 4:
            continue
        if previous != 4:
            result.setdefault(ids[last], previous)
        result.setdefault(ids[i], current)
        transitions.append(dict(from_gate=ids[last], to_gate=ids[i], before=previous, after=current))
        previous, last = current, i
    return result, transitions


def compiled_channels(routes):
    """Compile from first from_gate + every to_gate, including shared gates and the seam."""
    marked = {point["gate"] for row in routes for point in row["anchors"]}
    for row in routes:
        row["compiled_count"] = sum(gid in marked for gid in row["gates"])


def validate_waypoints(gate, *, required=False):
    """Check indexed native layouts. Small type-only excerpts used in probes are not native documents."""
    node = gate.find("waypoints")
    if required and (node is None or node.get("num_waypoints") is None or len(gate.findall("waypoints")) != 1):
        raise ValueError(f"Gate {gate.get('id', '?')} needs exactly one waypoint block with a count.")
    if node is None:
        return
    declared = node.get("num_waypoints")
    if len(node) < 5 and declared is None and not any("id" in row.attrib for row in node):
        return
    where = f"Gate {gate.get('id', '?')}"
    if declared is not None and int(declared) != len(node):
        raise ValueError(f"{where} waypoint count mismatch.")
    if len(node) not in (7, 9):
        raise ValueError(f"{where} requires 7 or 9 waypoints.")
    lengths = []
    for i, row in enumerate(node):
        if row.tag != "waypoint" or row.get("id") != _IDS[i] or row.get("type") != WAYPOINTS[i]:
            raise ValueError(f"{where} expects waypoint {i} ({WAYPOINTS[i]}).")
        value = float(row.get("length", "nan"))
        if not abs(value) <= 3.4028234663852886e38:
            value = f32(value)
        lengths.append(value)
    # Only the two white lines feed the f32 classifier. Preserve the decoded
    # precision of the other lanes, including the ch0 racing point.
    lengths[5], lengths[6] = f32(lengths[5]), f32(lengths[6])
    if lengths[5] >= lengths[6]:
        raise ValueError(f"{where} white lines reversed or coincident.")
    return lengths
