"""ERSBoost address and fallback semantics (Steam 1.27, 0x1406497ac).

A row describes more than coasting. Keep the energy selection table and
progress intervals, but do not transplant a donor's lift distances.
"""

import math


def _distance(value):
    d = float(str(value).split()[-1])
    if not math.isfinite(d) or d < 0:
        raise ValueError(f"Invalid ERSBoost coast distance {value!r}.")
    return d


def _ids(row):
    return [int(str(v).split()[-1]) for v in row.get("corner_id", ())]


def _rows(body):
    rows = body.get("ers_boost_list")
    if not isinstance(rows, list) or not rows:
        raise ValueError("ERSBoost needs a non-empty ers_boost_list.")
    if any(not isinstance(row, dict) or not row for row in rows):
        raise ValueError("Empty ERSBoost selection row.")
    return rows


def coast_distance(row, marker_id):
    """The first match wins. The game ignores both arrays when lengths differ."""
    default = _distance(row.get("coastDist", 0))
    ids = _ids(row)
    values = row.get("coast_dist", ())
    if len(ids) == len(values) and marker_id in ids:
        return _distance(values[ids.index(marker_id)])
    return default


def max_distance(body):
    """Conservative guard across both fields, including scalar-only donor rows."""
    peak = 0.0
    for row in _rows(body):
        peak = max(peak, _distance(row.get("coastDist", 0)))
        for v in row.get("coast_dist", ()):
            peak = max(peak, _distance(v))
    return peak


def validate(body, main_ids=None):
    """Validate newly written resources. Older native donors may have stale IDs."""
    available = None if main_ids is None else set(main_ids)
    max_distance(body)
    for row in _rows(body):
        ids = _ids(row)
        if len(ids) != len(row.get("coast_dist", ())) or len(ids) != len(set(ids)) or any(i < 0 for i in ids):
            raise ValueError("ERSBoost needs unique corner_id entries and a matching coast_dist array.")
        if available is not None and not available.issuperset(ids):
            raise ValueError("ERSBoost contains a corner_id outside the active Main ch0 channel.")


def disable_coast(body, main_ids=()):
    """Clear commands in-place. With no final Main addresses keep rows, drop pairs.

    Preserve the number of zero placeholders up to the number of unique live
    markers. These placeholders have no strategic meaning.
    """
    peak = max_distance(body)
    changed = removed = 0
    size = len(main_ids)
    for row in _rows(body):
        old = _ids(row)
        n = min(size, len(old))
        if n > 1:
            ids = [main_ids[round(i * (size - 1) / (n - 1))] for i in range(n)]
        elif n == 1:
            ids = [main_ids[size // 2]]
        else:
            ids = []
        changed += old != ids
        removed += len(old) - n
        row["corner_id"] = [f"si32 {i}" for i in ids]
        row["coast_dist"] = ["fp32 0"] * n
        row["coastDist"] = "fp32 0"
    validate(body, main_ids)
    return dict(
        coast_policy="disabled",
        max_donor_coast_m=peak,
        removed_coast_pairs=removed,
        clamped_boost_entries=changed,
    )
