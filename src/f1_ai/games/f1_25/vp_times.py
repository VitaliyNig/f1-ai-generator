"""Lossless F1 25 little-endian VP blocks and 5 m route lookup.

Decode only bounded two-block inputs at the package boundary. Never derive the
pit axis from AI gates. The caller supplies the open pit_1 knot polyline.
"""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

STEP = 5.0
MAX_ROWS = 4096
MAX_SAMPLES = 10001
MAX_BYTES = 64 << 20


def decode(raw):
    """Read v3 clocks, preserving native words. Reject incompatible source grids."""
    if len(raw) > MAX_BYTES:
        raise ValueError("VP file exceeds size limit")
    offset = 0
    blocks = []
    for _ in range(2):
        if len(raw) - offset < 12:
            raise ValueError("Missing or incomplete VP block")
        version, key, count = struct.unpack_from("<3I", raw, offset)
        offset += 12
        if version != 3 or not 1 <= count <= MAX_ROWS:
            raise ValueError("Invalid VP version or row count")
        rows = []
        width = None
        for _ in range(count):
            if len(raw) - offset < 32:
                raise ValueError("Truncated VP header")
            *head, n = struct.unpack_from("<I2f2I2fI", raw, offset)
            offset += 32
            if (not 2 <= n <= MAX_SAMPLES or offset + 4*n > len(raw)
                    or (width is not None and width != n)):
                raise ValueError("Inconsistent VP row width")
            width = n
            clock = np.frombuffer(raw, "<f4", n, offset)
            if (not np.isfinite(head).all() or not np.isfinite(clock).all()
                    or clock[0] != 0. or not (clock[1:] > clock[:-1]).all()):
                raise ValueError("Invalid VP row or clock")
            rows.append((tuple(head), clock))
            offset += 4*n
        blocks.append((version, key, rows))
    if offset != len(raw):
        raise ValueError("Unexpected trailing VP data")
    if (blocks[0][:2] != blocks[1][:2] or
            [row[0] for row in blocks[0][2]] != [row[0] for row in blocks[1][2]]):
        raise ValueError("Mismatched VP Main and Pit vehicle or state keys")
    return blocks


def encode(blocks):
    out = []
    for ver, h, ents in blocks:
        out.append(struct.pack('<3I', ver, h, len(ents)))
        if ents:
            n0 = len(ents[0][1])
            if all(len(t) == n0 for _, t in ents):
                rec_dt = np.dtype([
                    ('h0', '<u4'), ('h1', '<f4'), ('h2', '<f4'), ('h3', '<u4'),
                    ('h4', '<u4'), ('h5', '<f4'), ('h6', '<f4'), ('n', '<u4'),
                    ('t', '<f4', (n0,)),
                ])
                rec = np.empty(len(ents), dtype=rec_dt)
                heads = [hd for hd, _ in ents]
                rec['h0'] = [hd[0] for hd in heads]
                rec['h1'] = [hd[1] for hd in heads]
                rec['h2'] = [hd[2] for hd in heads]
                rec['h3'] = [hd[3] for hd in heads]
                rec['h4'] = [hd[4] for hd in heads]
                rec['h5'] = [hd[5] for hd in heads]
                rec['h6'] = [hd[6] for hd in heads]
                rec['n'] = n0
                rec['t'] = np.asarray([t for _, t in ents], dtype='<f4')
                out.append(rec.tobytes())
                continue
        for head, t in ents:
            out.append(struct.pack('<I2f2I2fI', *head, len(t)))
            out.append(np.asarray(t, '<f4').tobytes())
    return b''.join(out)


def write(path, blocks):
    Path(path).write_bytes(encode(blocks))


def racing_line(aispline):
    root = aispline if isinstance(aispline, ET.Element) else ET.parse(aispline).getroot()
    route, = [r for r in root.find('routes') if r.get('type') == 'track']
    links = {int(e.get('id')): e for e in root.find('links')}
    selected = [links[i] for i in range(int(route.get('from_link')), int(route.get('to_link')) + 1)]
    ids = [int(e.get('to_gate')) for e in selected]
    if len(ids) != len(set(ids)) or any(selected[i].get('from_gate') != selected[i-1].get('to_gate') for i in range(len(selected))):
        raise ValueError('Main route is not a single closed loop')
    gs = {int(g.get('id')): g for g in root.find('gates')}
    return np.array([[float(gs[i].find('position').get(c)) for c in 'xyz'] for i in ids])


def knot_to_arc_frac(K, u):
    K = np.asarray(K, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]
    if len(K) < 2 or s[-1] <= 1e-9:
        return float(u)
    x = float(np.clip(u, 0.0, 1.0)) * (len(K) - 1)
    i = min(int(x), len(K) - 2)
    return float((s[i] + (x - i) * (s[i + 1] - s[i])) / s[-1])


def resample(P, closed):
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    at = np.arange(int(s[-1] / STEP) + 1) * STEP
    return np.stack([np.interp(at, s, Q[:, k]) for k in range(3)], 1), s[-1]


def pit_cap_grid(length, count, limiter):
    """Intervals and both endpoint vertices overlapping the physical pit_1 limiter."""
    if length is None:
        raise ValueError('Invalid physical PIT cap arc')
    length = float(length)
    a, b = limiter
    if not np.isfinite(length) or length <= 0 or not 0 <= a < b <= 1 or count < 2:
        raise ValueError('Invalid physical PIT cap arc')
    station = np.arange(count) * STEP
    start, end = a * length, b * length
    intervals = (station[:-1] < end) & (station[1:] > start)
    if not intervals.any():
        raise ValueError('No emitted VP interval intersects the PIT limiter')
    vertices = np.r_[intervals, False] | np.r_[False, intervals]
    return intervals, vertices, (start, end)


def check_pit_intervals(times, intervals, cap_mps):
    """Verify FP32 elapsed times against one cap or a cap per row, returning speeds in m/s."""
    samples = np.asarray(times, dtype='<f4')
    cap = np.asarray(cap_mps, dtype=float)
    if cap.shape not in ((), (len(samples),)) or not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError('Invalid target VP PIT cap')
    delta = np.diff(samples.astype(float), axis=1)
    if not np.isfinite(samples).all() or np.any(delta <= 0):
        raise ValueError('Invalid serialized PIT elapsed times')
    # Each stored timestamp may round by at most half an FP32 ULP.
    ulp = np.spacing(np.abs(samples)).astype(float)
    rounding = (ulp[:, :-1] + ulp[:, 1:]) * .5
    minimum = STEP / cap.reshape(-1, 1) - rounding[:, intervals]
    if np.any(minimum <= 0):
        raise ValueError('FP32 PIT time precision cannot establish the speed cap')
    speed, allowed = STEP / delta[:, intervals], STEP / minimum
    if not np.all(speed <= allowed * (1 + 1e-12)):
        raise ValueError('Serialized PIT VP exceeds the physical track cap after bias correction')
    return speed, allowed


def speeds(T):
    """T (E, n) elapsed times -> speed on each 5 m segment (E, n-1); some profiles alternate sample to sample"""
    dt = np.diff(T, axis=1)
    dt = np.concatenate([dt[:, :1], dt, dt[:, -1:]], 1)
    dt = (dt[:, :-2] + dt[:, 1:-1] + dt[:, 2:]) / 3
    return STEP / np.maximum(dt, 1e-4)
