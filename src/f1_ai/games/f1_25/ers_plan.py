"""Derive missing 2026 track settings using a freshly calculated baseline VP."""

import hashlib
import math
import re
from statistics import median

import numpy as np

from . import dynamics, vp_times
from .ers_binding import for_manifest
from .formats import parse_bxml, read_erp_selected


CAR = ('f1_2026_vehicle_package', 'redbull')
FAST_KMH = 250
FACTORS = (
    'MediumDeployFactor',
    'MediumDerateFactor',
    'HotLapDeployFactor',
    'HotLapDerateFactor',
    'HarvestTorqueFactor',
)
ACTIVATION_AFTER_APEX = 0.012
MIN_GAP = 0.01
BRAKE_WINDOW_M = 400


def _select_trace_row(blocks) -> np.ndarray:
    """Pick undamaged dry max-diff/max-grip ers_cat=0 max-eff median-mass row from Block 0."""
    if not blocks or not blocks[0] or len(blocks[0]) < 3 or not blocks[0][2]:
        raise ValueError('VPTimes blocks are empty or missing main block rows')
    main_rows = blocks[0][2]
    clean_rows = [r for r in main_rows if int(r[0][3]) == 0]
    pool = clean_rows if clean_rows else list(main_rows)
    cand = [
        r
        for r in pool
        if int(r[0][0]) == 0
        and abs(float(r[0][2]) - 1.0) < 1e-3
        and int(r[0][4]) == 0
        and abs(float(r[0][6]) - 1.0) < 1e-3
    ]
    if not cand:
        dry_race = [r for r in pool if int(r[0][0]) == 0 and int(r[0][4]) == 0]
        if dry_race:
            max_diff = max(float(r[0][2]) for r in dry_race)
            at_diff = [r for r in dry_race if abs(float(r[0][2]) - max_diff) < 1e-3]
            max_grip = max(float(r[0][6]) for r in at_diff)
            cand = [r for r in at_diff if abs(float(r[0][6]) - max_grip) < 1e-3]
    if not cand:
        cand = pool
    max_eff = max(float(r[0][1]) for r in cand)
    top_eff = sorted((r for r in cand if abs(float(r[0][1]) - max_eff) < 1e-3), key=lambda r: float(r[0][5]))
    return np.array(top_eff[len(top_eff) // 2][1], float)


def features(t):
    """Speed every 5 m from the VP time grid: longest fast run (wrapping the line), fast fraction, and the braking
    start / apex of the last slow corner before the line."""
    t_arr = np.asarray(t, dtype=float)
    if len(t_arr) < 2:
        raise ValueError('VP time trace must have at least 2 stations')
    dt = np.maximum(np.diff(t_arr), 1e-6)
    v = 5.0 / dt * 3.6
    length = 5.0 * (len(t_arr) - 1)
    v = np.convolve(np.r_[v[-2:], v, v[:2]], np.ones(5) / 5, 'valid')  # 25 m mean: VP cell noise
    fast = v > FAST_KMH
    runs, run = [], 0
    for f in np.r_[fast, fast]:
        run = run + 5 if f else (runs.append(run) or 0)
    runs.append(run)
    n = len(v)
    v_pad = np.concatenate([v[-5:], v, v[:5]]) if n >= 5 else np.take(v, np.arange(-5, n + 5), mode='wrap')
    p95 = float(np.percentile(v, 95))
    slow = [i for i in range(n) if v[i] == v_pad[i : i + 11].min() and v[i] < 0.75 * p95]
    apex = slow[-1] if slow else n - 1
    # braking start: the last cell at the peak speed within BRAKE_WINDOW_M before the apex
    back = int(BRAKE_WINDOW_M / 5)
    lo = apex - back
    if lo >= 0:
        window = v[lo : apex + 1]
        brake = lo + int(np.flatnonzero(window >= window.max() - 0.5)[-1])
    else:
        idx = (np.arange(lo, apex + 1)) % n
        window = v[idx]
        brake = int(idx[int(np.flatnonzero(window >= window.max() - 0.5)[-1])])
    return dict(
        length=length,
        longest_fast_m=float(min(max(runs), length)),
        fast_fraction=float(fast.mean()),
        last_brake=brake * 5.0 / length,
        last_apex=apex * 5.0 / length,
    )


def generate(own, refs, overrides=None):
    """own: features of the new track; refs: official() rows; overrides: {field: {value, reason} | float}."""
    x = lambda f: np.array([f['longest_fast_m'] / 1000, f['fast_fraction'], f['length'] / 5000])
    result, basis = {}, {}
    for field in FACTORS:
        vals = [s[field] for _, _, s in refs if field in s]
        if not vals:
            continue
        result[field] = round(median(vals), 3)
        basis[field] = f'official median of {len(vals)}'
    rows = [(x(f), s['HarvestLimitMGUK'], t) for t, f, s in refs if s.get('HarvestLimitMGUK', 0) > 0]
    if not rows:
        raise ValueError('No reference tracks with positive HarvestLimitMGUK for ERS nearest-neighbor matching')
    X = np.array([r[0] for r in rows])
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    d = np.linalg.norm((X - mu) / sd - (x(own) - mu) / sd, axis=1)
    nn = np.argsort(d)[:3]
    result['HarvestLimitMGUK'] = round(float(median(rows[i][1] for i in nn)) / 1e5) * 1e5
    result['HarvestLimitQualifyingMGUK'] = result['HarvestLimitMGUK']
    basis['HarvestLimitMGUK'] = 'median of nearest ' + ', '.join(rows[i][2] for i in nn)
    det = round(own['last_brake'], 3)
    if own['last_brake'] > own['last_apex']:
        act = round((own['last_apex'] + ACTIVATION_AFTER_APEX) % 1.0, 3)
    else:
        act = min(round(max(own['last_apex'] + ACTIVATION_AFTER_APEX, det + MIN_GAP), 3), 0.999)
        det = min(det, max(0.0, round(act - MIN_GAP, 3)))
    result['OverrideDetectionLapProgress'] = det
    result['OverrideActivationLapProgress'] = act
    basis['OverrideDetectionLapProgress'] = 'braking start into the last corner before the line'
    basis['OverrideActivationLapProgress'] = f'its apex + {ACTIVATION_AFTER_APEX}'
    for field, o in (overrides or {}).items():
        if isinstance(o, dict):
            result[field] = o['value']
            basis[field] = 'project override: ' + str(o.get('reason', 'explicit'))
        else:
            result[field] = float(o)
            basis[field] = 'project override'
    return result, basis


PROGRESS = ("OverrideDetectionLapProgress", "OverrideActivationLapProgress")
LIMITS = ("HarvestLimitMGUK", "HarvestLimitQualifyingMGUK")


def official(game):
    """Read the native 2026 reference fleet locally with explicit car ownership."""
    assets = dynamics.game_asset_root(game)
    package, team = CAR
    erp = assets / package / "teams" / team / "wep" / (team + ".erp")
    rid = f"eaid://{package}/teams/{team}/handling/{team}.vtf"
    vtf = read_erp_selected(erp, lambda r, k: r == rid and k == "VTF")[rid]["data"][0]
    root = parse_bxml(vtf)
    refs, digests = [], {"vtf": hashlib.sha256(vtf).hexdigest()}
    for item in root.findall("EnergyRecoverySystem/TrackSettings"):
        track = item.find("Track").get("value")
        if not re.fullmatch(r"[a-z0-9_]{1,72}", track) or track in digests:
            raise ValueError("Invalid ERS reference identity")
        path = assets / "environment_package" / "tracks" / track / "ai" / package / team / (team + ".erp")
        if not path.is_file():
            continue
        key = f"eaid://environment_package/tracks/{track}/ai/{package}/{team}/{team}.vp_times"
        (raw,) = read_erp_selected(path, lambda r, k: k == "VPTimes" and r == key)[key]["data"]
        values = {e.tag: float(e.get("value")) for e in item if e.tag != "Track" and e.get("value") is not None}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Nonfinite native ERS reference")
        refs.append((track, features(_select_trace_row(vp_times.decode(raw))), values))
        digests[track] = hashlib.sha256(raw).hexdigest()
    if len(refs) < 3:
        raise ValueError("The installed game lacks sufficient ERS reference profiles")
    return refs, digests


def validate(settings, length, refs):
    if not isinstance(settings, dict) or not settings or set(settings) - set(FACTORS + PROGRESS + LIMITS):
        raise ValueError("Unsupported ERS setting")
    for field, value in settings.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Nonfinite or invalid ERS setting")
        if field in PROGRESS:
            continue
        values = [entry[field] for _, _, entry in refs if field in entry]
        if not values or not min(values) <= value <= max(values):
            raise ValueError(f"{field} outside the installed ERS reference range")
    if set(settings).intersection(PROGRESS):
        if not set(PROGRESS) <= settings.keys():
            raise ValueError("Export requires paired overtake detection and activation")
        det, act = (settings[f] for f in PROGRESS)
        delta = abs(det - act)
        if not (det == act == -1 or (0 <= det < 1 and 0 <= act < 1 and min(delta, 1 - delta) * length >= 1.0)):
            raise ValueError("Invalid overtake stations or less than 1 m separation")


def bind(job, game):
    """Keep authored fields. For a missing block, solve again with the derived binding."""
    manifest = job.package.manifest
    refs, digests = official(game)
    if not job.strategy.length:
        raise ValueError("The declared centreline length is required for race export")
    key = "/".join(CAR)
    if digests["vtf"] != job.sources.get(key):
        raise ValueError("ERS reference vehicle does not match the selected handling")
    values = manifest.get("ers")
    meta = dict(official_tracks=len(refs), reference=key, generated=not values)
    if not values:
        files, _ = job.solve(key, include_strategy=False)
        own = features(_select_trace_row(vp_times.decode(files["vp_times"])))
        values, basis = generate(own, refs)
        meta.update(features=own, basis=basis, first_vp_sha256=hashlib.sha256(files["vp_times"]).hexdigest())
    validate(values, job.strategy.length, refs)
    if meta["generated"]:
        updated = dict(manifest, ers=values)
        job.strategy.manifest = updated
        binding = for_manifest(updated)
        for name, car in job.cars.items():
            if name in job.inputs and car.has_ers:
                job.cars[name] = car.for_track(manifest["track_code"], binding)
    job.settings["ers_reference_sha256"] = hashlib.sha256(
        "".join(name + value for name, value in sorted(digests.items())).encode("ascii")
    ).hexdigest()
    meta["settings"] = values
    job.report["ers_plan"] = meta
    return values
