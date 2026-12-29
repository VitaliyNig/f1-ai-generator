"""Authored axle centres and steering constraints. No game files are modified."""

import copy

import numpy as np


PLANNING_RADIUS_MARGIN = 1.15


def _one(parent, name):
    matches = parent.findall(name)
    if len(matches) != 1:
        raise ValueError(f"Expected one native {name} field")
    return matches[0]


def _value(parent, name):
    text = _one(parent, name).get("value")
    if text is None:
        raise ValueError(f"Missing native {name} value")
    return text


def steering_view(root, preset):
    """Return a steering-only view. This does not apply the complete upgrade."""
    if preset == "DONOR":
        return root
    if preset != "VERY_HIGH":
        raise ValueError("Unknown native PIT preset")
    result = copy.deepcopy(root)
    steering = _one(result, "Steering")
    upgrade = _one(result, './Upgrade[@name="very_high"]')
    for section in upgrade:
        if section.tag not in ("Steering", "GearBox", "SuspensionSystem"):
            raise ValueError("Unsupported native upgrade geometry")
        if section.tag == "SuspensionSystem" and any(item.tag != "Brake" for item in section):
            raise ValueError("Native upgrade changes unresolved wheel geometry")
    changes = _one(upgrade, "Steering")
    if not len(changes) or len({child.tag for child in changes}) != len(changes):
        raise ValueError("Missing or repeated native steering upgrade operation")
    for item in changes:
        if item.tag not in ("MaxSteeringLock", "AckermannSteering") or set(item.attrib) != {"value"}:
            raise ValueError("Unsupported native steering upgrade operation")
        _one(steering, item.tag).attrib = dict(item.attrib)
    return result


def _angles(root):
    steering = _one(root, "Steering")
    lock = float(_value(steering, "MaxSteeringLock"))
    ack = float(_value(steering, "AckermannSteering"))
    if not np.isfinite([lock, ack]).all():
        raise ValueError("Invalid native steering angles")
    return lock, ack


def _extent(a, b, angle):
    # The maximum projection may occur strictly inside the steering interval.
    phase = min(angle, np.arctan2(b, a))
    return float(a * np.cos(phase) + b * np.sin(phase))


def wheel_geometry(root):
    """Bound the four complete tyre projections under steer and toe."""
    lock, ack = _angles(root)
    suspension = _one(root, "SuspensionSystem")
    axles = suspension.findall("Suspension")
    if len(axles) != 2:
        raise ValueError("Unsupported native wheel axle count")
    wheels = []
    for axle in axles:
        x = abs(float(_value(axle, "LocalRestPositionX")))
        z = float(_value(axle, "LocalRestPositionZ"))
        name = _value(axle, "TyreType")
        tyres = [t for t in suspension.findall("Tyre") if t.get("name") == name]
        if len(tyres) != 1:
            raise ValueError("Missing or duplicate native tyre")
        width = float(_value(tyres[0], "TyreWidth"))
        radius = float(_value(tyres[0], "TyreRadius"))
        toe = abs(float(_value(axle, "Toe")))
        model = _value(axle, "UseModelPositions")
        angle = (max(lock, lock + ack) if z > 0 else 0.0) + toe
        if not (
            0 < x < 2
            and abs(z) < 5
            and 0 < width < 1
            and 0 < radius < 1
            and 0 <= angle < np.pi / 2
            and model in ("true", "false")
        ):
            raise ValueError("Invalid native wheel projection")
        for side in (-1, 1):
            wheels.append(
                dict(
                    x=side * x,
                    z=z,
                    half_width=_extent(width / 2, radius, angle),
                    half_length=_extent(radius, width / 2, angle),
                    use_model_positions=model == "true",
                )
            )
    if not min(w["z"] for w in wheels) < 0 < max(w["z"] for w in wheels):
        raise ValueError("Native wheel axles do not bracket the reference")
    return wheels


def steering_geometry(root):
    """Use the smaller Ackermann wheel angle and include half the axle track."""
    lock, ack = _angles(root)
    wheels = [e for e in root.iter() if e.find("LocalRestPositionZ") is not None]
    z = [float(_value(e, "LocalRestPositionZ")) for e in wheels]
    x = [abs(float(_value(e, "LocalRestPositionX"))) for e in wheels]
    if len(z) < 2 or not np.isfinite([x, z]).all() or not 0 < min(lock, lock + ack) < 1:
        raise ValueError("Unsupported native PIT steering geometry")
    base, track = max(z) - min(z), max(x)
    radius = base / np.tan(min(lock, lock + ack)) + track
    if not 2 < radius < 100:
        raise ValueError("Invalid native PIT steering radius")
    return dict(
        wheelbase_m=base,
        halftrack_m=track,
        max_lock_rad=lock,
        ackermann_rad=ack,
        min_radius_m=float(radius),
        model_positions=any(
            e.find("UseModelPositions") is not None and _value(e, "UseModelPositions") == "true" for e in wheels
        ),
    )
