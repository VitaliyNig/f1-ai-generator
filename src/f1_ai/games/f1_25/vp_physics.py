"""Force balance and row response of the VP Main lap for cars with a complete native VTF.

The coefficients are effective values fitted to the shipped VP tables of a few
teams on the training layouts. Generalization requires independent validation.
"""
import math
from dataclasses import dataclass, replace

import numpy as np


# Slicks lose grip in one step once the surface counts as wet. Shipped rows
# at 0.7 and 0.8 grip lie on two different square-root branches.
WET_GRIP = .72
WET_REFERENCE = .6
# Rows solved exactly. The rest is interpolated between their speeds.
GRIP_ANCHORS = ((.5, .6, .7, WET_GRIP), (WET_GRIP+1e-6, .8, .9, 1.))
PREVIEW_FADE_M = 10.
PREVIEW_MAX_MPS = 100.
DIFFICULTY_ANCHORS = (0., .4, .7, 1.)


@dataclass(frozen=True)
class Calibration:
    q_aero: float
    q_drag: float
    mu_lat: float
    mu_drv: float
    mu_brk: float
    k_load: float
    eta_trans: float
    wheelbase_k: float
    brake_pressure: float = 1.
    arc_m: float = 0.      # length over which the car averages the path curvature


@dataclass(frozen=True)
class Response:
    """Grip, braking and throttle of a row relative to full skill on dry slicks.

    Difficulty limits the cornering speed, the braking effort, the rate at which
    the throttle opens and the drive it reaches. Engine power does not depend on it.
    """
    slick_wet: float       # slicks on a wet surface
    wets_dry: float        # wet tyres on a dry surface
    wets_wet: float        # wet tyres on a wet surface
    wet_power: float       # exponent of grip below the wet step
    novice: float          # lateral grip used at difficulty 0
    brake_straight: float  # braking effort at difficulty 0 before the corner
    brake_corner: float    # and inside it
    brake_power: float     # exponent of difficulty for the straight
    jerk_novice: float     # growth of the acceleration after an apex, m/s3
    jerk_expert: float
    jerk_power: float
    wet_drag: float
    wet_drag_fast: float
    drs_race: float = 0.   # rear wing opening in the zones, as a share of the full effect
    drs_quali: float = 0.
    combined: float = 0.   # how far the unused lateral grip also narrows the friction ellipse
    preview: float = 0.    # seconds ahead at which the slowest point of a bend sets the speed
    preview_novice: float = 0.
    drive_novice: float = 30.  # wheel force per mass that difficulty 0 does not exceed, m/s2

    def surface(self, tyre, grip):
        wet = grip <= WET_GRIP
        scale = (self.wets_wet if wet else self.wets_dry) if tyre == 1 else (self.slick_wet if wet else 1.)
        return scale*(WET_REFERENCE*(grip/WET_REFERENCE)**self.wet_power if wet else grip)

    def share(self, difficulty):
        return self.novice+(1.-self.novice)*min(1., max(0., difficulty))


@dataclass(frozen=True)
class Driver:
    """Longitudinal behaviour of every row on the stations of one Main grid."""
    grip: np.ndarray       # surface grip per row
    straight: np.ndarray   # braking effort per row
    corner: np.ndarray
    jerk: np.ndarray
    weight: np.ndarray     # 1 on straights, 0 in corners, per station
    side: np.ndarray       # lateral axis of the friction ellipse per row
    preview: np.ndarray    # seconds per row
    timid: np.ndarray      # share of the drive above `gentle` that a row gives up
    gentle: float          # m/s2

    def check(self, rows, stations):
        for value in (self.grip, self.straight, self.corner, self.jerk, self.side):
            if value.shape != (rows,) or not np.all(np.isfinite(value) & (value > 0.)):
                raise ValueError('VP driver response must be positive for every row')
        for value in (self.preview, self.timid):
            if value.shape != (rows,) or not np.all((value >= 0.) & (value <= 1.)):
                raise ValueError('VP driver preview and drive shares must be within 0..1 for every row')
        if not self.gentle > 0.:
            raise ValueError('VP driver acceleration must be positive')
        if self.weight.shape != (stations,) or not np.all((self.weight >= 0.) & (self.weight <= 1.)):
            raise ValueError('VP driver station weights do not match the grid')

    def anticipate(self, limit, stations):
        """Corner speed limit of a driver who settles for the slowest point just ahead."""
        if not self.preview.any():
            return limit
        n = limit.shape[1]
        step = float(np.median(np.diff(stations)))
        reach = np.minimum(limit, PREVIEW_MAX_MPS)*self.preview[:, None]
        out = limit.copy()
        for k in range(1, min(n-1, int(math.ceil((float(reach.max())+PREVIEW_FADE_M)/step)))+1):
            late = np.maximum(k*step-reach, 0.)/PREVIEW_FADE_M
            ahead = np.roll(limit, -k, axis=1)
            np.minimum(out, np.where(late < 1., ahead+late*np.maximum(limit-ahead, 0.), np.inf), out=out)
        return out

    def brake_share(self):
        return self.corner+(self.straight-self.corner)*self.weight[:, None]


CALIBRATION = {
    'f1_2025_vehicle_package': Calibration(
        q_aero=.8129, q_drag=.8348, mu_lat=2.136, mu_drv=1.183, mu_brk=2.813, k_load=.161, eta_trans=.9293,
        wheelbase_k=3.116, brake_pressure=.7402, arc_m=5.073),
    'f1_2026_vehicle_package': Calibration(
        q_aero=.9364, q_drag=.8145, mu_lat=2.149, mu_drv=1.207, mu_brk=2.736, k_load=.2452, eta_trans=.8954,
        wheelbase_k=2.255, brake_pressure=.6935, arc_m=4.795),
    'f2_2025_vehicle_package': Calibration(
        q_aero=.7591, q_drag=.728, mu_lat=2.122, mu_drv=1.043, mu_brk=2.841, k_load=.1947, eta_trans=.855,
        wheelbase_k=3.729, brake_pressure=.8472, arc_m=5.225),
}
RESPONSE = {
    'f1_2025_vehicle_package': Response(
        slick_wet=.9791, wets_dry=.974, wets_wet=.9848, wet_power=.9421, novice=.5919, brake_straight=.2761,
        brake_corner=.71, brake_power=2.003, jerk_novice=3.044, jerk_expert=8.584, jerk_power=2.757,
        wet_drag=1.122, wet_drag_fast=1.122, drs_race=.5103, drs_quali=1, combined=.6262, preview=.1943,
        preview_novice=.1998, drive_novice=12.58),
    'f1_2026_vehicle_package': Response(
        slick_wet=.9741, wets_dry=.9765, wets_wet=.9814, wet_power=.9382, novice=.5906, brake_straight=.2787,
        brake_corner=.7984, brake_power=1.993, jerk_novice=3.329, jerk_expert=8.13, jerk_power=2.033,
        wet_drag=1.172, wet_drag_fast=1.074, combined=.4384, preview=.1616, preview_novice=.177,
        drive_novice=12.19),
    'f2_2025_vehicle_package': Response(
        slick_wet=.9791, wets_dry=.9904, wets_wet=.9941, wet_power=.9654, novice=.5761, brake_straight=.2725,
        brake_corner=.6081, brake_power=1.964, jerk_novice=2.405, jerk_expert=9.246, jerk_power=4.17,
        wet_drag=1.167, wet_drag_fast=1.167, combined=.4094, preview=.1584, preview_novice=.1992,
        drive_novice=7.883),
}
for table in (CALIBRATION, RESPONSE):
    table['f2_2024_vehicle_package'] = table['f2_2026_vehicle_package'] = table['f2_2025_vehicle_package']


def supports(car):
    up = car.upshift
    return bool(car.package in CALIBRATION and up and len(up['multiples']) == len(car.gear_ratios)-1 and car.asset_root and car.wheel_geometry
                and car.suspension and car.limiter_rotation_rate is not None)


def measured(grid):
    """The balance was fitted on surveyed crossfall. A flat route needs the older model, which absorbs it."""
    valid = grid.get('bank_valid')
    return valid is not None and float(np.mean(valid)) >= .95


def main_grid(car, grid):
    """The path curvature as the shipped laps respond to it."""
    c = CALIBRATION[car.package]
    if not c.arc_m:
        return grid
    stations, length = np.asarray(grid['stations_m'], dtype=float), float(grid['length_m'])
    # The closing segment of a lap is shorter than the regular step.
    count = max(8, round(length/2.5))
    even = np.arange(count)*length/count
    kappa = np.interp(even, stations, np.asarray(grid['kappa_h'], dtype=float), period=length)
    wave = 2.*math.pi*np.fft.rfftfreq(count, length/count)
    kappa = np.fft.irfft(np.fft.rfft(kappa)*np.exp(-.5*(wave*c.arc_m)**2), count)
    return dict(grid, kappa_h=np.maximum(np.interp(stations, even, kappa, period=length), 0.))


def calibrated(car):
    """Whether the profile already carries this force balance."""
    return car.gear_schedule == 'native' and car.package in RESPONSE


def main_car(car):
    c = CALIBRATION[car.package]
    car = replace(car, q_aero=c.q_aero, q_drag=c.q_drag, mu_lat0=c.mu_lat, mu_drv0=c.mu_drv, mu_brk0=c.mu_brk,
                  k_load=c.k_load, eta_trans=c.eta_trans, wheelbase_k=c.wheelbase_k,
                  brake_pressure=c.brake_pressure, gear_schedule='native')
    return car.with_shaft_ers() if car.has_ers else car


def lateral_grip(car, tyre, grip, difficulty):
    """Grip that sets the corner speed of a row, relative to dry slicks at full skill."""
    if not (math.isfinite(grip) and grip > 0. and math.isfinite(difficulty)):
        raise ValueError('Invalid VP grip or difficulty')
    r = RESPONSE[car.package]
    return r.surface(tyre, grip)*r.share(difficulty)


def drs_opening(car, group):
    r = RESPONSE[car.package]
    return r.drs_quali if group else r.drs_race


def cornering_share(car, difficulty):
    """Lateral grip used at a difficulty. Its square root orders the corner speeds."""
    return RESPONSE[car.package].share(difficulty)


def difficulty_of(car, share):
    low = RESPONSE[car.package].novice
    return min(1., max(0., round((share-low)/(1.-low), 9)))


def difficulty_anchors(car):
    return tuple(cornering_share(car, d) for d in DIFFICULTY_ANCHORS)


def wet_drag(car, group):
    r = RESPONSE[car.package]
    return r.wet_drag if group == 0 else r.wet_drag_fast


def driver(car, headers, weight):
    r = RESPONSE[car.package]
    d = np.array([min(1., max(0., float(h[2]))) for h in headers])
    return Driver(grip=np.array([r.surface(int(h[0]), float(h[6])) for h in headers]),
                  straight=r.brake_straight+(1.-r.brake_straight)*d**r.brake_power,
                  corner=r.brake_corner+(1.-r.brake_corner)*d,
                  jerk=r.jerk_novice+(r.jerk_expert-r.jerk_novice)*d**r.jerk_power,
                  weight=np.asarray(weight, dtype=float),
                  side=(r.novice+(1.-r.novice)*d)**r.combined,
                  preview=r.preview_novice+(r.preview-r.preview_novice)*d,
                  timid=1.-d, gentle=r.drive_novice)


def main_options(car, wing, headers, weight):
    from . import vp_tyre_work as work
    return dict(recheck_deploy=True, driver=driver(car, headers, weight),
                tyre_work=work.prepare(car, wing, headers, wets=True))
