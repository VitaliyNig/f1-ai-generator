"""Synthetic PIT decks with analytic downward rays. No optional backend required."""
import unittest

import numpy as np

from f1_ai.games.f1_25.clearance import PIT_HARD_ROAD_CODES, Surface
from f1_ai.games.f1_25.pit_pavement import PAVEMENT, connected_pavement


def strips(grade=.06, shift=0., gap=0.):
    def pair(a, b, y):
        p, q = [a, y - 10 * grade, -10], [a, y + 10 * grade, 10]
        r, s = [b, p[1], -10], [b, q[1], 10]
        return [[p, q, r], [q, s, r]]
    return pair(-8., 0., 0.) + pair(gap, 8., shift)


class Deck:
    """Horizontal XZ split and y = grade*z. The right deck can have a step or hole."""
    def __init__(self, grade, *, step=0., missing=False):
        self.grade, self.step, self.missing = grade, step, missing

    def run(self, origins, directions, output):
        x, y, z = origins.T
        right = x >= 0
        top = self.grade * z + (x > .75) * self.step
        ids = np.where(right, 2, 0)
        return dict(geomID=np.where(self.missing & (x > .75), -1, 0), primID=ids, tfar=y-top)


def road(material="DDT+", *, grade=.06, caps=(), pit=True, **options):
    faces = strips(grade) + list(caps)
    data = Surface.from_triangles(faces, ["SDT+"]*2 + [material]*2 + ["DDT+"]*len(caps), pit=pit)
    data._ground_scene = Deck(grade, **options)
    return data


POINT = np.array([[0., 0., 0.]])
HEADING = np.array([[0., 0., 1.]])
FLEET = [dict(wheels=[dict(x=x, z=z, half_width=.2, half_length=.35)
                      for x in (-.75, .75) for z in (-1.6, 1.6)])]


class PitPavement(unittest.TestCase):
    def test_exact_edge_connectivity_excludes_cracks_point_contacts_and_steep_decks(self):
        def check(faces):
            return connected_pavement(np.array(faces, dtype="f4"),
                                      np.array(["SDT+"]*2 + ["DDT+"]*(len(faces)-2)), PIT_HARD_ROAD_CODES)
        for grade in (-.15, -.06, 0., .06, .15):
            self.assertEqual(check(strips(grade)).tolist(), [False, False, True, True])
        for faces in (strips(.17), strips(shift=.1), strips(gap=.001), strips() + [strips()[2]]):
            self.assertFalse(check(faces).any())
        point = strips()
        point[2][1] = [.01, .6, 10.]
        self.assertFalse(check(point).any())

    def test_tilted_continuous_apron_is_paved_but_raw_material_survives(self):
        for material in PAVEMENT:
            for grade in (-.09, 0., .09):
                deck = road(material, grade=grade)
                body, _ = deck.body(POINT, HEADING, allow_wing_overhang=True)
                self.assertTrue(body[0])
                ok, info = deck.wheel_support(POINT, HEADING, FLEET)
                self.assertTrue(ok[0])
                self.assertGreater(info["connected_paving_samples"], 0)
                self.assertEqual(deck.ground_hit([[.75, 0., 0.]])[1][0], material)
        ordinary = road(pit=False)
        self.assertFalse(ordinary.body(POINT, HEADING, allow_wing_overhang=True)[0][0])
        self.assertFalse(ordinary.wheel_support(POINT, HEADING, FLEET)[0][0])

    def test_top_hit_void_step_and_unverified_materials_still_fail(self):
        for deck in (road(step=.08), road(missing=True), road("GRS+"), road("METL"),
                     road("WALL"), road("ASTR"), road("????")):
            ok, _ = deck.wheel_support(POINT, HEADING, FLEET)
            self.assertFalse(ok[0])

    def test_narrow_raised_face_survives_road_relative_test(self):
        for x in (.65, 1.15):
            cap = [[x, .12, .02], [x, .12, .04], [x+.01, .12, .02]]
            for connected in (False, True):
                deck = road(caps=[cap])
                # Even connectivity elsewhere cannot authorize a raised cap here.
                deck.pit_paved[-1] = connected
                core = np.zeros(1, bool)
                ok, counts = deck.body(POINT, HEADING, allow_wing_overhang=True, core_hits=core)
                self.assertFalse(ok[0])
                self.assertEqual(counts["wall_bad"], 1)
                self.assertEqual(core[0], x < 1.)

    def test_paved_surface_never_masks_a_second_wall_or_a_higher_unknown_hit(self):
        rail = [[.2, .07, .35], [.2, .07, .36], [.2, .12, .35]]
        deck = road()
        deck.wall_triangles = np.array([rail], dtype=np.float32)
        self.assertFalse(deck.body(POINT, HEADING, allow_wing_overhang=True)[0][0])
        deck = road(caps=[[[.1, .2, 0.], [.1, .2, 1.], [1., .2, 0.]]])
        self.assertFalse(deck.pit_paved[-1])
        deck.ground_codes[-1] = "METL"
        # A winning upper layer cannot inherit support from a lower road.
        class Upper(Deck):
            def run(self, origins, directions, output):
                data = super().run(origins, directions, output)
                right = origins[:, 0] > 0
                data["primID"][right] = 4
                data["tfar"][right] = origins[right, 1] - .2
                return data
        deck._ground_scene = Upper(0.)
        ok, info = deck.wheel_support(POINT, HEADING, FLEET)
        self.assertFalse(ok[0])
        self.assertEqual(info["connected_paving_samples"], 0)

    def test_horizontal_and_height_bounds_are_independent_on_a_slope(self):
        # This face rises above the plane only in the 30 cm reserve.
        ramp = [[.95, .0, 0.], [.95, .006, .1], [1.29, .05, 0.]]
        deck = road(caps=[ramp])
        deck.pit_paved[-1] = True
        core = np.zeros(1, bool)
        ok, counts = deck.body(POINT, HEADING, allow_wing_overhang=True, core_hits=core)
        self.assertFalse(ok[0])
        self.assertEqual(counts["wall_bad"], 1)
        self.assertFalse(core[0])

    def test_missing_floor_cannot_certify_a_grade(self):
        deck = road(missing=True)
        ok, counts = deck.body(POINT, HEADING, allow_wing_overhang=True)
        self.assertFalse(ok[0])
        self.assertEqual(counts["floor_bad"], 1)
        self.assertEqual(counts["wall_bad"], 1)


class Bank:
    """Independent analytic road. Cross grade and heading are in world XZ."""
    def __init__(self, grade, heading, *, fault="", along=0.):
        self.grade, self.fault, self.along = grade, fault, along
        self.heading = heading
        self.right = np.cross(heading, [0., 1., 0.])

    def run(self, origins, directions, output):
        x, z = origins @ self.right, origins @ self.heading
        y = self.grade*x + self.along*z
        side = x > .75
        if self.fault == "step":
            y = y + .07 * side
        elif self.fault == "drop":
            y = y - .07 * side
        elif self.fault == "shelf":
            y = y + .1 * (x > .3)
        ok = np.where(side & (self.fault == "gap"), -1, 0)
        return dict(geomID=ok, primID=np.zeros(len(y), int), tfar=origins[:, 1]-y)


def on_bank(grade, heading, width=.27, *, fault="", along=0., pit=True):
    deck = road(pit=pit)
    deck._ground_scene = Bank(grade, heading, fault=fault, along=along)
    if fault == "kerb":
        deck.ground_codes[0] = "RMBL"
    fleet = [dict(wheels=[dict(w, half_width=width) for w in FLEET[0]["wheels"]])]
    return deck.wheel_support(POINT, heading[None], fleet)


class CrossSlope(unittest.TestCase):
    def test_smooth_bank_is_distinct_from_longitudinal_grade_or_a_kerb(self):
        for sign in (-1, 1):
            grade = sign * .3
            heading = HEADING[0]
            self.assertFalse(on_bank(grade, heading, pit=False)[0][0])
            ok, evidence = on_bank(grade, heading)
            self.assertTrue(ok[0])
            self.assertEqual(evidence["banked_wheel_grids"], 4)
            self.assertFalse(on_bank(grade, heading, along=.23)[0][0])
            self.assertFalse(on_bank(sign*.55, heading)[0][0])
            for defect in ("step", "drop", "shelf", "gap", "kerb"):
                self.assertFalse(on_bank(grade, heading, fault=defect)[0][0])

    def test_rotated_bank_pairs(self):
        rng = np.random.default_rng(18731)
        for i in range(64):
            yaw = rng.uniform(-np.pi, np.pi)
            heading = np.array([np.sin(yaw), 0., np.cos(yaw)])
            grade = rng.choice([-1., 1.]) * rng.uniform(.28, .36)
            width = rng.uniform(.22, .29)
            self.assertFalse(on_bank(grade, heading, width, pit=False)[0][0])
            self.assertTrue(on_bank(grade, heading, width)[0][0])
            for defect in ("step", "drop", "shelf", "gap", "kerb"):
                self.assertFalse(on_bank(grade, heading, width, fault=defect)[0][0])
