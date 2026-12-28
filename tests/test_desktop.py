"""Desktop contract tests run without a display or an installed game."""

from pathlib import Path
import tempfile
import unittest

from f1_ai import cli, desktop, review
from f1_ai.catalog import GAMES
from f1_ai.games.f1_25.dynamics import DOWNFORCE_LEVELS


class Desktop(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        file = root / "example (offline).zip"
        file.touch()
        self.base = dict(
            package=file,
            game=root,
            report=file,
            csv=file,
            before=file,
            after=file,
            car="group/team",
            classes=["f1_2026"],
            team="example",
        )
        self.cli = cli.parser()

    def parse(self, op, **options):
        args = desktop.command(op, {**self.base, **options})
        return self.cli.parse_args(args)

    def test_actions_round_trip_through_public_parser(self):
        for op in desktop.ACTIONS:
            with self.subTest(op=op):
                self.assertEqual(self.parse(op).command, op)
        self.assertEqual(GAMES["f1_25"]["wing_options"], DOWNFORCE_LEVELS)
        self.assertEqual(self.parse("profiles").classes, ["f1_2026"])
        self.assertEqual(self.parse("profiles", qualifying=True).qualifying, True)
        with self.assertRaises(ValueError):
            self.parse("profiles", pit_entry=20.0)
        self.assertEqual(self.parse("profiles", pit_cap=18, pit_entry=20, pit_exit=25).pit, [18.0, 20.0, 25.0])

    def test_hidden_filters_and_disabled_export_writes(self):
        args = self.parse("export", destination="unexpected.zip")
        self.assertIsNone(args.destination)
        self.assertTrue(args.verify_only)
        self.assertFalse(args.repair_pit or args.repair_zones or args.align_controllers)
        with self.assertRaises(ValueError):
            self.parse("export", write_package=True)
        args = self.parse("export", write_package=True, destination="new.zip", repair_pit=True)
        self.assertEqual(args.destination, Path("new.zip"))
        self.assertTrue(args.repair_pit)
        self.assertFalse(args.repair_zones or args.align_controllers)
        args = self.parse("strategy", complete_roster=True)
        self.assertIsNone(args.classes)
        self.assertIsNone(args.team)
        self.assertTrue(args.plot_data and args.strategy and args.complete_roster)
        self.assertEqual(args.mode, "measured")
        with self.assertRaises(ValueError):
            self.parse("generate", mode="geometry")
        self.assertEqual(self.parse("generate", mode="geometry", pit_limit_mps=15).pit_limit_mps, 15.0)

    def test_desktop_results_do_not_collapse_physical_and_numerical_statuses(self):
        data = {
            "cases": {
                "bank": {
                    "lap_s": 1.0,
                    "status": "Passed",
                    "residual_mps": 0.0,
                    "physical_status": "Inconclusive",
                    "physical_error_mps": 1.0,
                }
            }
        }
        self.assertEqual([r[0] for r in review.review_rows(data)], ["Passed", "Review"])
        with self.assertRaises(ValueError):
            review.Chart("Broken", "m", "m/s", [1.0, 2.0], {"speed": [3.0]})
        self.assertFalse(review.charts({"vehicles": {"safety": {"brake_markers": 5}}}, "safety"))
        profile = dict(
            stations_m=[0.0, 5.0, 10.0],
            profiles={"team": dict(speed_mps=[20.0, 16.0, 16.0], braking=[dict(start_m=0.0, end_m=5.0)])},
            brake_points=[dict(station_m=None), dict(station_m=4.0)],
        )
        (chart,) = review.charts(profile, "team")
        self.assertEqual(chart.markers, (4.0,))
        self.assertEqual(chart.bands, ((0.0, 5.0),))
