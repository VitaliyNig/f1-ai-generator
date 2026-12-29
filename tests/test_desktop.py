"""Desktop contract tests run without a display or an installed game."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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

    def test_pit_review_is_read_only_and_export_policy_is_explicit(self):
        default = self.parse("pit-audit")
        self.assertEqual(
            (default.tracking_tier, default.steering, default.shoulder), ("street_narrow", "DONOR", "PAVED")
        )
        self.assertTrue(default.plot_data)
        self.assertFalse(default.repair_pit)
        args = self.parse(
            "pit-audit", tracking_tier="narrow", steering="VERY_HIGH", shoulder="ONE_WHEEL", repair_pit=True
        )
        self.assertEqual((args.tracking_tier, args.steering, args.shoulder), ("narrow", "VERY_HIGH", "ONE_WHEEL"))
        self.assertTrue(args.repair_pit)
        self.assertTrue(self.parse("export", require_pit_clearance=True).require_pit_clearance)

    def test_detected_build_restricts_only_installation_dependent_actions(self):
        info = dict(game="f1_25", adapter=GAMES["f1_25"]["adapter"], capabilities=("inspect",))
        for op in ("detect", "inspect", "validate", "optimize", "experiment"):
            with self.subTest(op=op):
                self.assertEqual(desktop.command(op, self.base, build=info)[0], op)
        for op in ("profiles", "generate", "strategy", "trajectory", "export", "native-reference", "pit-audit"):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "Unavailable"):
                desktop.command(op, self.base, build=info)
        info["capabilities"] = ("native_brakes", "native_vp")
        with self.assertRaisesRegex(ValueError, "measured"):
            desktop.command("generate", self.base, build=info)
        fields = dict(self.base, mode="geometry", pit_limit_mps=20)
        self.assertIn("geometry", desktop.command("generate", fields, build=info))
        with self.assertRaisesRegex(ValueError, "again"):
            desktop.command("generate", fields, build=dict(info, adapter="changed"))

    def test_registered_operations_are_explicit(self):
        from f1_ai.catalog import operation

        for game_id in GAMES:
            for name in (
                *GAMES[game_id]["requires"],
                "detect",
                "inspect",
                "validate",
                "optimize",
                "qualifying",
                "ai_cohort",
            ):
                with self.subTest(name=name):
                    self.assertTrue(callable(operation(game_id, name)))
        for game_id, name in (
            ("future", "detect"),
            (None, "inspect"),
            ([], "export"),
            ("f1_25", "__import__"),
            ("f1_25", "_package"),
        ):
            with self.subTest(game=game_id, name=name), self.assertRaises(ValueError):
                operation(game_id, name)
        with self.assertRaisesRegex(ValueError, "measured"):
            operation("f1_25", "strategy")(None, None, mode="geometry")
        with self.assertRaisesRegex(ValueError, "Unsupported game"):
            cli.execute(self.cli.parse_args(["inspect", "missing.zip", "--game-id", "future"]))

    def test_reference_scope_and_resolution_are_explicit(self):
        default = self.parse("native-reference")
        self.assertTrue(default.plot_data)
        self.assertIsNone(default.track)
        self.assertFalse(default.all_teams or default.all_tracks or default.include_partial)
        selected = self.parse("native-reference", reference_track="monza", include_partial=True, repeats="5")
        self.assertEqual(selected.track, ["monza"])
        self.assertTrue(selected.include_partial)
        self.assertEqual(selected.repeats, 5)
        with self.assertRaises(ValueError):
            self.parse("native-reference", reference_track="../monza")

        from f1_ai.experiments.metrics import speed_traces
        from f1_ai.jobs import shareable

        trace = speed_traces(
            range(12),
            range(12),
            {m: [i * 0.5 for i in range(12)] for m in ("production", "reference/1", "projected/1", "bounded/1")},
        )
        self.assertEqual(trace["stations_m"], [5.0, 10.5])
        self.assertEqual(trace["errors_mps"]["production"], [1.0, 1.0])
        anchor = dict(trace=trace, models={"production": dict(speed_mps=dict(mae=1.0))})
        row = dict(
            status="Failed",
            reasons=["Input has no matching marker"],
            rows=3,
            anchors=dict(axis={}, conditions=dict(slicks=anchor, wets=anchor)),
        )
        doc = dict(
            operation="native-reference",
            schema="installed-references/1",
            planned=1,
            transfer_complete=False,
            checks={"Failed": 1},
            circuits={
                "example": dict(panel="measured", status="Failed", results={"f1_2026_vehicle_package/team": row})
            },
        )
        (key,) = review.vehicle_rows(doc)
        self.assertEqual(len(review.charts(doc, key)), 4)
        self.assertEqual(review.indicators(doc, key)[0][1], "Failed")
        self.assertNotIn("errors_mps", review.details(doc, key))
        self.assertIn("Failed", [x[0] for x in review.review_rows(doc)])
        safe = shareable(doc)
        self.assertEqual(safe["reference_checks"], {"Failed": 1})
        self.assertNotIn("example", str(safe))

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

    def test_centred_tyre_cause_survives_an_earlier_obstacle_margin_failure(self):
        from f1_ai.driver_report import pit_causes
        from f1_ai.ui_text import Words

        row = dict(causes=dict(wall=6, wheel=0), on_line_causes=dict(wall=0, wheel=2, pit_centre=1),
                   breakdown=dict(on_line=3, reserve_only=2, tracking_only=1))
        en = pit_causes(row, Words().choose)
        self.assertIn("tyre projection ×2", en)
        self.assertIn("centre outside pit lane ×1", en)
        self.assertIn("only within the safety margin", en)
        self.assertNotIn("body box overlaps", en)
        self.assertIn("проекция шин ×2", pit_causes(row, Words("ru").choose))
        row["on_line_causes"]["wall"] = 1
        self.assertIn("body box overlaps obstacle ×1", pit_causes(row, Words().choose))

    def test_connected_pavement_note_requires_an_actual_tyre_sample(self):
        from f1_ai.driver_report import pit_rows
        from f1_ai.ui_text import Words

        pit = dict(status="Passed", axis=dict(samples=7, axis_faults=dict(count=0)),
                   curvature=dict(required_radius_m=14.), checks=dict(steering=True))
        for lang, phrase in (("en", "paved runoff"), ("ru", "твёрдой обочины")):
            for n in (0, 7):
                pit["centred_paving_samples"] = n
                pit["centred_banked_grids"] = n
                lines = list(pit_rows(dict(pit_clearance=pit), Words(lang).choose))
                self.assertEqual(any(phrase in text for _, text in lines), n > 0)
                bank = "banking" if lang == "en" else "Поперечный уклон"
                self.assertEqual(any(bank in text for _, text in lines), n > 0)

    def test_map_counts_keep_steering_independent_and_localize_distances(self):
        from f1_ai.driver_report import map_summary, pit_location
        from f1_ai.ui_text import Words

        ru, en = Words("ru"), Words("en")
        prior = dict(axis=dict(axis_faults=dict(count=12)))
        pit = dict(checks=dict(axis=True, steering=False), curvature=dict(minimum_radius_m=12.4),
                   axis=dict(axis_faults=dict(count=0)))
        sample = dict(pit_clearance=pit, pit_correction=dict(baseline=prior),
                      guidance=dict(after=dict(main_drl=3, gear=8)))
        rows = map_summary(sample, ru)
        self.assertEqual([x[1] for x in rows], ["12 → 0", "12,40 м", "3", "8"])
        self.assertEqual([x[2] for x in rows], [True, False, None, None])
        self.assertEqual(map_summary(sample, en)[1][1], "12.40 m")
        self.assertEqual(map_summary({}, en)[0][1:], ("—", None))
        self.assertEqual(pit_location(dict(start_m=0., end_m=.12), ru.choose), "0 м")
        self.assertEqual(pit_location(dict(at_m=150.8), en.choose), "151 m")
        self.assertEqual(pit_location(dict(start_m=40.6, end_m=51.2), ru.choose), "41–51 м")
        self.assertEqual(pit_location(dict(segments=(3, 3)), en.choose), "Segment 3")

    def test_first_run_uses_english_and_only_explicit_language_choices_persist(self):
        from f1_ai.ui_text import language, remember_language

        root = self.base["game"]
        preference = root / "F1 AI Generator" / "language.txt"
        with (
            patch.dict("os.environ", LOCALAPPDATA=str(root), XDG_CONFIG_HOME=str(root)),
            patch("locale.getlocale", return_value=("ru_RU", "UTF-8")),
        ):
            self.assertEqual(language(), "en")
            self.assertFalse(preference.exists())
            for value in ("ru", "en"):
                remember_language(value)
                self.assertEqual(preference.read_bytes(), value.encode("ascii"))
                self.assertEqual(language(), value)
            with self.assertRaises(ValueError):
                remember_language("unknown")
            for invalid in (b"", b"ru!", b"uk", b"\xff\xfe"):
                preference.write_bytes(invalid)
                self.assertEqual(language(), "en")
                self.assertEqual(preference.read_bytes(), invalid)

    def test_driver_settings_and_locale_do_not_change_cli_identifiers(self):
        from f1_ai.ui_text import Words
        from f1_ai.ui_review import translated_rows

        ru, en = Words("ru"), Words("en")
        labels = []
        for action in [desktop.GUIDED, *desktop.ACTIONS.values()]:
            labels.append(ru(action.title))
            for part in (action.title, action.caption, action.help):
                self.assertEqual(en(part), part)
                self.assertNotEqual(ru(part), part)
        self.assertEqual(len(labels), len(set(labels)))
        default = self.parse("apply", destination="test,1.zip")
        self.assertEqual(default.destination, Path("test,1.zip"))
        self.assertFalse(default.keep_guidance or default.keep_pit_line or default.require_pit_clearance)
        custom = self.parse("apply", destination="test.zip", keep_guidance=True,
                            keep_pit_line=True, require_pit_clearance=True)
        self.assertTrue(custom.keep_guidance and custom.keep_pit_line and custom.require_pit_clearance)
        fitted = self.parse("pit-audit", fit_pit=True)
        self.assertTrue(fitted.fit_pit)
        self.assertEqual(fitted.tracking_tier, "street_narrow")
        local = self.parse("profiles", fuel="22,5", grip="1,05", pit_cap="16,7", pit_entry=18, pit_exit="18,2")
        self.assertEqual((local.fuel, local.grip, local.pit), (22.5, 1.05, [16.7, 18., 18.2]))
        data = {"warnings": ["Offline export only. No installation or race certification."]}
        self.assertEqual(list(translated_rows(data, en)), list(review.review_rows(data)))
        self.assertIn("локально", list(translated_rows(data, ru))[0][2])
        chart = review.Chart("Pit speed", "Distance in m", "m/s", [0.], {"Input": [32.]})
        russian = ru.chart(chart)
        self.assertEqual(russian.unit, "м/с")
        self.assertIn("Исходная", russian.series)
        self.assertEqual(en.chart(chart).title, "Pit speed")
        self.assertEqual(ru.quantity("13.40 s"), "13,40 с")
        self.assertEqual(ru.quantity("1.27"), "1.27")

    def test_saved_copy_requires_every_requested_change_to_survive_readback(self):
        report = dict(status="Passed", export=dict(source_unchanged=True, verification_only=False),
                      trajectory=dict(applied=True, archive_readback=True), settings={})
        self.assertTrue(desktop.applied(report))
        report["settings"]["driver_guidance"] = "driver-guidance/1"
        self.assertFalse(desktop.applied(report))
        report["guidance"] = dict(applied=True, archive_readback=True)
        self.assertTrue(desktop.applied(report))
        report["pit_correction"] = dict(accepted=True, applied=True)
        self.assertFalse(desktop.applied(report))
        report["pit_correction"]["archive_readback"] = True
        self.assertTrue(desktop.applied(report))
        report["settings"]["require_pit_clearance"] = True
        report["pit_clearance"] = dict(status="Rejected")
        self.assertFalse(desktop.applied(report))
        report["pit_clearance"]["status"] = "Passed"
        self.assertTrue(desktop.applied(report))
        report["export"]["verification_only"] = True
        self.assertFalse(desktop.applied(report))
