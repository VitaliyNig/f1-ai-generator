"""Synthetic OCP publication and native-grid controls. No game files are required."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from f1_ai import cli, files
from f1_ai.catalog import operation
from f1_ai.games.f1_25 import analysis, bxml, erp_writer, line_application as app, native, synthesis, vp_times as vp
from test_native import ellipse, headers
from test_trajectory import study


class GuidedTests(unittest.TestCase):
    def test_explicit_application_cannot_silently_run_export_with_an_old_line(self):
        handler = operation("f1_25", "apply")
        with patch("f1_ai.swofty_export.export") as export:
            handler("in", "game", "out")
            self.assertTrue(
                all(
                    export.call_args.kwargs[k]
                    for k in ("repair_pit", "repair_zones", "align_controllers", "optimize_line",
                              "fit_pit", "driver_guidance")
                )
            )
            handler("in", "game", "out", keep_pit_line=True, keep_guidance=True)
            self.assertFalse(export.call_args.kwargs["fit_pit"])
            self.assertFalse(export.call_args.kwargs["driver_guidance"])
            with self.assertRaises(TypeError):
                handler("in", "game", "out", optimize_line=False)
        with self.assertRaisesRegex(ValueError, "full export"):
            native.prepare("in", "game", optimize_line=True)

    def test_auto_output_name_reserves_inputs_and_stays_outside_installation(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            source = folder / "test.zip"
            source.write_bytes(b"untouched")
            game = folder / "game"
            game.mkdir()
            suggested = folder / "test_AI.zip"
            suggested.touch()
            args = cli.parser().parse_args(["apply", str(source)])
            with patch(
                "f1_ai.games.f1_25.installation.discover",
                return_value=[type("Game", (), dict(root=game, compatible=True))()],
            ):
                cli._apply_paths(args)
            self.assertEqual(args.destination, folder / "test_AI_2.zip")
            args.out = args.destination
            with self.assertRaisesRegex(ValueError, "distinct"):
                files.preflight(args)
            with patch.object(Path, "home", return_value=folder):
                self.assertEqual(files.suggested_zip(game / "test.zip", game), args.destination)
            self.assertEqual(source.read_bytes(), b"untouched")

    def test_refused_or_interrupted_optimization_has_no_publication(self):
        from f1_ai.jobs import Cancelled

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "test.zip"
            source.write_bytes(b"original")
            dest = folder / "out.zip"
            call = operation("f1_25", "apply")
            with patch.object(native, "prepare", side_effect=app.Rejected({"applied": False}, "no gain")):
                data = call(source, folder / "game", dest)
            self.assertFalse(data["trajectory"]["applied"])
            self.assertEqual(data["status"], "Rejected")
            with patch.object(native, "prepare", side_effect=Cancelled("stop")), self.assertRaises(Cancelled):
                call(source, folder / "game", dest)
            self.assertEqual(list(folder.iterdir()), [source])
            self.assertEqual(source.read_bytes(), b"original")

    def test_continuous_progress_closes_the_seam_and_rejects_reversals(self):
        line = study().line
        self.assertGreater(app.forward_bound(line, line * 1.01), 0.90)
        moved = line.copy()
        moved[[0, -1]] = moved[[-1, 0]]
        for bad in (line[::-1], moved, line * 0.1, np.zeros_like(line), line[:-1]):
            with self.assertRaises(ValueError):
                app.forward_bound(line, bad)

    def test_final_curve_hash_ignores_only_independent_marker_edits(self):
        source = study().root
        parts = bxml.encode(source, little=True), bxml.tsmd(source)
        altered = copy.deepcopy(source)
        altered.find("gates")[3].find("position").set("x", "60")
        proof = {"geometry_sha256": app.geometry_stamp(altered)}
        import xml.etree.ElementTree as ET

        ET.SubElement(altered, "brake_lines")

        def payload():
            return {"a": erp_writer.Replacement("AISplineData", parts, bxml.checked_fragments(altered, parts))}

        self.assertEqual(len(app.verify_payload(payload(), proof)), 2)
        altered.find("links")[3].set("to_gate", "23")
        with self.assertRaisesRegex(ValueError, "geometry"):
            app.verify_payload(payload(), proof)
        with self.assertRaisesRegex(ValueError, "one changed"):
            app.verify_payload({}, proof)

    def test_only_main_width_follows_the_new_geometry_and_both_blocks_round_trip(self):
        old = native.layout(ellipse())
        old_grid = synthesis.vp_route_grids(old[0], old[2])[0]
        updated = ellipse()
        for gate in updated.roots["AISplineData"].find("gates"):
            p = gate.find("position")
            p.set("x", str(float(p.get("x")) * 1.04))
        geometry = native.layout(updated)
        ais, lines, pit, _ = geometry
        grids = synthesis.vp_route_grids(ais, pit)
        car = synthesis._synthetic_vtf_profile("f1_2026_vehicle_package", "example")
        brake = synthesis._build_default_brake_schema(car.package, lines, 20.0)
        old_count = len(old_grid["stations_m"])
        new_count = len(vp.resample(vp.racing_line(ais), True)[0])
        pit_count = len(vp.resample(pit, False)[0])
        self.assertNotEqual(old_count, new_count)

        def run(m, p, *, apply=True):
            records = {
                "AIBrakeSettings": {"data": [bxml.encode(brake, little=True), bxml.tsmd(brake)]},
                "VPTimes": {"data": [vp.encode(headers([m, p]))]},
            }
            return native.synthesize(
                records,
                car,
                geometry,
                grids,
                cap=20.0,
                wing="medium",
                pressure=1.0,
                original_main=(old[0], old_grid) if apply else None,
            )

        with self.assertRaisesRegex(ValueError, "VP Main width"):
            run(old_count, pit_count, apply=False)
        with self.assertRaisesRegex(ValueError, "VP Main width"):
            run(old_count - 5, pit_count)
        with self.assertRaisesRegex(ValueError, "PIT"):
            run(old_count, pit_count - 1)
        result, details = run(old_count, pit_count)
        binary = result["vp_times"]
        self.assertEqual(vp.encode(vp.decode(binary)), binary)
        self.assertEqual(
            native.roster(vp.decode(binary)), native.roster(vp.decode(vp.encode(headers([new_count, pit_count]))))
        )
        self.assertEqual(details["input_samples"], [old_count, pit_count])
        self.assertEqual(details["samples"], [new_count, pit_count])
        oldaxis = synthesis.vp_main_stations(old[0], old_grid, old_count)
        newaxis = synthesis.vp_main_stations(ais, grids[0], new_count)
        chart = analysis.clock_view(
            headers([old_count, pit_count]),
            vp.decode(binary),
            (newaxis, grids[1]["stations_m"]),
            source_main=oldaxis,
        )
        self.assertEqual(len(chart["main"]["before_stations_m"]), old_count - 1)
        self.assertEqual(len(chart["main"]["stations_m"]), new_count - 1)
        self.assertNotIn("before_stations_m", chart["pit_1"])

    def test_preview_identity_is_checked_before_layout_or_solver(self):
        from f1_ai import desktop
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "test.zip"
            source.touch()
            game = folder / "game"
            game.mkdir()
            opts = dict(package=source, game=game, destination=folder / "out.zip", source_sha256="b" * 64)
            args = cli.parser().parse_args(desktop.command("apply", opts))
            self.assertEqual(args.source_sha256, "b" * 64)
            with (
                patch.object(native, "adapter") as target,
                patch.object(native, "inspect", return_value=SimpleNamespace(input_sha256="c" * 64)),
                patch.object(app, "optimize") as solver,
            ):
                target.return_value.detect.return_value.classes = ("f1_2026",)
                with self.assertRaisesRegex(files.ChangedSource, "changed"):
                    cli.execute(args)
                solver.assert_not_called()
            self.assertEqual(set(folder.iterdir()), {source, game})

    def test_shape_admission_rejects_both_regression_and_nonfinite_evidence(self):
        quality = dict(
            buildgraph=dict(bgj190_p50_pct=14.0, bgj190_p95_pct=50.0, straight_alt_rate=0.22),
            straights={k: 0.0 for k in app._STRAIGHT},
        )
        self.assertEqual(app._shape_failures(quality, quality), [])
        for metric, old, bad in (
            ("chord_max_m", 2.0, 2.01),
            ("kappa_p95", 0.0, 0.002),
            ("sign_flips_per_100m", 0.3, np.nan),
        ):
            base, trial = copy.deepcopy(quality), copy.deepcopy(quality)
            base["straights"][metric], trial["straights"][metric] = old, bad
            self.assertIn(metric, app._shape_failures(base, trial))
        for value in (50.01, np.inf):
            trial = copy.deepcopy(quality)
            trial["buildgraph"]["bgj190_p95_pct"] = value
            self.assertIn("buildgraph", app._shape_failures(quality, trial))

    def test_contact_needs_four_new_audits_and_no_defects_in_any_changed_stencil(self):
        from f1_ai.games.f1_25 import pace_guard

        frame = study()
        frame.model["trn_source"] = object()
        active = copy.deepcopy(frame.root)
        j = int(np.flatnonzero(~frame.locked)[0])
        active.find("gates")[j].find("normal").set("x", "0.1")
        n = len(frame.line)
        masks = {k: np.zeros(n, dtype=bool) for k in ("unsupported", "missing", "raised", "gates", "planning")}
        audits = [dict(trn_checked_samples=20)] * 4

        def run(rows=audits):
            with patch.object(pace_guard, "_probe", return_value=(masks, rows, True)):
                return app._contact(frame, active, {"ids": np.arange(n)})

        with self.assertRaisesRegex(ValueError, "surface"):
            run(audits[:-1])
        for offset in (-2, -1, 0, 1):
            masks["unsupported"][:] = False
            masks["unsupported"][(j + offset) % n] = True
            with self.assertRaisesRegex(ValueError, "contact"):
                run()
        masks["unsupported"][:] = False
        masks["missing"][(j + 2) % n] = True
        result = run()
        self.assertFalse(result["all_supported"])
        self.assertEqual(result["changed_segments"], 4)
        self.assertEqual(result["unchanged_findings"]["missing"], [(j + 2) % n])
        frame.locked[j] = True
        with self.assertRaisesRegex(ValueError, "protected"):
            run()

    def test_paired_start_is_reciprocal_main_only_and_never_opens_gap(self):
        import xml.etree.ElementTree as ET
        from f1_ai.games.f1_25 import zones

        root = study().root
        gates = root.find("gates")
        partner = gates[-1]
        partner.append(copy.deepcopy(gates[14].find("position")))
        group = "corner_start_lines"
        markers = ET.SubElement(root, group)
        gate = partner.get("id")
        first = ET.SubElement(markers, "corner_start_line", id="80", gate_id="16", pair_id=gate)
        other = ET.SubElement(markers, "corner_start_line", id="7", gate_id=gate, pair_id="16")

        def move(old=16, new=15, update=True):
            return zones._move(root, [(group, old, new)], new_line=update)

        with self.assertRaisesRegex(ValueError, "Preserve"):
            move(update=False)
        for old, new in ((16, 13), (16, 17), (int(gate), 15)):
            with self.assertRaises(ValueError):
                move(old, new)
        trial, changes = move()
        start, pit = trial.find(group)
        self.assertEqual((start.get("gate_id"), start.get("pair_id")), ("15", gate))
        self.assertEqual((pit.get("pair_id"), pit.get("gate_id")), ("15", gate))
        self.assertEqual((first.get("gate_id"), other.get("pair_id")), ("16", "16"))
        self.assertEqual(changes[0]["reciprocal_pair"], [16, 15])
        partner.remove(partner.find("position"))
        partner.append(copy.deepcopy(gates[17].find("position")))
        with self.assertRaisesRegex(ValueError, "farther"):
            move()
        other.set("pair_id", "17")
        with self.assertRaisesRegex(ValueError, "Preserve"):
            move()

    def test_late_single_brake_keeps_zone_owner_and_requires_measured_improvement(self):
        from f1_ai.games.f1_25 import zones

        case = ellipse()
        source = case.roots["AISplineData"]
        fault = dict(
            kind=zones._LATE_BRAKE,
            route="track",
            gate=79,
            zone_start_gate=72,
            braking_kmh=61,
            needs_braking=True,
            covered_by_zone=True,
        )

        def run(remaining=(), **changes):
            report = dict(problems=[dict(fault, **changes)])
            with patch.object(zones.layout_guards, "validate"):
                return zones._main_anchors(case, report, lambda p: dict(problems=list(remaining)))[0]

        for edit in (
            dict(gate=77),
            dict(route="pit"),
            dict(needs_braking=False),
            dict(braking_kmh=None),
            dict(covered_by_zone=False),
        ):
            self.assertEqual(run(**edit), [])
        self.assertEqual(run([fault]), [])
        self.assertEqual(run([dict(fault, gate=78)]), [])
        with patch.object(zones, "guard_side_ids", side_effect=[(1,), (2,)]):
            self.assertEqual(run(), [])
        changes = run()
        self.assertEqual((changes[0]["before"], changes[0]["after"]), (0, 79))
        self.assertEqual(source.find("brake_lines")[0].get("gate_id"), "0")
        self.assertEqual(case.roots["AISplineData"].find("brake_lines")[0].get("gate_id"), "79")

    def test_pit_entry_reserve_preserves_both_clocks_and_requires_the_same_bend_and_vehicle(self):
        from f1_ai.games.f1_25 import export_plan as plan
        from types import SimpleNamespace
        from unittest.mock import Mock

        key = "test-team"
        now = dict(
            kind="pit bend without corner annotation",
            route="pit",
            gate=15,
            phase="before_910",
            braking_kmh=19,
            needs_braking=False,
            covered_by_zone=False,
            station_m=73.0,
            braking_witness=dict(source=key, row=6, tyre="wet"),
        )
        then = dict(
            now,
            kind="pit apex without corner zone",
            needs_braking=True,
            braking_kmh=38,
            braking_witness=dict(source=key, row=8, tyre="dry"),
        )
        job = SimpleNamespace(
            original_main=(object(), object()),
            inputs={key: {"VPTimes": {}}},
            report={"vehicles": {key: {"vp": native.digest(b"new")}}},
        )
        prior = Mock()
        prior.solve.return_value = ({"vp_times": b"old"}, {})
        with (
            patch.object(native, "original_approach", return_value=prior) as previous,
            patch.object(plan.zones, "Profiles") as profile,
        ):

            def check(warning=now, issue=then):
                profile.return_value.check.return_value = {"problems": [issue]}
                return plan._entry_reserve(job, {"warnings": [warning]}, None)

            for updates in (
                dict(phase="from_911"),
                dict(route="track"),
                dict(covered_by_zone=True),
                dict(braking_kmh=None),
                dict(needs_braking=True),
                dict(braking_witness=None),
            ):
                self.assertEqual(check(warning=dict(now, **updates)), [])
            previous.assert_not_called()
            for updates in (
                dict(phase="between_910_911"),
                dict(gate=14),
                dict(station_m=75.0),
                dict(route="track"),
                dict(needs_braking=False),
                dict(braking_witness=dict(source="different")),
            ):
                self.assertEqual(check(issue=dict(then, **updates)), [])
            (change,) = check()
            proof = change["approach_evidence"]
            self.assertEqual((proof["before_kmh"], proof["after_kmh"]), (38, 19))
            self.assertEqual(
                (proof["original_vp_sha256"], proof["applied_vp_sha256"]),
                (native.digest(b"old"), native.digest(b"new")),
            )
            self.assertEqual(proof["vehicle"], key)
            prior.solve.assert_called_with(key, include_strategy=False)
            job.original_main = None
            self.assertEqual(check(), [])
        self.assertNotIn("approach_evidence", then)

    def test_previous_approach_rebuilds_main_grid_without_changing_pit_or_active_job(self):
        from f1_ai.games.f1_25.conditions import Conditions
        from dataclasses import replace

        prior = native.layout(ellipse())
        current = ellipse()
        current.roots["AISplineData"].find("gates")[3].find("position").set("x", "160")
        geometry = native.layout(current)
        grids = synthesis.vp_route_grids(geometry[0], geometry[2])
        conditions = Conditions({}, "medium", 1.0, grids, {}, {}, None, None, None)
        job = native.Job(
            current,
            None,
            {},
            geometry,
            grids,
            {},
            {},
            {},
            conditions,
            {},
            strategy=object(),
            original_main=(prior[0], None),
            plot_data=True,
        )
        baseline = native.original_approach(job)
        self.assertIs(baseline.geometry[0], prior[0])
        self.assertIsNot(baseline.geometry[0], job.geometry[0])
        self.assertIs(baseline.conditions.grids, baseline.grids)
        self.assertIsNone(baseline.strategy)
        self.assertIsNone(baseline.original_main)
        self.assertFalse(baseline.plot_data)
        self.assertNotEqual(baseline.grids[0]["length_m"], job.grids[0]["length_m"])
        self.assertTrue(np.array_equal(baseline.grids[1]["points_xyz"], job.grids[1]["points_xyz"]))
        self.assertIsNotNone(job.strategy)
        with self.assertRaisesRegex(ValueError, "different pit routes"):
            native.original_approach(replace(job, geometry=(*geometry[:3], (0.1, 0.8))))
