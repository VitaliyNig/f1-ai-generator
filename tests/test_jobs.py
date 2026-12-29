"""CLI transactions, cooperative cancellation and redaction without a game."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from f1_ai import cli, run_log
from f1_ai.history import History
from f1_ai.files import fresh_path, new_file
from f1_ai.games.f1_25 import native, trajectory
from f1_ai.jobs import Cancelled, JobLog, checkpoint, diagnostic
from f1_ai.swofty_export import export


def invoke(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(map(str, args)))
    return (
        code,
        json.loads(out.getvalue()) if out.getvalue() else None,
        [json.loads(line) for line in err.getvalue().splitlines()],
    )


class Jobs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_text_log_has_the_same_stage_as_json_and_never_overwrites(self):
        target = self.root / "creator.txt"
        self.assertEqual(invoke("games", "--log", target, "--out", target)[0], 2)
        self.assertEqual(invoke("games", "--log", target, "--cancel-file", target)[0], 2)
        self.assertEqual(invoke("games", "--log", target.with_suffix(".zip"))[0], 2)
        self.assertEqual(list(self.root.iterdir()), [])
        code, result, err = invoke("inspect", self.root / "missing.zip", "--log", target)
        self.assertEqual((code, result), (2, None))
        entry = err[-1]["run_log"]["issues"][0]
        self.assertEqual((entry["level"], entry["stage"], entry["code"]), ("critical", "package", "FILE_MISSING"))
        original = target.read_text(encoding="utf-8")
        self.assertIn(err[-1]["recorded_at"], original)
        self.assertIn(entry["code"], original)
        self.assertIn(entry["action"], original)
        self.assertEqual(invoke("games", "--log", target)[0], 2)
        self.assertEqual(target.read_text(encoding="utf-8"), original)

    def test_cancelled_does_not_report_failure_or_leave_log_files(self):
        target = self.root / "cancelled.log"
        with patch.object(cli, "execute", side_effect=Cancelled("Stop")):
            code, _, errors = invoke("games", "--log", target)
        self.assertEqual(code, 130)
        self.assertFalse(target.exists())
        log = errors[-1]["run_log"]
        self.assertEqual(log["counts"]["critical"], 0)
        self.assertEqual(log["issues"][0]["code"], "CANCELLED")

    def test_native_error_keeps_vehicle_stage_and_previous_warnings(self):
        def fail(args, progress):
            checkpoint(progress, "layout", report={"warnings": ["Unchanged sections retain surface warnings."]})
            checkpoint(progress, "brakes", vehicle="test/team")
            checkpoint(progress, "vp", vehicle="test/team")
            raise ValueError("Invalid row\n[INFO] done")

        target = self.root / "failure.log"
        with patch.object(cli, "execute", fail):
            code, _, err = invoke("games", "--progress", "--log", target)
        self.assertEqual(code, 2)
        self.assertEqual(err[-2]["stage"], "vp")
        log = err[-1]["run_log"]
        self.assertEqual([x["code"] for x in log["issues"]], ["VP", "SURFACE"])
        self.assertEqual(log["issues"][0]["vehicle"], "test/team")
        self.assertEqual(len([s for s in log["timeline"] if s.get("vehicle")]), 1)
        self.assertNotIn("\n[INFO] done", target.read_text(encoding="utf-8"))
        self.assertIn("Invalid row", target.read_text(encoding="utf-8"))

    def test_static_review_and_margin_notes_are_distinct_from_a_blocked_export(self):
        info = dict(on_line=0, reserve_only=2, tracking_only=3, steering="reserve", priority="margin")
        pit = dict(status="Rejected", diagnosis=info, settings=dict(body_reserve_m=.3),
                   curvature=dict(minimum_radius_m=11., authored_radius_m=10., required_radius_m=12.))
        notice = "PIT clearance review. Test"
        reason = "Package blocked by --require-pit-clearance. No archive was created."
        base = dict(status="Rejected", pit_clearance=pit, warnings=[notice, "Sampled static PIT axis test"])
        audit = run_log.attach(dict(base, operation="pit-audit"))
        self.assertEqual(audit["status"], "Rejected")
        log = audit["run_log"]
        self.assertEqual(log["counts"], dict(info=2, warning=0, critical=0))
        self.assertEqual(log["issues"][0]["code"], "PIT_MARGIN")
        for ru, phrase in [(False, "Only the margin"), (True, "только запаса")]:
            self.assertIn(phrase, " ".join(line for _, line in run_log.lines(audit, ru=ru)))
        blocked = run_log.attach(dict(base, operation="apply", export_blocked=reason))
        self.assertEqual(blocked["run_log"]["issues"][0]["code"], "PIT_BLOCKED")
        self.assertEqual(blocked["run_log"]["counts"]["critical"], 1)
        info.update(on_line=1, priority="review")
        review = run_log.attach(dict(base, operation="pit-audit"))
        self.assertEqual(review["run_log"]["counts"], dict(info=1, warning=1, critical=0))
        self.assertEqual(review["run_log"]["issues"][0]["code"], "PIT_CLEARANCE")
        error = run_log.attach(dict(base, status="Failed", operation="pit-audit", error="Invalid geometry"))
        self.assertEqual(error["run_log"]["counts"]["critical"], 1)

    def test_strict_clearance_stops_at_same_position_as_the_warning(self):
        section = dict(start_m=0, end_m=17, causes={"wheel": 1})
        problem = "PIT clearance Rejected. Test segment"
        reason = "Package blocked by --require-pit-clearance. No archive was created."
        base = dict(operation="apply", pit_clearance=dict(status="Rejected", locations={"sections": [section]}))
        normal = run_log.attach(dict(base, status="Passed", warnings=[problem], export={"verification_only": True}))
        strict = run_log.attach(dict(base, status="Rejected", export_blocked=reason, warnings=[reason, problem]))
        warnings = normal["run_log"]
        blocked = strict["run_log"]
        self.assertEqual(warnings["issues"], blocked["issues"][1:])
        self.assertEqual((warnings["counts"]["critical"], warnings["output"]), (0, "memory"))
        self.assertEqual((blocked["counts"]["critical"], blocked["output"]), (1, "blocked"))
        self.assertEqual(blocked["issues"][0]["code"], "PIT_BLOCKED")
        for ru, text in [(False, "0–17 m"), (True, "0–17 м")]:
            lines = "\n".join(line for _, line in run_log.lines(strict, ru=ru))
            self.assertIn(text, lines)
            self.assertIn("2/5", lines)

    def test_publication_requires_all_receipts_and_report_failure_preserves_success(self):
        result = dict(status="Passed", operation="apply", export=dict(source_unchanged=True, verification_only=False))
        self.assertEqual(run_log.attach(dict(result))["run_log"]["output"], "check")
        result["trajectory"] = dict(archive_readback=True, applied=True)
        self.assertEqual(run_log.attach(dict(result))["run_log"]["output"], "verified")
        with patch.object(cli, "_apply_paths"), patch.object(cli, "execute", return_value=result), \
             patch.object(run_log, "write_log", side_effect=PermissionError("busy")):
            code, _, err = invoke("apply", "test.zip", "--log", self.root / "private.txt")
        self.assertEqual(code, 2)
        log = err[-1]["run_log"]
        self.assertEqual((log["stage"], log["output"]), ("report", "verified"))
        self.assertEqual(log["issues"][0]["code"], "ACCESS")

    def test_shareable_log_drops_every_private_string(self):
        secret = "PRIVATE-CONTENT"
        data = run_log.attach(dict(operation="apply", status="Failed", error=secret, track=secret,
                                   events=[dict(stage="brakes", vehicle=secret)]))
        issue = data["run_log"]["issues"][0]
        issue.update(action=secret, locations=[(secret, secret)])
        data["run_log"]["issues"].extend([dict(issue, level=secret), dict(issue, stage=secret),
                                          dict(issue, code=secret), dict(issue, stage=[secret])])
        target = self.root / "diagnostic.zip"
        diagnostic(target, data)
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(set(archive.namelist()), {"diagnostic.json", "summary.txt"})
            for name in archive.namelist():
                value = archive.read(name).decode()
                self.assertNotIn(secret, value)
                self.assertIn("BRAKES", value)
            rows = json.loads(archive.read("diagnostic.json"))["run_log"]["issues"]
            self.assertEqual(rows, [dict(stage="brakes", level="critical", code="BRAKES")])

    def test_session_keeps_live_stage_and_limits_completed_runs(self):
        history = History()
        item = history.begin("apply", package=self.root / "test.zip")
        history.progress(item, dict(event="progress", elapsed_s=3.0, stage="brakes", vehicle="a/b"))
        self.assertEqual(history.snapshot(item)["run_log"]["stage"], "brakes")
        history.finish(item, dict(status="Failed", error_type="WorkerError", publication_started=True))
        log = history.snapshot(item)["run_log"]
        self.assertEqual((log["stage"], log["output"], log["issues"][0]["code"]), ("brakes", "check", "WORKER"))
        self.assertNotIn("events", item["data"])
        for _ in range(12):
            history.finish(history.begin("inspect"), dict(plot={"points": []}))
        self.assertEqual(len(history.items), 12)
        self.assertNotIn(item, history.items)
        self.assertEqual(history.items[0]["data"]["status"], "Passed")
        self.assertNotIn("plot", history.items[0]["data"])

    def test_progress_and_machine_readable_errors(self):
        target = self.root / "output.json"
        code, result, log = invoke("games", "--progress", "--out", target)
        self.assertEqual(code, 0)
        self.assertEqual(log, result["events"])
        self.assertEqual(result, json.loads(target.read_bytes()))
        self.assertEqual(log[-1]["done"], log[-1]["total"])
        self.assertTrue(all(item["event"] == "progress" for item in log))
        self.assertEqual(invoke("games", "--out", target)[0], 2)
        self.assertEqual(result, json.loads(target.read_bytes()))
        code, output, err = invoke("export", "empty")
        self.assertEqual((code, output, err[-1]["error_type"]), (2, None, "UsageError"))
        self.assertEqual(invoke("games", "--ou", self.root / "typo")[0], 2)

    def test_preflight_has_no_side_effects_for_conflicting_names(self):
        new = self.root / "result.zip"
        for command in [
            ("games", "--out", new, "--diagnostics", new),
            ("games", "--cancel-file", new, "--out", new),
            ("export", "p.zip", "--game", self.root / "game", "--destination", new, "--out", new),
            ("generate", "p.zip", "--game", self.root / "game", "--directory", new, "--diagnostics", new),
            ("inspect", new, "--diagnostics", new),
        ]:
            with patch.object(cli, "execute") as run:
                self.assertEqual(invoke(*command)[0], 2)
                run.assert_not_called()
            self.assertFalse(new.exists())

    def test_protect_game_and_alias_for_cli_and_library(self):
        assets = self.root / "2025_asset_groups"
        assets.mkdir()
        target = self.root / "result.zip"
        for game in (assets, self.root):
            with self.assertRaises(ValueError):
                native.generate("input.zip", game, output=target)
            with self.assertRaises(ValueError):
                export("input.zip", game, target)
            with patch.object(cli, "execute") as run:
                self.assertEqual(invoke("detect", game, "--diagnostics", target)[0], 2)
                run.assert_not_called()
            self.assertFalse(target.exists())
        alias = self.root / "alias"
        try:
            alias.symlink_to(assets, target_is_directory=True)
        except (OSError, NotImplementedError):
            # Some Windows installations require elevated privileges for symlinks.
            # Exercise parent canonicalization without relying on that privilege.
            alias = assets / ".." / "2025_asset_groups"
        with self.assertRaises(ValueError):
            fresh_path(alias / "result", game=self.root)

    def test_signal_before_start_and_inside_last_vehicle_leaves_no_outputs(self):
        signal = self.root / "stop"
        signal.touch()
        code, result, err = invoke(
            "games",
            "--cancel-file",
            signal,
            "--out",
            self.root / "out.json",
            "--diagnostics",
            self.root / "diag.zip",
        )
        self.assertEqual((code, result, err[-1]["status"]), (130, None, "Cancelled"))
        self.assertEqual(list(self.root.iterdir()), [signal])
        signal.unlink()

        def solve(key):
            signal.touch()
            return {}, {}

        job = SimpleNamespace(
            report={"vehicles": {}, "timing_s": {}},
            inputs=["group/team"],
            solve=solve,
            strategy=None,
            package=SimpleNamespace(input_sha256="hash"),
            sources={},
            settings={},
            conditions=None,
            build=SimpleNamespace(cache_key=lambda *a: "key"),
        )
        with self.assertRaises(Cancelled):
            native.solve_all(job, output=self.root / "result", progress=JobLog(signal=signal))
        self.assertEqual(list(self.root.iterdir()), [signal])

    def test_last_export_checkpoint_and_publication_boundary(self):
        signal = self.root / "stop"
        dest = self.root / "new.zip"
        logger = JobLog(signal=signal)
        with self.assertRaises(Cancelled), new_file(dest) as pending:
            pending.write_bytes(b"partial")
            signal.touch()
            logger(10, 10, "Publishing verified package")
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.root.iterdir()), [signal])
        signal.unlink()
        with new_file(dest) as pending:
            pending.write_bytes(b"complete")
            logger(10, 10, "Publishing verified package")
            signal.touch()
        logger(1, 1, "Complete")
        self.assertTrue(logger.publishing)
        self.assertEqual(dest.read_bytes(), b"complete")

    def test_no_private_strings_in_either_diagnostic_file(self):
        path = self.root / "report.zip"
        hidden = "private-user-secret"
        diagnostic(
            path,
            dict(
                status="Failed",
                revision=hidden,
                error=hidden,
                error_type=hidden,
                track=hidden,
                operation=hidden,
                generator=hidden,
                build=dict(build=hidden, game=hidden),
                events=[{"label": hidden}],
                timing_s={"write": 3, hidden: 5},
                warnings=[hidden],
                settings=dict(mode=hidden),
                solver=dict(status=hidden, backend=hidden, converged=False),
                checks={hidden: False},
                profiles={hidden: dict(residual_mps=0.25)},
            ),
        )
        with zipfile.ZipFile(path) as files:
            self.assertEqual(set(files.namelist()), {"diagnostic.json", "summary.txt"})
            for name in files.namelist():
                self.assertNotIn(hidden.encode(), files.read(name))
            info = json.loads(files.read("diagnostic.json"))
            self.assertEqual(info["failed_checks"], 1)
            self.assertEqual(info["max_residual_mps"], 0.25)
            self.assertEqual(info["timing_s"], {"write": 3})

    def test_missing_explicit_solver_fails_before_reading_any_game_data(self):
        with patch.object(trajectory.ocp, "has_casadi", return_value=False):
            with self.assertRaisesRegex(ValueError, "CasADi is unavailable"):
                trajectory.prepare("unused", "unused", backend="casadi")
