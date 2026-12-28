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

from f1_ai import cli
from f1_ai.files import fresh_path, new_file
from f1_ai.games.f1_25 import native, trajectory
from f1_ai.jobs import Cancelled, JobLog, diagnostic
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
