"""Cross-version gates cannot be made green by dropping the same control twice."""

import base64
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from f1_ai.benchmarks import benchmark, compare

spec = importlib.util.spec_from_file_location(
    "gate", Path(__file__).resolve().parents[1] / "tools/check_evidence.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class GateTest(unittest.TestCase):
    def setUp(self):
        self.ref = dict(benchmark(), revision="a" * 40, operation="benchmark")

    def test_incomplete_or_unbounded_benchmark_even_in_both_files(self):
        for action in [
            lambda d: d["cases"].pop("fast"),
            lambda d: d["cases"]["bank"].update(tolerance_mps=0.1),
            lambda d: d["cases"]["fast"].update(seconds=[1.0, 2.0, -3.0]),
            lambda d: d.update(api=0),
            lambda d: d.update(status="Failed"),
            lambda d: d["cases"]["circle"].update(speed_sha256="bogus"),
            lambda d: d["cases"]["fast"].update(lap_s=True),
            lambda d: d["cases"]["varying-curvature"].update(physical_status="Passed"),
        ]:
            report = copy.deepcopy(self.ref)
            action(report)
            with self.assertRaises(ValueError):
                compare(report, report)

    def test_fresh_comparator_rejects_misattribution_and_retains_regressions(self):
        after = copy.deepcopy(self.ref)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "classic-before.json").write_text(json.dumps(self.ref), encoding="utf-8")
            env = dict(REFERENCE="a" * 40, GITHUB_SHA="b" * 40)

            def run():
                env["AFTER_CLASSIC"] = base64.b64encode(json.dumps(after).encode()).decode("ascii")
                return gate.evaluate(folder, "classic", None, 6, env)

            with self.assertRaises(ValueError):
                run()
            (folder / "classic-after.json").unlink()
            after["revision"] = env["GITHUB_SHA"]
            after["cases"]["hairpin"]["vmin_mps"] -= 0.01
            result = run()
            self.assertEqual(result["regressions"], ["hairpin"])
            row = result["cases"]["hairpin"]
            self.assertEqual(row["status"], "Failed")
            self.assertEqual(row["timing"]["status"], "Inconclusive")
            self.assertAlmostEqual(row["metrics"]["vmin_mps"]["absolute"], 0.01)
            self.assertTrue((folder / "classic-comparison.json").is_file())

    def test_transport_has_a_fixed_size_and_no_dynamic_commands(self):
        self.assertEqual(gate.decode("e30="), b"{}")
        for value in ("", None, "e30=\n", "☃", "x" * (gate.MAX_BYTES * 2), "!!!!"):
            with self.assertRaises(ValueError):
                gate.decode(value)
        with self.assertRaises(ValueError):
            gate.check_scope(self.ref, "a" * 40, "bounded/1")
