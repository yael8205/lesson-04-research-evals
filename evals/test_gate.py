import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gate import check


class BaselineCheckTests(unittest.TestCase):
    def run_check(self, baseline_text, items):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            thresholds = root / "thresholds.json"
            baseline = root / "baseline.json"
            thresholds.write_text('{"_about": "test"}', encoding="utf-8")
            if baseline_text is not None:
                baseline.write_text(baseline_text, encoding="utf-8")
            with patch("gate.THRESHOLDS", thresholds), patch("gate.BASELINE", baseline):
                return check({"metrics": {}, "items": items})

    def test_baseline_passes_when_approved_tasks_still_pass(self):
        failures = self.run_check(
            json.dumps({"tasks": {"kept": True, "previously_failed": False}}),
            [{"id": "kept", "passed": True}],
        )

        self.assertEqual(failures, [])

    def test_regressed_and_missing_approved_tasks_fail(self):
        failures = self.run_check(
            json.dumps({"tasks": {"regressed": True, "missing": True, "not_required": False}}),
            [{"id": "regressed", "passed": False}],
        )

        baseline_failure = next(failure for failure in failures if failure[0] == "baseline")
        self.assertEqual(baseline_failure[1:3], (2.0, 0.0))
        self.assertEqual(baseline_failure[3], "no longer pass: regressed; not run: missing")

    def test_absent_baseline_does_not_apply_regression_rule(self):
        self.assertEqual(self.run_check(None, []), [])

    def test_malformed_baseline_fails_closed(self):
        failures = self.run_check("not json", [])

        baseline_failure = next(failure for failure in failures if failure[0] == "baseline")
        self.assertIsNone(baseline_failure[1])
        self.assertIn("could not read baseline", baseline_failure[3])


if __name__ == "__main__":
    unittest.main()