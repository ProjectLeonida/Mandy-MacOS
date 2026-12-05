"""Exercise the CI wrapper with small CTest suites that need no build or game files."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


class CTestResultsTest(unittest.TestCase):
    def run_suite(self, cmake_tests):
        with tempfile.TemporaryDirectory() as directory:
            port = Path(directory)
            tree = port / "build/ci-arm64"
            tree.mkdir(parents=True)
            (tree / "CTestTestfile.cmake").write_text(cmake_tests)
            runner = port / "tools/ci/ci_run.py"
            runner.parent.mkdir(parents=True)
            shutil.copyfile(Path(__file__).with_name("ci_run.py"), runner)
            output_dir = port / "results"
            args = [str(runner), "--arch", "arm64", "--units", "top", "--no-build", "--out", str(output_dir)]
            stdout = io.StringIO()
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=80 * 2**30)),
                mock.patch("os.nice"),
                redirect_stdout(stdout),
                self.assertRaises(SystemExit) as result,
            ):
                runpy.run_path(str(runner), run_name="__main__")
            return result.exception.code, json.loads((output_dir / "summary.json").read_text()), stdout.getvalue()

    def test_explicit_skips_are_reported_without_failing_the_run(self):
        code, summary, output = self.run_suite('''
add_test(pass "/usr/bin/true")
add_test(return_skip "/bin/sh" "-c" "exit 77")
set_tests_properties(return_skip PROPERTIES SKIP_RETURN_CODE "77")
add_test(regex_skip "/bin/echo" "optional input absent")
set_tests_properties(regex_skip PROPERTIES SKIP_REGULAR_EXPRESSION "optional input absent")
add_test(disabled "/usr/bin/false")
set_tests_properties(disabled PROPERTIES DISABLED "TRUE")
''')
        self.assertEqual(code, 0, output)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["totals"]["pass"], 1)
        self.assertEqual(summary["totals"]["skipped"], 3)
        self.assertEqual(summary["totals"]["not_run"], 0)

    def test_missing_executables_and_failed_fixtures_still_fail(self):
        code, summary, output = self.run_suite('''
add_test(missing "./missing-test-executable")
add_test(fixture_failed "/usr/bin/false")
set_tests_properties(fixture_failed PROPERTIES FIXTURES_SETUP "fixture")
add_test(fixture_blocked "/usr/bin/true")
set_tests_properties(fixture_blocked PROPERTIES FIXTURES_REQUIRED "fixture")
''')
        self.assertEqual(code, 1, output)
        self.assertFalse(summary["ok"])
        statuses = {test["name"]: test["status"] for test in summary["tests"]}
        self.assertEqual(statuses, {"missing": "not_run", "fixture_failed": "fail", "fixture_blocked": "not_run"})

    def test_ctest_error_without_test_results_still_fails(self):
        code, summary, output = self.run_suite('include("./missing-fixture.cmake")\n')
        self.assertEqual(code, 1, output)
        self.assertFalse(summary["ok"])
        self.assertNotEqual(summary["ctest_dirs"][0]["rc"], 0)
        self.assertEqual(summary["tests"], [])


if __name__ == "__main__":
    unittest.main()
