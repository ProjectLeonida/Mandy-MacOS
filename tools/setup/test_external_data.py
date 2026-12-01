"""Exercise the setup data directory with temporary directories and no game files."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SETUP = Path(__file__).resolve().parents[1] / "setup.sh"


class ExternalSetupDataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        self.port = root / "checkout"
        self.data = root / "external volume"
        self.data.mkdir()
        (self.port / "tools").mkdir(parents=True)
        shutil.copyfile(SETUP, self.port / "tools/setup.sh")
        self.package = root / "package"
        self.package.mkdir()
        self.exe = self.package / "fixture.exe"
        self.exe.touch()

    def run_setup(self, stages, *args):
        return subprocess.run(
            ["/bin/bash", "tools/setup.sh", "--only", stages,
             "--package", str(self.package), "--exe", str(self.exe), *args],
            cwd=self.port,
            env={"PATH": os.defpath, "PYTHON": sys.executable, "SETUP_NICE": "0"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )

    def test_resume_reuses_external_data_before_config_exists(self):
        first = self.run_setup("ov-mspeed", "--data", str(self.data))
        self.assertEqual(first.returncode, 0, first.stdout)
        self.assertEqual((self.port / "build").resolve(), self.data / "build")
        state = self.data / "build/setup"
        self.assertFalse((state / "data").exists())

        dry = self.run_setup("config", "--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stdout)
        self.assertIn(f"data {self.data} (build/", dry.stdout)
        self.assertFalse((state / "config.sh").exists())

        resumed = self.run_setup("config")
        self.assertEqual(resumed.returncode, 0, resumed.stdout)
        self.assertEqual((state / "data").read_text().rstrip("\n"), str(self.data))

    def test_resume_does_not_recreate_an_unavailable_data_root(self):
        first = self.run_setup("ov-mspeed", "--data", str(self.data))
        self.assertEqual(first.returncode, 0, first.stdout)
        self.data.rename(self.data.with_name("disconnected"))

        for args in ((), ("--data", str(self.data))):
            with self.subTest(args=args):
                result = self.run_setup("config", *args)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("build/ points to an unavailable directory", result.stdout)
                self.assertFalse(self.data.exists())


if __name__ == "__main__":
    unittest.main()
