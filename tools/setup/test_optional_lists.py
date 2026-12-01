"""Exercise setup's optional recipe handling without game files or the Metal toolchain."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PORT = Path(__file__).resolve().parents[2]
FIXTURE_FILES = (
    "tools/setup.sh",
    "d3d12_metal/cache/tools/catalog_merge.py",
    "d3d12_metal/tools/default_overlays.txt",
    "d3d12_metal/tools/rehash_world.py",
    "shaderc_msl/tools/overlay_names.py",
    "shaderc_msl/tools/shaderc_msl.py",
    "shaderc_msl/tools/spv.py",
)


class OptionalListsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.port = Path(directory.name)
        for name in FIXTURE_FILES:
            dest = self.port / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PORT / name, dest)
        self.package = self.port / "fixture package"
        self.exe = self.package / "fixture.exe"
        self.package.mkdir()
        self.exe.touch()
        self.lists = self.port / "lists"
        self.lists.mkdir()
        self.config = self.port / "build/setup/config.sh"
        self.shader_manifest("build/shaderc_msl/runs/main/manifest.tsv")

    def shader_manifest(self, name):
        path = self.port / name
        path.parent.mkdir(parents=True, exist_ok=True)
        root = os.path.relpath(self.port / "build/shaderc_msl", path.parent)
        path.write_text(f"# shaderc_msl manifest v3 root={root}\nsynthetic-shader\tfixture\n")

    def scanned_overlays(self):
        self.shader_manifest("build/mcc-x86_64/overlay.tsv")
        self.shader_manifest("build/d3d12_metal-msl-overrides/manifest.tsv")

    def run_setup(self, *args):
        return subprocess.run(
            ["/bin/bash", "tools/setup.sh",
             "--package", str(self.package), "--exe", str(self.exe), *args],
            cwd=self.port,
            env={"PATH": os.defpath, "PYTHON": sys.executable, "SETUP_NICE": "0"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )

    def test_config_is_written_without_recipe_lists(self):
        self.scanned_overlays()
        result = self.run_setup("--only", "ov-mspeed,catalog,tier,defaults-check,config")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("skipped: no mspeed.names", result.stdout)
        self.assertRegex(result.stdout, r"absent\s+tier\s+build/pc7/arch-world")
        self.assertTrue(self.config.is_file())

    def test_catalog_accepts_a_base_store_without_overlays(self):
        result = self.run_setup("--only", "catalog")
        self.assertEqual(result.returncode, 0, result.stdout)
        catalog = self.port / "build/pc7/catalog-setup.tsv"
        self.assertIn("synthetic-shader\tfixture", catalog.read_text())

    def test_setup_still_requires_overlays_built_by_scanning(self):
        result = self.run_setup("--only", "defaults-check,config")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertRegex(result.stdout, r"MISSING\s+overlay\s+build/mcc-x86_64/overlay\.tsv")
        self.assertRegex(result.stdout, r"absent\s+overlay\s+build/mspeed-x86_64/overlay\.tsv")
        self.assertFalse(self.config.exists())

    def test_partial_lists_require_the_requested_overlay(self):
        self.scanned_overlays()
        (self.lists / "tmem-loopcap.names").write_text("synthetic-shader\n")
        path = "build/tmem-x86_64/overlay.tsv"
        result = self.run_setup("--only", "defaults-check,config", "--lists", str(self.lists))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertRegex(result.stdout, rf"MISSING\s+overlay\s+{path}")
        self.assertFalse(self.config.exists())

        self.shader_manifest(path)
        result = self.run_setup("--only", "defaults-check,config", "--lists", str(self.lists))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertTrue(self.config.is_file())

    def test_requested_world_tier_is_required(self):
        self.scanned_overlays()
        (self.lists / "world-tier.txt").write_text("synthetic-pipeline\n")
        for args in (("--lists", str(self.lists)), ("--tier-from", str(self.lists))):
            with self.subTest(option=args[0]):
                result = self.run_setup("--only", "defaults-check,config", *args)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertRegex(result.stdout, r"MISSING\s+tier\s+build/pc7/arch-world")
                self.assertFalse(self.config.exists())

    def test_uintps_accepts_recipe_lists_without_world_tier(self):
        (self.lists / "uintps.names").write_text("synthetic-shader\n")
        result = self.run_setup("--only", "ov-uintps", "--lists", str(self.lists), "--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("output_variants.py scan ", result.stdout)
        self.assertIn("output_variants.py build ", result.stdout)

    def test_resume_builds_newly_requested_overlay_and_world_tier(self):
        self.scanned_overlays()
        first = self.run_setup("--only", "ov-rectvs,catalog,tier,defaults-check,config")
        self.assertEqual(first.returncode, 0, first.stdout)
        done = self.port / "build/setup/done"
        for stage in ("ov-mcc", "ov-overrides"):
            (done / stage).touch()

        (self.lists / "rectvs.names").write_text("synthetic-rect\n")
        (self.lists / "world-tier.txt").write_text("synthetic-pipeline\n")
        (self.port / "d3d12_metal/tools/rect_vs.py").write_text('''
from pathlib import Path
import sys
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "manifest.tsv").write_text("# shaderc_msl manifest v3 root=../../shaderc_msl\\nsynthetic-rect\\tfixture\\n")
''')
        prepare = self.port / "build/setup-cache-x86_64/prepare_shaders"
        prepare.parent.mkdir()
        prepare.write_text('#!/bin/sh\ngrep -q synthetic-rect "$4"\n')
        prepare.chmod(0o755)

        options = ("--from", "ov-rectvs", "--lists", str(self.lists))
        resumed = self.run_setup(*options)
        self.assertEqual(resumed.returncode, 0, resumed.stdout)
        catalog = self.port / "build/pc7/catalog-setup.tsv"
        self.assertIn("synthetic-rect\tfixture", catalog.read_text())
        tier = self.port / "build/pc7/arch-world/pcache-tier.txt"
        self.assertEqual(tier.read_text(), "synthetic-pipeline\n")

        repeated = self.run_setup(*options)
        self.assertEqual(repeated.returncode, 0, repeated.stdout)
        self.assertRegex(repeated.stdout, r"(?m)^\[ov-rectvs\] done .*; skipped$")


if __name__ == "__main__":
    unittest.main()
