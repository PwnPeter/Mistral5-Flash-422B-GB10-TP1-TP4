"""The vLLM patch series, applied to the pinned files exactly as the image build applies it."""

import re
import sys
import tarfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]
from ml5_spark import launch  # noqa: E402
from patched import ORIGINALS, patch_run, site_packages  # noqa: E402

SERIES = [line for line in (ROOT / "patches/series").read_text().splitlines() if not line.startswith("#")]


class PatchTest(unittest.TestCase):
    def test_series_applies_cleanly(self):
        site, log = patch_run()  # which fails if the command does
        lines = log.splitlines()
        self.assertGreaterEqual(len(lines), len(SERIES))
        for line in lines:
            self.assertRegex(line, r"^patching file '?[^']+'?$")
        extra = "\n".join(line for line in lines if not line.startswith("patching file "))
        self.assertNotRegex(extra, "(?i)fuzz|offset|reject|reversed|ignored")
        self.assertEqual([*site.rglob("*.rej"), *site.rglob("*.orig")], [])

    def test_series_names_every_patch_once(self):
        there = [*(ROOT / "patches").glob("*.patch"), *(ROOT / "third_party/ring-s8/patches").glob("*.patch")]
        self.assertEqual(sorted(SERIES), sorted(str(p.relative_to(ROOT)) for p in there))

    def test_originals_are_the_image_s_vllm(self):
        with tarfile.open(ORIGINALS) as tar:
            self.assertEqual(tar.pax_headers["comment"], "124544149d2b97548cbac09ded95dbe51da9255f")

    def test_patched_files_compile(self):
        site = site_packages()
        names = {n for p in SERIES for n in re.findall(r"^\+\+\+ b/(\S+\.py)", (ROOT / p).read_text(), re.M)}
        self.assertGreater(len(names), 40)
        for name in names:
            compile((site / name).read_text(), name, "exec")

    def test_every_setting_of_the_launcher_is_read(self):
        """A setting nobody reads would silently leave its feature off."""
        code = "".join(p.read_text() for p in (site_packages() / "vllm").rglob("*.py"))
        code += "".join(p.read_text() for p in (site_packages() / "flashinfer/experimental/b12x").rglob("*.py"))
        code += "".join(p.read_text() for p in (ROOT / "ml5_spark").glob("*.py") if p.name != "launch.py")
        code += (ROOT / "entrypoint.sh").read_text()
        args = SimpleNamespace(command="snapshot", model_dir="/m", packs="/packs", port=8000, kv_gib=None, env=[], vllm=[], reference=False)
        settings = set()
        for chosen in ("abdc", "abd", "ab", "a"):
            nodes = launch.load_nodes(chosen)
            settings |= {*launch.rank_command(nodes, nodes[0], args)[1]}
        ours = [name for name in settings if name.startswith(("VLLM_", "ML5_"))]
        self.assertLessEqual({*launch.ENVIRONMENT, "ML5_SNAPSHOT_CREATE", "ML5_EXPERT_GIB", "VLLM_ML5_DEPTH_COST"}, settings)
        self.assertGreater(len(ours), 20)
        self.assertEqual([name for name in ours if name not in code], [])


if __name__ == "__main__":
    unittest.main()
