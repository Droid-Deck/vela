"""Unit tests for py_modules/npu_updater.py (in-plugin 1-click NPU package updater)."""
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py_modules"))
import npu_updater  # noqa: E402


class TestNpuUpdater(unittest.TestCase):
    def test_installed_npu_package_parses_extension_release(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "extension-release")
            with open(p, "w", encoding="utf-8") as f:
                f.write("ID=armada\nVERSION_ID=44\nX_VELA_NPU_PACKAGE=31\n")
            self.assertEqual(npu_updater.installed_npu_package(p), 31)
            self.assertIsNone(npu_updater.installed_npu_package(os.path.join(td, "missing")))

    def test_parse_release_npu(self):
        ans = {
            "tag_name": "v0.17.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {"name": "vela-0.17.0.zip", "size": 1234},
                {"name": "vela-npu-sysext-31.raw", "size": 167002112},
                {"name": "install-vela-npu.sh", "size": 14000},
            ],
        }
        info = npu_updater.parse_release_npu(ans)
        self.assertEqual(info, {"pkg": 31, "tag": "v0.17.0", "raw_size": 167002112})
        # Missing installer asset -> None
        ans2 = dict(ans, assets=[{"name": "vela-npu-sysext-31.raw", "size": 167002112}])
        self.assertIsNone(npu_updater.parse_release_npu(ans2))

    def test_status_detects_update_and_blocks_during_game(self):
        with tempfile.TemporaryDirectory() as td:
            ext = os.path.join(td, "ext")
            with open(ext, "w", encoding="utf-8") as f:
                f.write("X_VELA_NPU_PACKAGE=30\n")

            payload = json.dumps({
                "tag_name": "v0.17.0",
                "assets": [
                    {"name": "vela-npu-sysext-31.raw", "size": 167002112},
                    {"name": "install-vela-npu.sh", "size": 14000},
                ],
            }).encode("utf-8")

            class FakeResp(io.BytesIO):
                def __enter__(self): return self
                def __exit__(self, *a): pass

            u = npu_updater.NpuUpdater(
                td, urlopen=lambda req, **kw: FakeResp(payload),
                ext_release_path=ext, helper_path=os.path.join(td, "no-helper"),
            )
            st = u.status(refresh_remote=True)
            self.assertEqual(st["installed_pkg"], 30)
            self.assertEqual(st["latest_pkg"], 31)
            self.assertTrue(st["has_update"])
            self.assertFalse(st["passwordless"])

            self.assertEqual(u.start(game_running=True), {"ok": False, "error": "game_running"})
            self.assertEqual(u.start(password=None, game_running=False), {"ok": False, "need_password": True})

    def test_stage_classification(self):
        self.assertEqual(npu_updater._classify_stage("== 1. our image (vela-npu-sysext-31.raw)"), "downloading")
        self.assertEqual(npu_updater._classify_stage("  sha256 ok"), "verifying")
        self.assertEqual(npu_updater._classify_stage("== 3. stop the Vela NPU daemons, install the two extensions"), "installing")
        self.assertEqual(npu_updater._classify_stage("== 6. check every graph with a fixed input"), "checking")


if __name__ == "__main__":
    unittest.main()
