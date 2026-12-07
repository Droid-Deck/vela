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

    def test_rootless_detection_and_installed_info(self):
        with tempfile.TemporaryDirectory() as td:
            cdsp = os.path.join(td, "fastrpc-cdsp")
            dropin = os.path.join(td, "armada-fastrpc.conf")
            shell = os.path.join(td, "fastrpc_shell_unsigned_3")
            self.assertFalse(npu_updater.rootless_os_ready(cdsp, (dropin,), (shell,)))
            open(cdsp, "w").close()
            open(dropin, "w").close()
            open(shell, "w").close()
            self.assertTrue(npu_updater.rootless_os_ready(cdsp, (dropin,), (shell,), check_rw=lambda _: True))
            self.assertFalse(npu_updater.rootless_os_ready(cdsp, (dropin,), (shell,), check_rw=lambda _: False))
            # Armada 20261206+ real drop-in & hexagon-dsp YAML paths must be recognized
            self.assertIn("/usr/lib/systemd/system/cdsprpcd.service.d/10-armada.conf", npu_updater.OS_DROPIN_PATHS)
            self.assertIn("/usr/lib/udev/rules.d/61-armada-fastrpc.rules", npu_updater.OS_DROPIN_PATHS)
            self.assertIn("/usr/share/hexagon-dsp/conf.d/armada.yaml", npu_updater.OS_DSP_SHELL_PATHS)

            ext_raw = os.path.join(td, "armada-vela-npu.raw")
            ext_rel = os.path.join(td, "ext-rel")
            self.assertFalse(npu_updater.can_migrate_from_sysext(ext_raw, ext_rel, rootless=True))
            open(ext_raw, "w").close()
            self.assertTrue(npu_updater.can_migrate_from_sysext(ext_raw, ext_rel, rootless=True))
            self.assertFalse(npu_updater.can_migrate_from_sysext(ext_raw, ext_rel, rootless=False))

            # installed_npu_info: user mode vs sysext precedence
            home = os.path.join(td, "home")
            u_rel = os.path.join(npu_updater.user_npu_dir(home), npu_updater.USER_RELEASE_NAME)
            os.makedirs(os.path.dirname(u_rel), exist_ok=True)
            open(u_rel, "w").write("X_VELA_NPU_PACKAGE=35\n")
            self.assertEqual(npu_updater.installed_npu_info(home, ext_release_path=ext_rel), {"pkg": 35, "mode": "user"})
            open(ext_rel, "w").write("X_VELA_NPU_PACKAGE=34\n")
            self.assertEqual(npu_updater.installed_npu_info(home, ext_release_path=ext_rel), {"pkg": 34, "mode": "sysext"})

    def test_parse_release_npu_user_archive_and_tar_traversal_guard(self):
        base = npu_updater.EXPECTED_DOWNLOAD_ORIGIN + "v0.20.0/"
        ans = {
            "tag_name": "v0.20.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {"name": "vela-npu-sysext-35.raw", "size": 150000000, "browser_download_url": base + "vela-npu-sysext-35.raw"},
                {"name": "install-vela-npu.sh", "size": 14000, "browser_download_url": base + "install-vela-npu.sh"},
                {"name": "vela-npu-user-35.tar.zst", "size": 95000000, "browser_download_url": base + "vela-npu-user-35.tar.zst"},
                {"name": "vela-npu-user-35.tar.zst.sha256", "size": 90, "browser_download_url": base + "vela-npu-user-35.tar.zst.sha256"},
            ],
        }
        info = npu_updater.parse_release_npu(ans)
        self.assertEqual(info["pkg"], 35)
        self.assertEqual(info["user_pkg"], 35)
        self.assertEqual(info["user_url"], base + "vela-npu-user-35.tar.zst")
        self.assertEqual(info["user_sha256_url"], base + "vela-npu-user-35.tar.zst.sha256")
        self.assertEqual(info["user_size"], 95000000)

        # Path traversal guard rejects '..' and leading '/'
        self.assertTrue(npu_updater._validate_tar_members(["bin/fsr4npud", "graphs/nf4_k1h.bin"]))
        for bad in (["../evil"], ["bin/../../etc/passwd"], ["/etc/shadow"], ["\\windows\\sys"], []):
            with self.assertRaises(ValueError):
                npu_updater._validate_tar_members(bad)

    def test_rootless_user_worker_install_and_uninstall(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            user_dir = npu_updater.user_npu_dir(home)
            unit_file = npu_updater.user_service_path(home)
            base = npu_updater.EXPECTED_DOWNLOAD_ORIGIN + "v0.20.0/"
            archive_bytes = b"fake-zstd-tar-bytes"
            archive_sha = hashlib.sha256(archive_bytes).hexdigest()
            rel_json = json.dumps({
                "tag_name": "v0.20.0",
                "assets": [
                    {"name": "vela-npu-user-35.tar.zst", "size": len(archive_bytes), "browser_download_url": base + "vela-npu-user-35.tar.zst"},
                    {"name": "vela-npu-user-35.tar.zst.sha256", "size": 96, "browser_download_url": base + "vela-npu-user-35.tar.zst.sha256"},
                ],
            }).encode("utf-8")
            routes = {
                npu_updater.RELEASES_LATEST: rel_json,
                base + "vela-npu-user-35.tar.zst": archive_bytes,
                base + "vela-npu-user-35.tar.zst.sha256": f"{archive_sha}  vela-npu-user-35.tar.zst\n".encode("utf-8"),
            }

            class FakeResp(io.BytesIO):
                def __init__(self, data):
                    super().__init__(data)
                    self.headers = {"Content-Length": str(len(data))}
                def __enter__(self): return self
                def __exit__(self, *a): pass

            cmds = []
            def fake_run(cmd, **kw):
                cmds.append(cmd)
                r = mock.Mock(returncode=0, stdout="", stderr="")
                if cmd[:3] == ["tar", "--zstd", "-tf"]:
                    r.stdout = "bin/fsr4npud\nbin/fsr4npu-check\ngraphs/nf4_k1h.bin\nrelease.env\n"
                elif cmd[:2] == ["tar", "--zstd"] and "-xf" in cmd:
                    dst = cmd[cmd.index("-C") + 1]
                    os.makedirs(os.path.join(dst, "bin"), exist_ok=True)
                    os.makedirs(os.path.join(dst, "graphs"), exist_ok=True)
                    os.makedirs(os.path.join(dst, "lib"), exist_ok=True)
                    open(os.path.join(dst, "bin", "fsr4npud"), "wb").write(b"ELF")
                    open(os.path.join(dst, "bin", "fsr4npu-check"), "wb").write(b"ELF")
                    open(os.path.join(dst, "graphs", "nf4_k1h.bin"), "wb").write(b"G")
                    open(os.path.join(dst, "release.env"), "w").write("X_VELA_NPU_PACKAGE=35\n")
                return r

            u = npu_updater.NpuUpdater(
                os.path.join(td, "settings"),
                log=lambda *_: None,
                urlopen=lambda req, **kw: FakeResp(routes[req.full_url]),
                ext_release_path=os.path.join(td, "no-ext"),
                ext_raw_path=os.path.join(td, "no-raw"),
                helper_path=os.path.join(td, "no-helper"),
                stage_dir=os.path.join(td, "stage"),
                home=home,
                rootless_check=lambda: True,
                run_cmd=fake_run,
            )
            st0 = u.status(refresh_remote=True)
            self.assertTrue(st0["rootless_ready"])
            self.assertTrue(st0["passwordless"])
            self.assertIsNone(st0["install_mode"])
            self.assertEqual(st0["latest_pkg"], 35)

            u._run_user_worker()
            st1 = u.status()
            self.assertEqual(st1["job"]["state"], "ok", st1["job"])
            self.assertEqual(st1["install_mode"], "user")
            self.assertEqual(st1["installed_pkg"], 35)
            self.assertTrue(os.path.isfile(unit_file))
            unit_txt = open(unit_file, encoding="utf-8").read()
            self.assertIn("ConditionPathExists=!", unit_txt)
            self.assertIn("RuntimeDirectory=vela-npu", unit_txt)
            self.assertIn("--auto-chip-dir", unit_txt)
            self.assertIn("CPUAffinity=4 5", unit_txt)
            self.assertTrue(any(c == ["systemctl", "--user", "daemon-reload"] for c in cmds))
            self.assertTrue(any(c == ["systemctl", "--user", "enable", "--now", "vela-npu.service"] for c in cmds))
            self.assertTrue(any(c[0].endswith("fsr4npu-check") for c in cmds))

            # Uninstall blocks when game running, succeeds when idle
            self.assertEqual(u.uninstall_user(game_running=True), {"ok": False, "error": "game_running"})
            res_un = u.uninstall_user(game_running=False)
            self.assertTrue(res_un["ok"] and res_un["uninstalled"])
            self.assertFalse(os.path.exists(unit_file))
            self.assertFalse(os.path.exists(user_dir))
            self.assertIsNone(u.status()["install_mode"])


if __name__ == "__main__":
    unittest.main()
