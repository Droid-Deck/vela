"""Domain E unit tests covering all Wave 1 & Wave 2 plugin fixes:
- VELA-2WACV2: SR -> FSR 4 -> OFF zero orphaned VELA_NPUSR tokens in Steam launch options
- Anti-Cheat & Vela-Off zero-injection guard (vela_launch, npu_extra, main)
- sgsr3: smart Dxgi=false on native FSR 3.1/XeSS, CheckForUpdate=false, no OPTI_SGSR3_STUDENT=1,
  wrapped %command% no-loop, exFAT cross-FS move / overlay fallback, VKD3D_FEATURE_LEVEL=12_2 warning
- npu_updater: Content-Length truncation & SHA256 rejection, LC_ALL=C, disk-backed .stage,
  npu-install.log preservation on failure, non-blocking check_npu_update
- report: ignoring iscriptevaluator.exe / Install=1 & refreshing run_starts.json, folding npu-install.log
  into npu_layer.log (strict RELAY_ALLOWED_FILES), legacy npu layer_log fallback, meminfo in versions.json,
  send() transient TLS/URLError retries, detailed main._run failure logging
- Mid-game overhead: gpufloor zero sleep when opt_in=False, cached /proc/net/unix reads,
  skipping IDLE_FULL_EVERY closed-game walks while another game runs
"""
import asyncio
import errno
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
import urllib.error
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.join(ROOT, "py_modules") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "py_modules"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Ensure decky stub exists before importing main
if "decky" not in sys.modules:
    _decky = types.ModuleType("decky")
    _decky.logger = types.SimpleNamespace(info=lambda *a: None, error=lambda *a: None, exception=lambda *a: None)
    _decky.DECKY_USER_HOME = tempfile.gettempdir()
    _decky.DECKY_PLUGIN_SETTINGS_DIR = tempfile.gettempdir()

    async def _noop_emit(*a):
        return None

    _decky.emit = _noop_emit
    sys.modules["decky"] = _decky

import gameutil  # noqa: E402
import gpufloor  # noqa: E402
import launchopts  # noqa: E402
import live  # noqa: E402
import main  # noqa: E402
import npu  # noqa: E402
import npu_extra  # noqa: E402
import npu_updater  # noqa: E402
import report  # noqa: E402
import sgsr3  # noqa: E402
import vela_launch  # noqa: E402


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


class _DummyResp(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(data)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestOrphanedNpuSrFix(unittest.TestCase):
    """Task 1: VELA-2WACV2 SR -> FSR 4 -> OFF leaves zero orphaned VELA_NPUSR tokens."""

    def _make_plugin(self, tmp, new_mode="launcher"):
        home = os.path.join(tmp, "home")
        settings = os.path.join(tmp, "settings")
        assets = os.path.join(tmp, "assets")
        s3_assets = os.path.join(assets, "sgsr3")
        npu_assets = os.path.join(assets, "npu")
        for f in ("OptiScaler.dll", "OptiPatcher.asi", "amd_fidelityfx_upscaler_vk.dll", "amd_fidelityfx_dx12.dll"):
            _write(os.path.join(s3_assets, f), b"asset-" + f.encode())
        shutil.copy(os.path.join(ROOT, "assets", "sgsr3", "OptiScaler.ini"), s3_assets)
        _write(os.path.join(s3_assets, "VERSION.json"), json.dumps({"dll": "test-1", "fsr3_live": True}))
        for lib, man, lname in (
            (npu.LIB, npu.MANIFEST, npu.LAYER_NAME),
            (npu_extra.SR_LIB, npu_extra.SR_MANIFEST, npu_extra.SR_LAYER),
            (npu_extra.FG_LIB, npu_extra.FG_MANIFEST, npu_extra.FG_LAYER),
        ):
            _write(os.path.join(npu_assets, lib), b"\x7fELF")
            _write(os.path.join(npu_assets, man), json.dumps({"file_format_version": "1.2.0", "layer": {"name": lname}}))
        gdir = os.path.join(tmp, "graphs")
        for g in npu.FULL_GRAPHS + npu_extra.SR_GRAPHS + npu_extra.FG_GRAPHS:
            _write(os.path.join(gdir, g), b"QNN")

        # Fake Steam library with a DX12 DLSS+FSR3.1 game (Death Stranding-like)
        steam = os.path.join(home, ".local/share/Steam")
        _write(os.path.join(steam, "steamapps/libraryfolders.vdf"),
               '"libraryfolders" { "0" { "path" "%s" } }' % steam.replace("\\", "/"))
        _write(os.path.join(steam, "steamapps/appmanifest_1850570.acf"),
               '"AppState" { "appid" "1850570" "name" "Death Stranding" "installdir" "DS" }')
        groot = os.path.join(steam, "steamapps/common/DS")
        _write(os.path.join(groot, "ds.exe"), b"MZ" + b"\x00" * (2 << 20))
        _write(os.path.join(groot, "nvngx_dlss.dll"), b"dlss")
        _write(os.path.join(groot, "amd_fidelityfx_dx12.dll"), b"fsr31")

        P = main.Plugin()
        P.dev = {"soc": "SM8550", "gpu": "Adreno 740"}
        P.chip = {"npu": True, "fsr4": True, "fsr4fast": True, "anf": False, "note": ""}
        P.s3 = sgsr3.Sgsr3(s3_assets, home, settings, log=lambda *a: None)
        P.s3.new_mode = new_mode
        P.s3.probe = lambda *a: (True, "")
        P.live = live.Live(settings, log=lambda *a: None)
        P.live.dir = os.path.join(tmp, "live_tmp")
        P.npu = npu.Npu(npu_assets, home, settings, log=lambda *a: None,
                        proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir, chip=P.chip)
        P.npu_extra = npu_extra.NpuExtra(npu_assets, home, settings, log=lambda *a: None,
                                         proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir,
                                         chip=P.chip, live_dir=os.path.join(tmp, "live_tmp"),
                                         proc_root=os.path.join(tmp, "proc"))
        P.up = types.SimpleNamespace(cfg={"sgsr3": []}, set_sgsr3=lambda *a: None)
        P.ag = types.SimpleNamespace(status=lambda *a, **k: {"installed": False, "available": False},
                                     has_pending=lambda: False, reconcile=lambda *a: None)
        P.lat = types.SimpleNamespace(wanted=lambda *a: {"on": False, "fps": "off"},
                                      status=lambda *a, **k: {}, has_pending=lambda: False, reconcile=lambda *a: None)
        P.cfg = types.SimpleNamespace(status=lambda *a: {}, enable=lambda *a: None, disable=lambda *a: None,
                                      ensure=lambda *a: None, has_pending=lambda: False, reconcile=lambda *a: None)
        P.floor = gpufloor.GpuFloor(settings, log=lambda *a: None, devfreq_glob=os.path.join(tmp, "no_gpu", "*"))
        P.cpu = types.SimpleNamespace(data={"applied": None, "games": {}}, reconcile=lambda *a: None,
                                      status=lambda *a: {})
        P.check = types.SimpleNamespace(check=lambda *a, **k: {"kind": "fsr4", "reason": None, "vulkan": False})
        return P

    def test_sr_to_fsr4_to_off_overlay_launcher_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            P = self._make_plugin(tmp, new_mode="launcher")
            user_orig = "MANGOHUD=1 %command% -novid"
            with mock.patch.object(gameutil, "running_appids", return_value=set()):
                # 1. Enable Universal NPU SR (CuNNy)
                r_sr = P._apply_npu_extra("1850570", user_orig, sr="cunny")
                lo_sr = r_sr["launch_options"]
                self.assertIn("VELA_NPUSR=1", lo_sr)
                self.assertIn("ENABLE_GAMESCOPE_WSI=1", lo_sr)
                self.assertIn("GAMESCOPE_WSI_FORCE_BYPASS=1", lo_sr)
                self.assertIn("VELA_NPUSR_MODEL=cunny", lo_sr)

                # 2. Switch directly from CuNNy to FSR 4 (overlay launcher mode!)
                r_fsr4 = P._apply_model("1850570", "fsr4", lo_sr, "Default")
                lo_fsr4 = r_fsr4["launch_options"]
                self.assertNotIn("VELA_NPUSR=1", lo_fsr4)
                self.assertNotIn("VELA_NPUSR_MODEL", lo_fsr4)
                self.assertNotIn("ENABLE_GAMESCOPE_WSI=1", lo_fsr4)
                self.assertNotIn("GAMESCOPE_WSI_FORCE_BYPASS=1", lo_fsr4)
                self.assertIn("MANGOHUD=1", lo_fsr4)
                self.assertIn("-novid", lo_fsr4)
                self.assertIsNone(P.npu_extra.read("1850570"))

                # 3. Turn everything OFF -> exact original player launch options!
                r_off = P._apply_model("1850570", "off", lo_fsr4, None)
                self.assertEqual(r_off["launch_options"], user_orig)

    def test_sr_to_fsr4_to_off_wrapper_mode_and_preexisting_orphan(self):
        with tempfile.TemporaryDirectory() as tmp:
            P = self._make_plugin(tmp, new_mode="wrapper")
            user_orig = "armada-game-launch %command%"
            with mock.patch.object(gameutil, "running_appids", return_value=set()):
                # Pre-existing orphaned VELA_NPUSR tokens (from older buggy build where npu_extra/<id>.json was deleted)
                orphan_lo = (
                    "ENABLE_GAMESCOPE_WSI=1 GAMESCOPE_WSI_FORCE_BYPASS=1 "
                    "VELA_NPUSR=1 VELA_NPUSR_MODEL=cunny VELA_NPUSR_RES=game "
                    "VELA_NPUSR_SHARP=2 " + user_orig
                )
                self.assertIsNone(P.npu_extra.read("1850570"))
                r_fsr4 = P._apply_model("1850570", "fsr4", orphan_lo, "Default")
                self.assertEqual(r_fsr4["launch_options"], user_orig)
                r_off = P._apply_model("1850570", "off", r_fsr4["launch_options"], None)
                self.assertEqual(r_off["launch_options"], user_orig)


class TestAntiCheatAndVelaOffGuard(unittest.TestCase):
    """Task 2: Zero-footprint gating for Vela-Off & Anti-Cheat games + sgsr3 smart Dxgi / CheckForUpdate / SD move."""

    def test_vela_launch_zero_footprint_when_off_or_anticheat(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = os.path.join(tmp, "home")
            kits = os.path.join(tmp, "settings", "kits")
            os.makedirs(kits)
            # Install FG manifest so standby would trigger if ungated
            fg_man = os.path.join(home, vela_launch.NPUFG_MANIFEST)
            _write(fg_man, "{}")

            # 1. Vela completely OFF (no kit, no npu_extra, no VELA_* env) -> ZERO injection
            env_off = {"HOME": home, "SteamAppId": "999111"}
            out_off = vela_launch.inject_npufg_standby(env_off, home=home, kits=kits)
            self.assertNotIn("VELA_NPUFG", out_off)
            self.assertEqual(out_off, env_off)

            # 2. Anti-cheat markers (EAC, BattlEye, BEService, Vanguard) -> ZERO injection even with vela_active=True
            for ac_args in (
                ["/path/start_protected_game.exe"],
                ["/path/EasyAntiCheat/launcher.exe"],
                ["/path/BEService.exe"],
                ["/path/BattlEye/BELauncher.exe"],
                ["/path/vanguard_tray.exe"],
            ):
                out_ac = vela_launch.inject_npufg_standby(
                    {"HOME": home, "SteamAppId": "888222", "VELA_NPU": "1"},
                    home=home, kits=kits, args=ac_args, vela_active=True,
                )
                self.assertNotIn("VELA_NPUFG", out_ac, ac_args)

            # 3. vela_launch.plan() refuses kit if anti-cheat folder exists in game_dir
            gdir = os.path.join(tmp, "ac_game")
            layer = os.path.join(kits, "888222", "files")
            _write(os.path.join(gdir, "Game.exe"), b"MZ")
            _write(os.path.join(gdir, "EasyAntiCheat", "eac.dll"), b"ac")
            _write(os.path.join(layer, "dxgi.dll"), b"dll")
            _write(os.path.join(kits, "888222", "launch.json"), json.dumps({
                "on": True, "game_dir": gdir, "layer": layer,
                "work_dir": os.path.join(tmp, "work"), "files": ["dxgi.dll"],
                "options": 'WINEDLLOVERRIDES="dxgi=n,b" OPTI_SGSR3_STUDENT=1 %command%',
            }))
            with self.assertRaises(RuntimeError) as cm:
                vela_launch.plan(["/game"], {"SteamAppId": "888222"}, kits=kits,
                                 run=lambda *a, **k: types.SimpleNamespace(returncode=0, stderr=b""))
            self.assertIn("anti-cheat", str(cm.exception).lower())

            # 4. Non-AC game kit strips dead OPTI_SGSR3_STUDENT=1 at plan() time
            gdir_ok = os.path.join(tmp, "ok_game")
            layer_ok = os.path.join(kits, "888223", "files")
            _write(os.path.join(gdir_ok, "Game.exe"), b"MZ")
            _write(os.path.join(layer_ok, "dxgi.dll"), b"dll")
            _write(os.path.join(kits, "888223", "launch.json"), json.dumps({
                "on": True, "game_dir": gdir_ok, "layer": layer_ok,
                "work_dir": os.path.join(tmp, "work2"), "files": ["dxgi.dll"],
                "options": 'WINEDLLOVERRIDES="dxgi=n,b" OPTI_SGSR3_STUDENT=1 %command%',
            }))
            _, penv = vela_launch.plan(["/game"], {"SteamAppId": "888223"}, kits=kits,
                                       run=lambda *a, **k: types.SimpleNamespace(returncode=0, stderr=b""))
            self.assertNotIn("OPTI_SGSR3_STUDENT", penv)

    def test_sgsr3_smart_dxgi_checkforupdate_warnings_and_exfat(self):
        with open(os.path.join(ROOT, "assets", "sgsr3", "OptiScaler.ini"), encoding="utf-8", newline="") as f:
            tpl = f.read()

        # Smart Dxgi=false when native FSR 3.1 or XeSS inputs exist; Dxgi=true for DLSS-only; CheckForUpdate=false always
        ini_fsr31 = sgsr3.make_ini(tpl, {"inputs": ["FSR 3.1", "DLSS"]})
        self.assertEqual(sgsr3.ini_get(ini_fsr31, "Spoofing", "Dxgi"), "false")
        self.assertEqual(sgsr3.ini_get(ini_fsr31, "Hotfix", "CheckForUpdate"), "false")
        self.assertEqual(len(ini_fsr31.splitlines()), len(tpl.splitlines()))

        ini_xess = sgsr3.make_ini(tpl, {"inputs": ["XeSS"]})
        self.assertEqual(sgsr3.ini_get(ini_xess, "Spoofing", "Dxgi"), "false")
        self.assertEqual(sgsr3.ini_get(ini_xess, "Hotfix", "CheckForUpdate"), "false")

        ini_dlss = sgsr3.make_ini(tpl, {"inputs": ["DLSS"]})
        self.assertEqual(sgsr3.ini_get(ini_dlss, "Spoofing", "Dxgi"), "true")
        self.assertEqual(sgsr3.ini_get(ini_dlss, "Hotfix", "CheckForUpdate"), "false")

        # Profile explicit Dxgi=true (Control 870780) still wins
        ini_ctrl = sgsr3.make_ini(tpl, {"appid": "870780", "inputs": ["FSR 3.1", "DLSS"]})
        self.assertEqual(sgsr3.ini_get(ini_ctrl, "Spoofing", "Dxgi"), "true")

        # VKD3D_FEATURE_LEVEL=12_2 warning on Adreno 740 / SM8550 (VELA-2WACV2)
        w = sgsr3.detect_launch_warnings("VKD3D_FEATURE_LEVEL=12_2 VKD3D_SHADER_MODEL=6_6 %command%",
                                         dev={"soc": "SM8550", "gpu": "Adreno 740"}, appid="1850570")
        self.assertEqual(len(w), 1)
        self.assertEqual(w[0]["id"], "vkd3d_fl12_2_a740")
        self.assertEqual(w[0]["tokens"], ["VKD3D_FEATURE_LEVEL=12_2"])
        # Not warned for Manor Lords (profile requires it) or SM8750
        self.assertEqual(sgsr3.detect_launch_warnings("VKD3D_FEATURE_LEVEL=12_2 %command%",
                                                      dev={"soc": "SM8550"}, appid="1363080"), [])
        self.assertEqual(sgsr3.detect_launch_warnings("VKD3D_FEATURE_LEVEL=12_2 %command%",
                                                      dev={"soc": "SM8750", "gpu": "Adreno 830"}, appid="1850570"), [])

        # _safe_replace handles cross-device EXDEV via copy+unlink
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "a.log")
            dst = os.path.join(tmp, "sub", "b.log")
            _write(src, b"exfat-data")
            real_replace = os.replace
            calls = [0]

            def exdev_once(a, b):
                calls[0] += 1
                if calls[0] == 1:
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                return real_replace(a, b)

            with mock.patch("os.replace", side_effect=exdev_once):
                sgsr3._safe_replace(src, dst)
            self.assertFalse(os.path.exists(src))
            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"exfat-data")

    def test_wrapped_command_no_infinite_migrate_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = os.path.join(tmp, "home")
            settings = os.path.join(tmp, "settings")
            assets = os.path.join(tmp, "assets")
            for f in ("OptiScaler.dll", "OptiPatcher.asi"):
                _write(os.path.join(assets, f), b"x")
            shutil.copy(os.path.join(ROOT, "assets", "sgsr3", "OptiScaler.ini"), assets)
            _write(os.path.join(assets, "VERSION.json"), json.dumps({"dll": "v1"}))
            steam = os.path.join(home, ".local/share/Steam")
            _write(os.path.join(steam, "steamapps/libraryfolders.vdf"),
                   '"libraryfolders" { "0" { "path" "%s" } }' % steam.replace("\\", "/"))
            _write(os.path.join(steam, "steamapps/appmanifest_777.acf"),
                   '"AppState" { "appid" "777" "name" "WrapGame" "installdir" "WrapGame" }')
            gdir = os.path.join(steam, "steamapps/common/WrapGame")
            _write(os.path.join(gdir, "Game.exe"), b"MZ" + b"\x00" * (2 << 20))
            _write(os.path.join(gdir, "nvngx_dlss.dll"), b"dlss")

            s3 = sgsr3.Sgsr3(assets, home, settings, log=lambda *a: None)
            s3.new_mode = "launcher"
            s3.probe = lambda *a: (True, "")
            wrapped = 'eval $( echo "%command%" | sed "s/Launcher/Game/" )'
            mode = s3.setup_mode("777", wrapped)
            self.assertEqual(mode, "copy")
            s3.enable("777", {}, wrapped, mode="copy")
            # migrate_pending must stay False (both with explicit launch_options and without!)
            self.assertFalse(s3.migrate_pending("777", wrapped))
            self.assertFalse(s3.migrate_pending("777"))


class TestNpuUpdaterReliability(unittest.TestCase):
    """Task 3: VELA-6A7FJJ Content-Length rejection, SHA256 verification, LC_ALL=C, disk stage, persistent install log."""

    def test_content_length_truncation_rejected_and_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            truncated = b"#!/bin/sh\necho truncated"
            u = npu_updater.NpuUpdater(
                tmp,
                log=lambda *a: None,
                urlopen=lambda req, **kw: _DummyResp(truncated, headers={"Content-Length": "9999"}),
                helper_path=os.path.join(tmp, "no-helper"),
                stage_dir=os.path.join(tmp, "stage"),
            )
            u._run_worker(pwless=False, password="armada")
            st = u.status()
            self.assertEqual(st["job"]["state"], "error")
            self.assertIn("truncated_download", st["job"]["error"])
            # Log is preserved on failure!
            self.assertTrue(os.path.isfile(u.install_log_path))
            with open(u.install_log_path, encoding="utf-8") as f:
                log_txt = f.read()
            self.assertIn("truncated_download", log_txt)

    def test_verify_download_sha256_and_size(self):
        data = b"tarball-payload-bytes"
        good_sha = hashlib.sha256(data).hexdigest()
        self.assertTrue(npu_updater.verify_download(data, expected_size=len(data), expected_sha256=good_sha))
        with self.assertRaises(ValueError):
            npu_updater.verify_download(data, expected_size=len(data) + 10)
        with self.assertRaises(ValueError):
            npu_updater.verify_download(data, expected_size=len(data), expected_sha256="0" * 64)

    def test_lc_all_c_stage_dir_and_install_log_preserved_on_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = (
                "#!/bin/sh\n"
                f"# {npu_updater.EXPECTED_DOWNLOAD_ORIGIN}v0.18.0/vela-npu-sysext-34.raw\n"
                "echo hello\n"
            ).encode("utf-8")
            captured = {}

            class FakeProc:
                def __init__(self, cmd, **kw):
                    captured["cmd"] = cmd
                    captured["env"] = kw.get("env")
                    self.stdin = io.StringIO()
                    self.stdout = io.StringIO("== 1. our image\nsome fatal installer error line\n")

                def wait(self):
                    return 1

            stage = os.path.join(tmp, "disk-stage")
            u = npu_updater.NpuUpdater(
                tmp,
                log=lambda *a: None,
                urlopen=lambda req, **kw: _DummyResp(script, headers={"Content-Length": str(len(script))}),
                helper_path=os.path.join(tmp, "no-helper"),
                stage_dir=stage,
            )
            with mock.patch("subprocess.Popen", side_effect=FakeProc):
                u._run_worker(pwless=False, password="secret_pw_do_not_log")

            self.assertEqual(captured["env"]["LC_ALL"], "C")
            self.assertEqual(captured["env"]["LANG"], "C")
            self.assertEqual(captured["env"]["TMPDIR"], stage)
            self.assertEqual(captured["env"]["VELA_NPU_STAGE_DIR"], stage)
            self.assertTrue(os.path.dirname(captured["cmd"][-1]) == stage)
            self.assertEqual(u.status()["job"]["state"], "error")
            self.assertEqual(u.status()["job"]["exit_code"], 1)
            with open(u.install_log_path, encoding="utf-8") as f:
                log_txt = f.read()
            self.assertIn("some fatal installer error line", log_txt)
            self.assertNotIn("secret_pw_do_not_log", log_txt)

    def test_nonblocking_check_npu_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = os.path.join(tmp, "ext")
            _write(ext, "X_VELA_NPU_PACKAGE=33\n")
            payload = json.dumps({
                "tag_name": "v0.19.0",
                "assets": [
                    {"name": "vela-npu-sysext-34.raw", "size": 12345},
                    {"name": "install-vela-npu.sh", "size": 1000},
                ],
            }).encode("utf-8")
            u = npu_updater.NpuUpdater(
                tmp, log=lambda *a: None,
                urlopen=lambda req, **kw: _DummyResp(payload, headers={"Content-Length": str(len(payload))}),
                ext_release_path=ext, helper_path=os.path.join(tmp, "no-helper"),
            )
            res1 = u.check_npu_update(ttl=3600)
            self.assertTrue(res1["checking"])
            # Wait briefly for background thread to populate cache
            for _ in range(50):
                res2 = u.check_npu_update(ttl=3600)
                if res2["latest_pkg"] == 34:
                    break
                time.sleep(0.02)
            self.assertEqual(res2["latest_pkg"], 34)
            self.assertTrue(res2["has_update"])
            self.assertFalse(res2["checking"])


class TestReportTelemetryFixes(unittest.TestCase):
    """Task 4: Ignore iscriptevaluator.exe, fold npu-install.log, legacy npu log fallback, meminfo, send() retries."""

    def test_ignore_iscriptevaluator_and_refresh_run_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = os.path.join(tmp, "proc")
            app = "1850570"
            # Pre-launch process with Install=1 and iscriptevaluator.exe
            pre = ["reaper", "SteamLaunch", f"AppId={app}", "Install=1", "--",
                   "/proton", "waitforexitandrun", "Z:/steam/iscriptevaluator.exe", "installscript.vdf"]
            _write(os.path.join(proc, "100", "cmdline"), "\0".join(pre).encode() + b"\0")
            self.assertIsNone(report.launch_command(app, proc))

            clock = [1795000000.0]
            R = report.Reporter(os.path.join(tmp, "settings"), tmp, tmp, log=lambda *a: None,
                                now=lambda: clock[0], proc=proc, sleep=lambda *a: None)
            R.observe([])
            clock[0] += 2
            # First observe sees only pre-launch wrapper
            R.observe([app])
            rs1 = R.run_start(app)
            self.assertIsNotNone(rs1)
            self.assertIsNone(rs1["cmd"])
            self.assertIsNone(rs1["vela"])

            # Real game launch appears alongside/replacing pre-launch
            real = ["reaper", "SteamLaunch", f"AppId={app}", "--",
                    "~/.local/share/vela/bin/vela-launch", "/proton", "waitforexitandrun", "Z:/g/ds.exe"]
            _write(os.path.join(proc, "200", "cmdline"), "\0".join(real).encode() + b"\0")
            clock[0] += 5
            R.observe([app])
            rs2 = R.run_start(app)
            self.assertIn("vela-launch", rs2["cmd"])
            self.assertIn("ds.exe", rs2["cmd"])
            self.assertTrue(rs2["vela"])

    def test_fold_npu_install_log_meminfo_and_legacy_npu_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = os.path.join(tmp, "settings", "Vela")
            old_npu = os.path.join(tmp, "settings", "upscale", "npu")
            plugin = os.path.join(tmp, "plugin")
            _write(os.path.join(plugin, "package.json"), json.dumps({"version": "0.18.1"}))
            _write(os.path.join(settings, "npu-install.log"), "=== Vela NPU install ===\nERROR: failed on step 3\n")
            _write(os.path.join(old_npu, "753640.log"), "Vela NPU layer: loaded v34\n")
            meminfo = os.path.join(tmp, "meminfo")
            _write(meminfo,
                   "MemTotal:        8126464 kB\n"
                   "MemFree:          512000 kB\n"
                   "MemAvailable:    2097152 kB\n"
                   "SwapTotal:       4194304 kB\n"
                   "SwapFree:        3145728 kB\n")

            npu_obj = npu.Npu(os.path.join(tmp, "assets"), tmp, settings, log=lambda *a: None)
            self.assertEqual(npu_obj.layer_log("753640"), os.path.join(old_npu, "753640.log"))

            R = report.Reporter(settings, tmp, plugin, npu=npu_obj, log=lambda *a: None,
                                runner=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=""),
                                proc_meminfo=meminfo, sleep=lambda *a: None)
            pv = R.build("753640", "other", "npu install failed", "%command%", None, "Outer Wilds")
            names = {f["name"] for f in pv["files"]}
            self.assertTrue(names <= report.RELAY_ALLOWED_FILES)
            with zipfile.ZipFile(pv["path"]) as z:
                npu_blob = z.read("npu_layer.log").decode("utf-8")
                self.assertIn("# === npu-install.log ===", npu_blob)
                self.assertIn("ERROR: failed on step 3", npu_blob)
                self.assertIn("Vela NPU layer: loaded v34", npu_blob)
                vers = json.loads(z.read("versions.json"))
                mi = vers["system"]["meminfo"]
                self.assertEqual(mi["MemTotal"], "7936 MB")
                self.assertEqual(mi["MemAvailable"], "2048 MB")
                self.assertEqual(mi["SwapTotal"], "4096 MB")
                self.assertEqual(mi["SwapFree"], "3072 MB")

    def test_send_retries_transient_tls_errors_and_main_logs_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = os.path.join(tmp, "settings")
            plugin = os.path.join(tmp, "plugin")
            _write(os.path.join(plugin, "package.json"), json.dumps({"version": "0.18.1"}))
            attempts = [0]
            sleeps = []

            def flaky_urlopen(req, **kw):
                attempts[0] += 1
                if attempts[0] < 3:
                    raise urllib.error.URLError("EOF occurred in violation of protocol")
                return _DummyResp(json.dumps({"ok": True, "id": "VELA-RETRY1"}).encode("utf-8"))

            R = report.Reporter(settings, tmp, plugin, log=lambda *a: None,
                                runner=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=""),
                                urlopen=flaky_urlopen, sleep=sleeps.append)
            R.set_cfg(relay_url="https://example.invalid/report")
            pv = R.build("12345", "crash", "test", "%command%", None, "TestGame")
            res = R.send(pv["id"])
            self.assertEqual(res["report_id"], "VELA-RETRY1")
            self.assertEqual(attempts[0], 3)
            self.assertEqual(sleeps, [1.5, 3.0])

            # Verify main._run logs exact exception string
            logged = []
            P = main.Plugin()
            old_exc = main.decky.logger.exception
            main.decky.logger.exception = logged.append
            try:
                def send():
                    raise RuntimeError("network:TLS handshake reset")
                ans = asyncio.run(P._run(send, lock=False))
                self.assertFalse(ans["ok"])
                self.assertTrue(any("network:TLS handshake reset" in m for m in logged), logged)
            finally:
                main.decky.logger.exception = old_exc


class TestMidGameOverheadElimination(unittest.TestCase):
    """Task 5: Zero sleep on gpufloor when opt_in=False, cached /proc/net/unix, no mid-game full walks."""

    def test_gpufloor_zero_sleep_when_opt_in_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = os.path.join(tmp, "devfreq", "3d00000.gpu")
            _write(os.path.join(node, "available_frequencies"), "220000000 680000000\n")
            _write(os.path.join(node, "min_freq"), "220000000\n")
            _write(os.path.join(node, "max_freq"), "680000000\n")
            _write(os.path.join(node, "governor"), "simple_ondemand\n")
            slept = []
            fl = gpufloor.GpuFloor(os.path.join(tmp, "s"), log=lambda *a: None,
                                   devfreq_glob=os.path.join(tmp, "devfreq", "*.gpu"),
                                   sleep=slept.append)
            self.assertFalse(fl.data["opt_in"])
            fl.reconcile({"12345"})
            fl.reconcile(set())
            self.assertEqual(slept, [], "gpufloor must not sleep when opt_in=False")

    def test_unix_socket_cache_eliminates_repeated_proc_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "proc_net_unix")
            _write(p, "Num RefCount Protocol Flags Type St Inode Path\n"
                      "0000: 00000002 0 0 1 1 123 @fsr4npud_cunny_m2x_540_d2s2\n")
            npu._UNIX_SOCKETS_CACHE.pop(p, None)
            reads = [0]
            real_open = open

            def counting_open(path, *a, **k):
                if path == p:
                    reads[0] += 1
                return real_open(path, *a, **k)

            with mock.patch("builtins.open", side_effect=counting_open):
                for _ in range(50):
                    self.assertTrue(npu.socket_listening(p, "fsr4npud_cunny_m2x_540_d2s2"))
                    self.assertFalse(npu.socket_listening(p, "fsr4npud_missing"))
            self.assertEqual(reads[0], 1, f"expected 1 read of proc_net_unix, got {reads[0]}")


if __name__ == "__main__":
    unittest.main()
