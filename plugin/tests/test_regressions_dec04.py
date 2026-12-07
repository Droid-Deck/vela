#!/usr/bin/env python3
"""Regression tests for Dec 4 user reports:
  - VELA-TMB6RE: vela-launch must not append -dx12 when player already passes -dx11 / -vulkan
  - VELA-S5T57T: npu_extra sr_ready/fg_ready must be False when vela-npu.service is not running
  - VELA-S5T57T: report.npu_daemon_lines falls back to boot journal when run window is empty
"""
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_modules"))
import npu_extra  # noqa: E402
import report  # noqa: E402
import sgsr3  # noqa: E402
import vela_launch  # noqa: E402


def _ok_run(*_a, **_kw):
    return types.SimpleNamespace(returncode=0, stderr=b"")


def test_vela_launch_respects_player_api_flag():
    with tempfile.TemporaryDirectory() as tmp:
        game = os.path.join(tmp, "game")
        kits = os.path.join(tmp, "kits")
        layer = os.path.join(kits, "1582650", "files")
        work = os.path.join(tmp, "work")
        os.makedirs(game)
        os.makedirs(layer)
        with open(os.path.join(layer, "dxgi.dll"), "wb") as f:
            f.write(b"MZ")
        with open(os.path.join(kits, "1582650", "launch.json"), "w", encoding="utf-8") as f:
            json.dump({
                "on": True,
                "game_dir": game,
                "layer": layer,
                "work_dir": work,
                "files": ["dxgi.dll"],
                "options": 'WINEDLLOVERRIDES="dxgi=n,b" %command% -dx12',
            }, f)

        env = {"STEAM_COMPAT_APP_ID": "1582650"}
        # 1) Player passes -dx11 -> -dx12 must NOT be appended (fixes Caravan Sandwitch UE5 crash)
        argv1, _ = vela_launch.plan(["/bin/game", "-PCStore=Steam", "-dx11"], env, kits=kits, run=_ok_run)
        assert "-dx11" in argv1 and "-dx12" not in argv1, argv1

        # 2) Player passes -vulkan -> -dx12 must NOT be appended
        argv2, _ = vela_launch.plan(["/bin/game", "-vulkan"], env, kits=kits, run=_ok_run)
        assert "-vulkan" in argv2 and "-dx12" not in argv2, argv2

        # 3) Player passes no API flag -> -dx12 IS appended as usual
        argv3, _ = vela_launch.plan(["/bin/game", "-PCStore=Steam"], env, kits=kits, run=_ok_run)
        assert "-dx12" in argv3, argv3


def test_npu_extra_requires_running_service():
    with tempfile.TemporaryDirectory() as tmp:
        assets = os.path.join(tmp, "assets")
        home = os.path.join(tmp, "home")
        settings = os.path.join(tmp, "settings")
        graphs = os.path.join(tmp, "graphs")
        os.makedirs(assets)
        os.makedirs(home)
        os.makedirs(settings)
        os.makedirs(graphs)
        for fn in (npu_extra.SR_LIB, npu_extra.SR_MANIFEST, npu_extra.FG_LIB, npu_extra.FG_MANIFEST):
            open(os.path.join(assets, fn), "wb").close()
        for fn in ("qsr_m2x_540_d2s2.bin", "cunny_m2x_540_d2s2.bin", "mlfi_fused_320_w8a8.bin"):
            open(os.path.join(graphs, fn), "wb").close()
        proc_unix = os.path.join(tmp, "unix")
        open(proc_unix, "w").close()

        # Service failed/stopped -> installed=True, ready=False (so UI shows service error instead of Ready!)
        nx_down = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                     proc_net_unix=proc_unix, graph_dir=graphs,
                                     chip={"npu": True}, service_ok=lambda: False)
        assert nx_down.sr_installed() and nx_down.sr_cunny_installed() and nx_down.fg_installed()
        assert not nx_down.sr_ready() and not nx_down.sr_cunny_ready() and not nx_down.fg_ready()
        models_down = {m["id"]: m["ready"] for m in nx_down.sr_models()}
        assert models_down == {"cunny": False, "qsr": False}, models_down

        # Service running -> ready=True
        nx_up = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                   proc_net_unix=proc_unix, graph_dir=graphs,
                                   chip={"npu": True}, service_ok=lambda: True)
        assert nx_up.sr_ready() and nx_up.sr_cunny_ready() and nx_up.fg_ready()


def test_report_npu_daemon_boot_fallback():
    calls = []

    def fake_cmd(argv):
        calls.append(argv)
        if "-b" in argv:
            return "2026-12-03T09:40:12+08:00 host fsr4npud[123]: FAIL graph set: NONE\n"
        return ""

    rep = object.__new__(report.Reporter)
    rep._cmd = fake_cmd
    lines = rep.npu_daemon_lines(1000, 2000)
    jcalls = [c for c in calls if c[0] == "journalctl"]
    assert len(jcalls) == 2 and any("-b" in c for c in jcalls), calls
    assert any(c[0] == "systemctl" and "show" in c for c in calls), calls
    assert any("FAIL graph set: NONE" in l for l in lines), lines

    # When window HAS lines, should NOT query -b fallback
    calls.clear()
    rep._cmd = lambda argv: "2026-12-03T09:50:00+08:00 host fsr4npud[123]: READY\n" if argv[0] == "journalctl" else ""
    lines2 = rep.npu_daemon_lines(1000, 2000)
    assert len(calls) == 0 and lines2 == ["2026-12-03T09:50:00+08:00 host fsr4npud[123]: READY"], lines2


def test_refresh_static_missing_asset_no_crash():
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "kit")
        os.makedirs(d)
        old_dxgi = os.path.join(d, "dxgi.dll")
        with open(old_dxgi, "wb") as f:
            f.write(b"MZ-old")
        s = object.__new__(sgsr3.Sgsr3)
        s.md5_cache = {}
        s.log = lambda *_: None
        s._write_state = lambda *_: None
        st = {"dxgi_md5": "00000000000000000000000000000000", "updated_at": 10**12, "files": {}}
        kit = {
            "static": {"name": "RE4"},
            "src": {
                "dxgi.dll": os.path.join(tmp, "does_not_exist_dxgi.dll"),
                sgsr3.FSR4VK: os.path.join(tmp, "does_not_exist_vk.dll"),
            },
        }
        # Must NOT raise FileNotFoundError when assets/staticfsr/dxgi.dll is absent
        res = s._refresh_static("2050650", d, st, kit)
        assert res is False


if __name__ == "__main__":
    test_vela_launch_respects_player_api_flag()
    test_npu_extra_requires_running_service()
    test_report_npu_daemon_boot_fallback()
    test_refresh_static_missing_asset_no_crash()
    print("ALL Dec 4 regression tests PASSED!")
