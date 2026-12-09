"""Comprehensive unit tests for Vela v0.22.0 (Wave 5A):
- Anti-cheat parent-dir false-positive fix, new AC markers/AppIDs, FEX_EXTENDEDVOLATILEMETADATA, copy-mode no_descriptor_heap
- DX11 upscaler detection (XeSS/FSR2 DX11 DLLs & PE markers), CryEngine/Unity IL2CPP, _RX_API_TOKEN, VelaLivePath, armada game-tweaks warning
- target_fps (0/60/90/120/144), npu_power_mode + auto-Eco <25% battery, live Low Latency npuexact=0 preservation, smart fg_quality default
- Actionable Advisor v2 (low_render_res_360p, gpu_try_720p vs 648p, _model_offered guard, action payloads, clear_streak cooldown)
- Atomic rollback in npu_updater (selfcheck_failed / service_start_failed), classify_error, passwordless_ready cache
- Rootless report.py diag-dir reading, dmesg fallback, honest restricted-journal banner, vela_in_run, armada-proton, Anon, 5xx retry, MAX_ZIP priority
- npu.ready() failed unit guard, npu_extra.tokens_lost() recovery, latency WindowsClient, CHANGELOG.md plain-human guardrails.
Run: python -I tests/test_v022_wave5a.py"""
import json
import os
import subprocess
import sys
import tempfile
import types
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "py_modules"))

import advisor  # noqa: E402
import gamecheck  # noqa: E402
import latency  # noqa: E402
import npu  # noqa: E402
import npu_extra  # noqa: E402
import npu_updater  # noqa: E402
import presets  # noqa: E402
import profiles  # noqa: E402
import report  # noqa: E402
import sgsr3  # noqa: E402
import ui_settings  # noqa: E402
import vela_launch  # noqa: E402

fails = []
checks = 0


def check(name, ok):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print("FAIL:", name)


with tempfile.TemporaryDirectory(prefix="v022_") as tmp:
    # ---- 1. Anti-cheat parent-dir false-positive bomb & hardened AC markers ----
    common = os.path.join(tmp, "steamapps", "common")
    dredge = os.path.join(common, "DREDGE")
    os.makedirs(os.path.join(common, "Vanguard"), exist_ok=True)
    os.makedirs(dredge, exist_ok=True)
    check("AC1: steamapps/common/Vanguard does NOT block neighbor DREDGE",
          not vela_launch.is_anticheat(env={"SteamAppId": "1562430"}, game_dir=dredge))

    gg_game = os.path.join(common, "SomeGGGame")
    os.makedirs(gg_game, exist_ok=True)
    open(os.path.join(gg_game, "GameGuard.des"), "wb").close()
    check("AC2: GameGuard.des detected in game dir",
          vela_launch.is_anticheat(env={"SteamAppId": "999999"}, game_dir=gg_game))
    check("AC3: Helldivers 2 (553850) & Call of Duty (1938090) blocked by AppID",
          vela_launch.is_anticheat(env={"SteamAppId": "553850"}, game_dir=dredge)
          and vela_launch.is_anticheat(env={"SteamAppId": "1938090"}, game_dir=dredge)
          and "553850" in sgsr3.ANTICHEAT_APPIDS
          and "2073850" in sgsr3.ANTICHEAT_APPIDS)
    check("AC4: FEX_EXTENDEDVOLATILEMETADATA in vela_launch.APPEND",
          vela_launch.APPEND.get("FEX_EXTENDEDVOLATILEMETADATA") == ":")
    env_copy = {"WINEDLLOVERRIDES": "dxgi=n,b"}
    out_copy = vela_launch.inject_no_descriptor_heap(env_copy)
    check("AC5: copy-mode WINEDLLOVERRIDES detected and inject_no_descriptor_heap sets VKD3D_CONFIG",
          vela_launch._has_vela_proxy_override(env_copy)
          and "no_descriptor_heap" in out_copy.get("VKD3D_CONFIG", ""))

    # ---- 2. DX11 upscalers, CryEngine/Unity, _RX_API_TOKEN, VelaLivePath, armada tweaks ----
    check("DX1: DX11 upscaler DLLs in sgsr3.INPUT_LIBS",
          sgsr3.INPUT_LIBS.get("libxess_dx11.dll") == "XeSS"
          and sgsr3.INPUT_LIBS.get("ffx_fsr2_api_dx11_x64.dll") == "FSR 2"
          and sgsr3.INPUT_LIBS.get("amd_fidelityfx_dx11.dll") == "FSR 3.1")
    check("DX2: DX11 PE markers & CryEngine/IL2CPP in gamecheck",
          gamecheck.INPUT_MARKERS.get(b"xessd3d11createcontext") == "XeSS"
          and gamecheck.INPUT_MARKERS.get(b"ffxfsr2getinterfacedx11") == "FSR 2"
          and "cryrenderd3d12.dll" in gamecheck.ENGINE_DLLS
          and "gameassembly.dll" in gamecheck.ENGINE_DLLS)
    check("DX3: _RX_API_TOKEN matches -vulkan and -opengl",
          bool(sgsr3._RX_API_TOKEN.search("-vulkan"))
          and bool(sgsr3._RX_API_TOKEN.search("-force-vulkan"))
          and bool(sgsr3._RX_API_TOKEN.search("-opengl")))
    check("DX4: VULKAN_UPSCALER['fsr4fast'] == 'sgsr3'",
          sgsr3.VULKAN_UPSCALER["fsr4fast"] == "sgsr3")
    vals = sgsr3.ini_values({"live_model": "fsr4", "vela_live_path": "/tmp/vela-live/12345.ini"})
    check("DX5: VelaLivePath written to OptiScaler.ini",
          vals.get(("Vela", "VelaLivePath")) == "/tmp/vela-live/12345.ini")
    fake_home = os.path.join(tmp, "home")
    tw_dir = os.path.join(fake_home, ".config", "armada")
    os.makedirs(tw_dir, exist_ok=True)
    with open(os.path.join(tw_dir, "game-tweaks.json"), "w", encoding="utf-8") as fh:
        json.dump({"1091500": {"VKD3D_CONFIG": "dxr11", "WINEDLLOVERRIDES": "dxgi=b"}}, fh)
    warns = sgsr3.detect_launch_warnings("%command%", appid="1091500", home=fake_home)
    check("DX6: armada game-tweaks.json conflict warning detected",
          any(w["id"] == "armada_game_tweaks" for w in warns))
    check("DX7: profiles.py machine entries for Caravan SandWitch / Wo Long / SotTR",
          profiles.PROFILES.get("1582650", {}).get("dx12_only") is True
          and profiles.PROFILES.get("1448440", {}).get("ini", {}).get(("Spoofing", "Dxgi")) == "false"
          and profiles.PROFILES.get("750920", {}).get("ini", {}).get(("Spoofing", "Dxgi")) == "false")

    # ---- 3. target_fps, npu_power_mode + auto-Eco, npuexact=0 preservation, smart fg_quality ----
    nx_settings = os.path.join(tmp, "nx_settings")
    nx_live = os.path.join(tmp, "nx_live")
    nx_home = os.path.join(tmp, "nx_home")
    nx_assets = os.path.join(tmp, "nx_assets")
    os.makedirs(os.path.join(nx_assets, "npu"), exist_ok=True)
    open(os.path.join(nx_assets, "npu", npu_extra.FG_LIB), "wb").write(b"\x7fELF")
    open(os.path.join(nx_assets, "npu", npu_extra.FG_MANIFEST), "w", encoding="utf-8").write(
        json.dumps({"layer": {"library_path": npu_extra.FG_LIB}})
    )
    nx = npu_extra.NpuExtra(
        assets_dir=os.path.join(nx_assets, "npu"),
        home=nx_home,
        settings_dir=nx_settings,
        live_dir=nx_live,
        chip={"soc": "SM8750", "arch": "v79"},
    )
    lo = nx.apply("1091500", "%command%", fg=True, fg_mult=2, fg_target_fps=90, npu_upscaler_active=True)
    check("TF1: VELA_NPUFG_TARGET_FPS=90 in launch options", "VELA_NPUFG_TARGET_FPS=90" in lo)
    fg_live_txt = open(os.path.join(nx_live, "npufg-1091500.ini"), encoding="utf-8").read()
    check("TF2: target_fps=90 written to npufg live ini", "target_fps=90" in fg_live_txt)
    check("TF3: SM8750 smart fg_quality defaults to 'quality' even with NPU upscaler active",
          (nx.read("1091500") or {}).get("fg_quality") == "quality")
    check("TF4: tokens_lost detects wiped VELA_NPUFG token",
          nx.tokens_lost("1091500", "%command%") is True
          and nx.tokens_lost("1091500", lo) is False)
    # Mutual exclusion: Base FPS Cap and Target FPS must never be active at the same time (VELA-V5N5CN)
    lo2 = nx.apply("1091500", lo, fg=True, fg_mult=2, fg_cap=40)
    st2 = nx.read("1091500") or {}
    fg_live_2 = open(os.path.join(nx_live, "npufg-1091500.ini"), encoding="utf-8").read()
    check("TF5: setting fg_cap=40 clears fg_target_fps to 0",
          st2.get("fg_cap") == 40 and st2.get("fg_target_fps") == 0
          and "cap=40" in fg_live_2 and "target_fps=0" in fg_live_2
          and "VELA_NPUFG_TARGET_FPS" not in lo2)
    lo3 = nx.apply("1091500", lo2, fg=True, fg_mult=2, fg_target_fps=90)
    st3 = nx.read("1091500") or {}
    fg_live_3 = open(os.path.join(nx_live, "npufg-1091500.ini"), encoding="utf-8").read()
    check("TF6: setting fg_target_fps=90 clears fg_cap to 0",
          st3.get("fg_cap") == 0 and st3.get("fg_target_fps") == 90
          and "cap=0" in fg_live_3 and "target_fps=90" in fg_live_3
          and "VELA_NPUFG_TARGET_FPS=90" in lo3)
    # Legacy state with both non-zero sanitizes fg_cap -> 0 in game_state()
    st_both = dict(st3)
    st_both["fg_cap"] = 45
    st_both["fg_target_fps"] = 90
    nx._write("1091500", st_both)
    gs_san = nx.status("1091500", running=False)
    check("TF7: legacy state with both fg_cap=45 and fg_target_fps=90 sanitizes fg_cap to 0",
          gs_san.get("fg_target_fps") == 90 and gs_san.get("fg_cap") == 0)

    # Low Latency npuexact=0 preserved in live_wanted
    npu_ok = {"service": {"installed": True, "running": True}, "layer_found": True}
    lw0 = presets.live_wanted("fsr4", npu_ok, cur_live={"model": "fsr4", "npuexact": 0})
    lw_fast = presets.live_wanted("fsr4fast", npu_ok, cur_live={"model": "fsr4fast", "npuexact": 0})
    check("LL1: live_wanted preserves npuexact=0 on fsr4 and fsr4fast",
          lw0["npuexact"] == 0 and lw_fast["npuexact"] == 0)

    # NPU Power Mode & Auto-Eco <25% battery
    pw_dir = os.path.join(tmp, "pw_runtime")
    os.makedirs(pw_dir, exist_ok=True)
    orig_xdg = os.environ.get("XDG_RUNTIME_DIR")
    os.environ["XDG_RUNTIME_DIR"] = pw_dir
    try:
        st_ui = ui_settings.Settings(os.path.join(tmp, "ui_st"), log=lambda *_: None)
        st_ui.set_npu_power_mode("eco", auto_eco_battery=True)
        pm_file = os.path.join(pw_dir, "vela-npu", "power_mode")
        check("PM1: set_npu_power_mode writes runtime power_mode='eco'",
              os.path.isfile(pm_file) and open(pm_file).read().strip() == "eco")
        st_ui.set_npu_power_mode("auto", auto_eco_battery=True)
        eff = st_ui.apply_npu_power_mode(battery_pct=18, discharging=True)
        check("PM2: Auto-Eco engages 'eco' when discharging at 18% (<25%)",
              eff == "eco" and open(pm_file).read().strip() == "eco")
        eff2 = st_ui.apply_npu_power_mode(battery_pct=18, discharging=False)
        check("PM3: Auto-Eco stays 'auto' when charging at 18%",
              eff2 == "auto" and open(pm_file).read().strip() == "auto")
    finally:
        if orig_xdg is None:
            os.environ.pop("XDG_RUNTIME_DIR", None)
        else:
            os.environ["XDG_RUNTIME_DIR"] = orig_xdg

    # ---- 4. Actionable Advisor v2 ----
    now_t = [1000.0]

    class _FakeSampler:
        def sample(self, appid, pid=None, gpu_cur_mhz=None, gpu_max_mhz=None):
            return {"gpu_busy": 96.0, "cpu_max_core": 40.0, "gpu_clk_ratio": 0.95, "gpu_source": "fake"}

        def reset(self, appid):
            pass

    adv = advisor.Advisor(sampler=_FakeSampler(), clock=lambda: now_t[0])
    # Test low_render_res_360p (exempt from base_fps >= 54 suppression!)
    gs_360 = {
        "running": True,
        "model": "fsr4",
        "device": {"soc": "SM8750"},
        "models": [{"id": "fsr4", "ok": True}, {"id": "fsr4fast", "ok": False}],
        "sgsr3": {"installed": True, "live": {"model": "fsr4"}, "log": {"sgsr3": True, "render": "640x360", "output": "1920x1080"}},
        "npu_extra": {"fg": True, "fg_telemetry": {"state": "active", "baseFps": 60.0, "shownFps": 120.0, "npuMs": 2.5}},
    }
    h1 = adv.evaluate("777", gs_360)
    h2 = adv.evaluate("777", gs_360)
    check("ADV1: low_render_res_360p fires on 2nd tick even at 60 FPS with params={'h': 360}",
          h1 is None and h2 is not None and h2["id"] == "low_render_res_360p" and h2.get("params") == {"h": 360})

    # Test gpu_try_720p on SM8750 when fsr4fast is active & offered, plus clear_streak cooldown
    gs_gpu = {
        "running": True,
        "model": "fsr4fast",
        "device": {"soc": "SM8750"},
        "models": [{"id": "fsr4", "ok": True}, {"id": "fsr4fast", "ok": True}],
        "sgsr3": {"installed": True, "live": {"model": "fsr4fast", "fastgrid": 0}, "log": {"sgsr3": True, "render": "960x540", "output": "1920x1080"}},
        "npu_extra": {"fg": True, "fg_telemetry": {"state": "active", "baseFps": 38.0, "shownFps": 76.0, "npuMs": 2.0}},
    }
    adv.reset("888")
    adv.evaluate("888", gs_gpu)
    h_gpu = adv.evaluate("888", gs_gpu)
    check("ADV2: SM8750 GPU-bound on fsr4fast suggests gpu_try_720p with action fastgrid=720",
          h_gpu is not None and h_gpu["id"] == "gpu_try_720p" and h_gpu.get("action") == {"type": "fastgrid", "value": 720})
    adv.clear_streak("888", cooldown_s=6.0)
    check("ADV3: clear_streak enforces cooldown while preserving last_metrics",
          adv.evaluate("888", gs_gpu) is None and adv.last_metrics("888") is not None)

    # Test _model_offered guard: when fsr4fast is NOT offered, never suggest gpu_try_fsr4fast
    gs_no_fast = {
        "running": True,
        "model": "fsr4",
        "device": {"soc": "SM8550"},
        "models": [{"id": "fsr4", "ok": True}, {"id": "fsr4fast", "ok": False}],
        "sgsr3": {"installed": True, "live": {"model": "fsr4"}, "log": {"sgsr3": True, "render": "960x540", "output": "1920x1080"}},
        "npu_extra": {"fg": True, "fg_telemetry": {"state": "active", "baseFps": 36.0, "shownFps": 72.0, "npuMs": 2.0}},
    }
    adv.reset("889")
    adv.evaluate("889", gs_no_fast)
    h_nf = adv.evaluate("889", gs_no_fast)
    check("ADV4: _model_offered guard prevents suggesting unoffered fsr4fast",
          h_nf is not None and h_nf["id"] == "gpu_generic")

    # ---- 5. Atomic rollback & error classification in npu_updater ----
    check("UPD1: classify_error maps all key failure classes",
          npu_updater.classify_error("No space left on device") == "no_space"
          and npu_updater.classify_error("sha256_mismatch") == "sha256_mismatch"
          and npu_updater.classify_error("AEE_EITEMBUSY") == "daemon_busy"
          and npu_updater.classify_error("selfcheck_failed") == "graph_check_failed")

    upd_home = os.path.join(tmp, "upd_home")
    old_npu = os.path.join(upd_home, ".local", "share", "vela", "npu")
    os.makedirs(os.path.join(old_npu, "bin"), exist_ok=True)
    with open(os.path.join(old_npu, "VERSION"), "w") as fh:
        fh.write("36\n")
    unit_dir = os.path.join(upd_home, ".config", "systemd", "user")
    os.makedirs(unit_dir, exist_ok=True)
    with open(os.path.join(unit_dir, "vela-npu.service"), "w") as fh:
        fh.write("[Unit]\nDescription=old36\n")

    # Build a tiny fake tarball for v37
    import hashlib
    import tarfile
    stage_src = os.path.join(tmp, "fake37")
    os.makedirs(os.path.join(stage_src, "bin"), exist_ok=True)
    with open(os.path.join(stage_src, "VERSION"), "w") as fh:
        fh.write("37\n")
    with open(os.path.join(stage_src, "bin", "fsr4npu-check"), "w") as fh:
        fh.write("#!/bin/sh\nexit 1\n")
    tb_path = os.path.join(tmp, "vela-npu-user-37.tar.gz")
    with tarfile.open(tb_path, "w:gz") as tf:
        tf.add(stage_src, arcname=".")
    tb_bytes = open(tb_path, "rb").read()
    tb_sha = hashlib.sha256(tb_bytes).hexdigest()

    class _FakeResp:
        def __init__(self, data):
            self._data = data
            self._pos = 0
            self.headers = {"Content-Length": str(len(data))}
        def read(self, n=-1):
            if n < 0:
                out = self._data[self._pos:]
                self._pos = len(self._data)
                return out
            out = self._data[self._pos:self._pos + n]
            self._pos += len(out)
            return out
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, **kw):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith(".sha256"):
            return _FakeResp(f"{tb_sha}  vela-npu-user-37.tar.gz\n".encode())
        return _FakeResp(tb_bytes)

    def fake_run(cmd, **kw):
        if cmd and str(cmd[0]) == "tar":
            if "-tf" in cmd:
                src = cmd[cmd.index("-tf") + 1]
                with tarfile.open(src, "r:gz") as tf:
                    return types.SimpleNamespace(returncode=0, stdout="\n".join(tf.getnames()) + "\n", stderr="")
            if "-xf" in cmd:
                dest = cmd[cmd.index("-C") + 1]
                src = cmd[cmd.index("-xf") + 1]
                with tarfile.open(src, "r:gz") as tf:
                    tf.extractall(dest)
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        # Fail fsr4npu-check with exit 1 to trigger automatic rollback!
        if any("fsr4npu-check" in str(c) for c in cmd):
            return types.SimpleNamespace(returncode=1, stdout="", stderr="graph check failed")
        return types.SimpleNamespace(returncode=0, stdout="active\n", stderr="")

    nu = npu_updater.NpuUpdater(
        home=upd_home,
        settings_dir=os.path.join(tmp, "upd_st"),
        urlopen=fake_urlopen,
        run_cmd=fake_run,
        stage_dir=os.path.join(tmp, "upd_stage"),
        log=lambda *_: None,
    )
    nu.check_latest = lambda *a, **k: {
        "tag": "v0.22.0", "pkg": 37, "user_pkg": 37,
        "user_url": npu_updater.EXPECTED_DOWNLOAD_ORIGIN + "vela-npu-user-37.tar.gz",
        "user_sha256_url": npu_updater.EXPECTED_DOWNLOAD_ORIGIN + "vela-npu-user-37.tar.gz.sha256",
        "user_asset_name": "vela-npu-user-37.tar.gz",
        "user_size": len(tb_bytes),
    }
    nu._run_user_worker()
    check("UPD2: failed selfcheck rolls back to previous v36 cleanly",
          nu._job["state"] == "error"
          and nu._job["error_code"] == "graph_check_failed"
          and nu._job["rolled_back"] is True
          and open(os.path.join(old_npu, "VERSION")).read().strip() == "36"
          and "old36" in open(os.path.join(unit_dir, "vela-npu.service")).read())

    # ---- 6. Rootless report.py diag-dir, dmesg fallback, vela_in_run, armada-proton, 5xx retry, MAX_ZIP ----
    diag_dir = os.path.join(tmp, "diag")
    os.makedirs(diag_dir, exist_ok=True)
    with open(os.path.join(diag_dir, "status.json"), "w") as fh:
        json.dump({"pkg": 37, "power_mode": "auto"}, fh)
    with open(os.path.join(diag_dir, "daemon.log"), "w") as fh:
        fh.write("fsr4npud ready on v73\n")

    def fake_rep_run(cmd, **kw):
        if cmd[0] == "journalctl":
            return types.SimpleNamespace(returncode=1, stdout="", stderr="No journal files were opened due to insufficient permissions.")
        if cmd[0] == "dmesg":
            return types.SimpleNamespace(returncode=1, stdout="", stderr="dmesg: read kernel buffer failed: Operation not permitted")
        if cmd[0] == "systemctl":
            return types.SimpleNamespace(returncode=0, stdout="Id=vela-npu.service\nActiveState=active\n", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    rep = report.Reporter(
        settings_dir=os.path.join(tmp, "rep_st"),
        home=fake_home,
        plugin_dir=ROOT,
        runner=fake_rep_run,
        log=lambda *_: None,
        diag_dirs=[diag_dir],
    )
    k_res = rep.kernel_lines(100, 200)
    check("RPT1: restricted journalctl+dmesg returns None and sets journal_restricted=True",
          rep.journal_restricted is True and k_res is None)
    npu_lines = rep.npu_daemon_lines(100, 200)
    npu_joined = "\n".join(npu_lines)
    check("RPT2: rootless npu_daemon_lines reads diag status.json + daemon.log + systemctl show",
          "ActiveState=active" in npu_joined and "fsr4npud ready on v73" in npu_joined and '"pkg": 37' in npu_joined)

    # Anon preserves armada-proton & fc44.armada while keeping Armada 20261010 and masking armada kernel
    anon = report.Anon("/var/home/armada", "armada", {"armada"}, set(), set())
    masked = anon("2026-12-07 armada kernel: armada-proton fc44.armada Armada 20261010 /var/home/armada/x")
    check("RPT3: Anon preserves armada-proton, fc44.armada, Armada 20261010 and masks armada user/path",
          "armada-proton" in masked and "fc44.armada" in masked and "Armada 20261010" in masked
          and "<user> kernel" in masked and "~/x" in masked)

    # 5xx retry does not burn sent.json
    rid = "1091500-20261207-120000"
    os.makedirs(rep.dir, exist_ok=True)
    open(os.path.join(rep.dir, rid + ".zip"), "wb").write(b"PK\x05\x06" + b"\x00" * 18)
    with open(os.path.join(rep.dir, rid + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"id": rid, "status": "ready", "files": [], "zip_bytes": 22,
                   "meta": {"appid": "1091500", "reason": "crash", "why": []}}, fh)
    attempts = [0]

    def fail_503(req, **kw):
        attempts[0] += 1
        raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)

    rep._urlopen = fail_503
    rep._sleep = lambda *_: None
    old_url = report.DEFAULT_RELAY
    report.DEFAULT_RELAY = "https://example.invalid/report"
    try:
        try:
            rep.send(rid)
            check("RPT4: 503 retries twice and raises", False)
        except RuntimeError as e:
            check("RPT4: 503 retries twice and does NOT write sent.json",
                  attempts[0] == 3 and "503" in str(e) and not os.path.exists(os.path.join(rep.dir, "sent.json")))
    finally:
        report.DEFAULT_RELAY = old_url

    # ---- 7. npu.ready() failed unit guard, latency WindowsClient, CHANGELOG guardrails ----
    n_inst = npu.Npu(
        assets_dir=os.path.join(ROOT, "assets", "npu"),
        home=fake_home,
        settings_dir=os.path.join(tmp, "npu_st"),
        log=lambda *_: None,
        systemctl=lambda *a, **k: "failed",
    )
    n_inst._svc = {"installed": True, "running": True, "unit_state": "failed"}
    n_inst._svc_at = 1e18
    check("NPU1: Npu.ready() returns False when unit_state == 'failed'",
          n_inst.ready() is False)
    check("LAT1: latency.CONFIG_DIRS includes WindowsClient",
          "WindowsClient" in latency.CONFIG_DIRS)

    changelog_path = os.path.join(ROOT, "..", "CHANGELOG.md")
    if os.path.isfile(changelog_path):
        changelog = open(changelog_path, encoding="utf-8").read()
        v22_section = changelog.split("## 0.21.0")[0]
        banned = ["—", "QAIRT", "VTCM", "Crouton", "Wave64", "DMA-buf", "SubOutJob", "PresentId", "/proc/net/unix", ".comp", "VkSwapchain"]
        bad_hits = [b for b in banned if b in v22_section]
        check(f"DOC1: CHANGELOG.md v0.22.0 has zero em-dashes and zero jargon ({bad_hits})",
              "## 0.22.0" in v22_section and "## 0.23.1" in v22_section and not bad_hits)

    # ---- 8. v0.23.1 FrameGen present_timing VRR fix, opt-in hwPt, LIVE OFF restore, PR #15 patch 0070 ----
    npufg_cpp_path = os.path.join(ROOT, "..", "npu-layer", "npufg", "vela_mlfifg_layer.cpp")
    if os.path.isfile(npufg_cpp_path):
        npufg_src = open(npufg_cpp_path, encoding="utf-8").read()
        check("FG1: isPresentTimingVrr rejects refreshInterval == refreshDuration (FRR != VRR)",
              "isPresentTimingVrr(tp.refreshDuration, tp.refreshInterval)" in npufg_src
              and "if (tp.refreshInterval > 0ULL && s->vrrEnvOverride < 0)" not in npufg_src)
        check("FG2: useHwPresentTime is strictly opt-in (no auto-enable via d->hasPresentAtRelTime)",
              "s->useHwPresentTime = d->hasPresentAtRelTime;" not in npufg_src
              and "if (useExtPt) {" in npufg_src)
        check("FG3: LIVE OFF triggers 1-shot OUT_OF_DATE recreate to restore app native presentMode",
              "LIVE OFF from FG swapchain -> requesting 1-shot OUT_OF_DATE recreate" in npufg_src
              and "s->offRecreateRequested = true;" in npufg_src)
    fork_dir = os.path.join(ROOT, "..", "fork")
    if os.path.isdir(fork_dir):
        patch70 = os.path.join(fork_dir, "base-b", "patches",
                               "0070-Vulkan-skip-the-menu-swapchain-without-a-physical-de.patch")
        with open(patch70, encoding="utf-8") as pf:
            check("PR15: fork/base-b patch 0070 present with _PD != VK_NULL_HANDLE guard",
                  os.path.isfile(patch70) and "_PD != VK_NULL_HANDLE" in pf.read())

print(f"test_v022_wave5a: {checks} checks, {len(fails)} failed")
raise SystemExit(1 if fails else 0)
