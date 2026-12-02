"""Unit tests for per-game manual target .exe and OptiScaler proxy DLL selector (sgsr3 + main)."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "py_modules"))
import gamecheck  # noqa: E402
import sgsr3  # noqa: E402


def _make_steam_game(home, appid, folder_name):
    sa = os.path.join(home, ".local", "share", "Steam", "steamapps")
    gdir = os.path.join(sa, "common", folder_name)
    os.makedirs(gdir, exist_ok=True)
    with open(os.path.join(sa, f"appmanifest_{appid}.acf"), "w", encoding="utf-8") as f:
        f.write(f'"AppState"\n{{\n\t"appid"\t"{appid}"\n\t"name"\t"{folder_name}"\n\t"installdir"\t"{folder_name}"\n}}\n')
    return gdir


def _make_assets(base):
    assets = os.path.join(base, "assets", "sgsr3")
    os.makedirs(os.path.join(assets, "dittosr"), exist_ok=True)
    open(os.path.join(assets, "OptiScaler.dll"), "wb").write(b"OPTISCALER-V1")
    open(os.path.join(assets, "OptiScaler.ini"), "w", encoding="utf-8").write("[Upscalers]\nDx12Upscaler=auto\n")
    open(os.path.join(assets, "OptiPatcher.asi"), "wb").write(b"OPTIPATCHER")
    open(os.path.join(assets, sgsr3.FSR4VK), "wb").write(b"FSR4VK")
    open(os.path.join(assets, sgsr3.FFX_DLL), "wb").write(b"FFX12")
    json.dump({"dll": "test-1.0", "fsr3_live": True}, open(os.path.join(assets, "VERSION.json"), "w"))
    return assets


with tempfile.TemporaryDirectory() as tmp:
    home = os.path.join(tmp, "home")
    settings = os.path.join(tmp, "settings")
    assets = _make_assets(tmp)
    os.makedirs(settings)

    # Game with TWO exes:
    # 1. Big root exe (3 MB) with NO upscaler markers -> auto pick_exe picks this one!
    # 2. Real game binary in bin/RealGame.exe (1.5 MB) with DX12 + DLSS markers -> manual override target!
    # 3. Also a pre-existing game version.dll in bin/ to verify backup & restore!
    gdir = _make_steam_game(home, "555001", "DualExeGame")
    root_exe = os.path.join(gdir, "BigStub.exe")
    bin_dir = os.path.join(gdir, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    real_exe = os.path.join(bin_dir, "RealGame.exe")
    orig_ver_dll = os.path.join(bin_dir, "version.dll")
    open(root_exe, "wb").write(b"MZ" + b"\x00" * (3 * 1024 * 1024))
    open(real_exe, "wb").write(b"MZ" + b"d3d12.dll\x00nvsdk_ngx_d3d12_init\x00" + b"\x00" * (1536 * 1024))
    open(orig_ver_dll, "wb").write(b"GAME-ORIG-VERSION-DLL")
    orig_ver_md5 = sgsr3.md5(orig_ver_dll)

    s3 = sgsr3.Sgsr3(assets, home, settings, log=lambda *_: None)
    chk = gamecheck.GameCheck(settings, log=lambda *_: None)

    # 1. Auto-scan picks BigStub.exe (largest), lists both candidates, and gamecheck sees no_inputs
    sc0 = s3.scan("555001", fresh=True)
    assert sc0["exe"] == "BigStub.exe" and sc0["exe_rel"] == "BigStub.exe"
    rels = [c["rel"] for c in sc0["candidates"]]
    assert rels == ["BigStub.exe", "bin/RealGame.exe"], rels
    assert sc0["candidates"][0]["auto"] is True and sc0["candidates"][1]["auto"] is False
    v0 = chk.check(sc0, ag_assets=False)
    assert v0["kind"] == "none" and v0["reason"] == "no_inputs", v0

    # 2. Path traversal and invalid proxy DLLs are strictly rejected
    for bad_exe in ("../outside.exe", "/etc/passwd.exe", "bin/RealGame.dll", "bin/Missing.exe"):
        try:
            s3.set_override("555001", exe=bad_exe)
            raise AssertionError(f"should reject {bad_exe}")
        except ValueError:
            pass
    for bad_dll in ("kernel32.dll", "../dxgi.dll", "evil.dll", "dinput8.dll"):
        try:
            s3.set_override("555001", proxy_dll=bad_dll)
            raise AssertionError(f"should reject {bad_dll}")
        except ValueError:
            pass
    assert "d3d12.dll" in sgsr3.PROXY_DLLS and "dinput8.dll" not in sgsr3.PROXY_DLLS
    assert 'WINEDLLOVERRIDES="dinput8=n,b"' in sgsr3.OUR_TOKENS

    # 3. Override to bin/RealGame.exe + version.dll -> scan & gamecheck flip to supported (fsr4)!
    ov = s3.set_override("555001", exe="bin/RealGame.exe", proxy_dll="version.dll")
    assert ov == {"exe": "bin/RealGame.exe", "proxy_dll": "version.dll"}
    sc1 = s3.scan("555001")
    assert sc1["exe"] == "RealGame.exe" and sc1["exe_dir"] == bin_dir and sc1["exe_rel"] == "bin/RealGame.exe"
    v1 = chk.check(sc1, ag_assets=False)
    assert v1["kind"] == "fsr4", v1

    st_pre = s3.status("555001")
    assert st_pre["target"]["exe"] == "bin/RealGame.exe"
    assert st_pre["target"]["exe_override"] == "bin/RealGame.exe"
    assert st_pre["target"]["proxy_dll"] == "version.dll"
    assert st_pre["target"]["proxy_override"] == "version.dll"
    assert "version.dll" in st_pre["target"]["proxy_options"]

    # 4. Copy-mode enable installs OptiScaler as version.dll, backs up original version.dll, sets WINEDLLOVERRIDES="version=n,b"
    player_lo = "MANGOHUD=1 %command% -skipintro"
    res_on = s3.enable("555001", {"mode": "custom", "algo": "student", "ratio": "game"}, player_lo, mode="copy")
    lo_on = res_on["launch_options"]
    assert 'WINEDLLOVERRIDES="version=n,b"' in lo_on and 'dxgi=n,b' not in lo_on, lo_on
    assert "MANGOHUD=1" in lo_on and "-skipintro" in lo_on
    assert open(orig_ver_dll, "rb").read() == b"OPTISCALER-V1"
    assert not os.path.exists(os.path.join(bin_dir, "dxgi.dll"))
    assert res_on["status"]["installed"] is True and res_on["status"]["intact"] is True
    assert res_on["status"]["target"]["proxy_dll"] == "version.dll"

    # 5. Update plugin OptiScaler.dll -> refresh_dll updates version.dll (NOT dxgi.dll!)
    open(os.path.join(assets, "OptiScaler.dll"), "wb").write(b"OPTISCALER-V2")
    assert s3.status("555001")["dxgi_old"] is True and s3.status("555001")["intact"] is True
    assert s3.refresh_dll("555001") is True
    assert open(orig_ver_dll, "rb").read() == b"OPTISCALER-V2"
    assert not os.path.exists(os.path.join(bin_dir, "dxgi.dll"))
    assert s3.status("555001")["dxgi_old"] is False and s3.status("555001")["intact"] is True

    # 6. Disable restores original game version.dll byte-for-byte and restores launch options byte-for-byte
    res_off = s3.disable("555001", lo_on)
    assert res_off["launch_options"] == player_lo, (res_off["launch_options"], player_lo)
    assert sgsr3.md5(orig_ver_dll) == orig_ver_md5
    assert open(orig_ver_dll, "rb").read() == b"GAME-ORIG-VERSION-DLL"

    # 7. Overlay-mode enable with winmm.dll writes winmm.dll into kit_files and WINEDLLOVERRIDES="winmm=n,b" into launch.json
    s3.new_mode = "wrapper"
    s3.probe = lambda *_: (True, "")
    s3.set_override("555001", exe="bin/RealGame.exe", proxy_dll="winmm.dll")
    kit_on = s3.enable("555001", {"mode": "custom", "algo": "student", "ratio": "game"}, "%command%", mode="wrapper")
    kf = s3.kit_files("555001")
    lj = json.load(open(os.path.join(s3.kit_root("555001"), "launch.json")))
    assert os.path.isfile(os.path.join(kf, "winmm.dll")) and not os.path.exists(os.path.join(kf, "dxgi.dll"))
    assert "winmm.dll" in lj["files"] and "dxgi.dll" not in lj["files"]
    assert lj["game_dir"] == bin_dir
    assert 'WINEDLLOVERRIDES="winmm=n,b"' in lj["options"]
    assert open(orig_ver_dll, "rb").read() == b"GAME-ORIG-VERSION-DLL"  # game folder completely untouched!
    s3.disable("555001", "%command%")
    assert not os.path.exists(os.path.join(kf, "winmm.dll"))

    # 8. Resetting both overrides to Auto removes the appid entry cleanly from sgsr3-overrides.json
    ov_auto = s3.set_override("555001", exe="auto", proxy_dll="auto")
    assert ov_auto == {"exe": None, "proxy_dll": None}
    assert json.load(open(s3.overrides_path)) == {}
    assert s3.scan("555001")["exe"] == "BigStub.exe"

    # 9. Full Plugin._set_target_override() test: running guard, live switch while installed, and fallback when switching to unsupported exe
    import types
    import anygame
    import cpuboost
    import gamecfg
    import gameutil
    import gpufloor
    import latency
    import live
    import npu
    import upscale
    # Stub decky before importing main
    decky_stub = types.SimpleNamespace(
        DECKY_USER_HOME=home,
        DECKY_PLUGIN_SETTINGS_DIR=settings,
        logger=types.SimpleNamespace(info=lambda *_: None, error=lambda *_: None, exception=lambda *_: None),
    )
    sys.modules["decky"] = decky_stub
    import main  # noqa: E402

    p = main.Plugin()
    p.s3 = sgsr3.Sgsr3(assets, home, settings, log=lambda *_: None)
    p.s3.new_mode = "copy"
    p.up = upscale.Upscaler(settings, home, log=lambda *_: None)
    p.ag = anygame.AnyGame(os.path.join(tmp, "no_layer"), home, settings, log=lambda *_: None)
    p.lat = latency.Latency(home, settings, log=lambda *_: None)
    p.cfg = gamecfg.GameCfg(settings, log=lambda *_: None, home=home)
    p.live = live.Live(settings, log=lambda *_: None)
    p.npu = npu.Npu(os.path.join(tmp, "no_npu"), home, settings, log=lambda *_: None)
    p.floor = gpufloor.GpuFloor(settings, log=lambda *_: None)
    p.cpu = cpuboost.CpuBoost(settings, log=lambda *_: None)
    p.check = gamecheck.GameCheck(settings, log=lambda *_: None)
    p.chip = {"npu": False, "fsr4": False, "fsr4fast": False, "anf": False, "note": "", "unavailable": []}
    p.dev = {}
    p._win_restart = set()
    # Patch ASSETS so _check sees OptiScaler.dll
    old_assets = main.ASSETS
    main.ASSETS = os.path.join(tmp, "assets")
    orig_running = gameutil.running_appids
    try:
        # 9a. Running guard refuses change
        gameutil.running_appids = lambda: {"555001"}
        try:
            p._set_target_override("555001", "bin/RealGame.exe", "version.dll", player_lo)
            raise AssertionError("should refuse while running")
        except RuntimeError as e:
            assert "Close the game" in str(e), e

        # 9b. Closed + Vela Off: switch to bin/RealGame.exe + dxgi.dll, then enable FSR 3
        gameutil.running_appids = lambda: set()
        r0 = p._set_target_override("555001", "bin/RealGame.exe", None, player_lo)
        assert r0["changed"] is True and r0["reapplied"] is False and r0["launch_options"] == player_lo
        m_on = p._apply_model("555001", "fsr3", player_lo, "Default")
        lo1 = m_on["launch_options"]
        assert 'WINEDLLOVERRIDES="dxgi=n,b"' in lo1
        assert os.path.isfile(os.path.join(bin_dir, "dxgi.dll"))

        # 9c. Closed + Vela On: switch proxy DLL dxgi.dll -> version.dll cleanly re-applies!
        r1 = p._set_target_override("555001", "bin/RealGame.exe", "version.dll", lo1)
        assert r1["changed"] is True and r1["reapplied"] is True
        lo2 = r1["launch_options"]
        assert 'WINEDLLOVERRIDES="version=n,b"' in lo2 and 'dxgi=n,b' not in lo2, lo2
        assert not os.path.exists(os.path.join(bin_dir, "dxgi.dll"))
        assert open(orig_ver_dll, "rb").read() == b"OPTISCALER-V2"

        # 9d. Closed + Vela On: switch back to Auto (BigStub.exe, unsupported) -> cleanly disables & restores original version.dll!
        r2 = p._set_target_override("555001", "auto", "auto", lo2)
        assert r2["changed"] is True and r2["reapplied"] is False
        assert r2["launch_options"] == player_lo, (r2["launch_options"], player_lo)
        assert sgsr3.md5(orig_ver_dll) == orig_ver_md5
        assert p.s3.status("555001")["installed"] is False
    finally:
        gameutil.running_appids = orig_running
        main.ASSETS = old_assets

print("test_target_override OK")
