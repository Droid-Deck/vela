"""Unit tests for Universal Any-Game NPU Upscaler (npusr) and Live 2x AMD FSR 4 ML FrameGen (npufg)."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "py_modules"))
import npu_extra  # noqa: E402
import vela_launch  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    assets = os.path.join(tmp, "assets")
    home = os.path.join(tmp, "home")
    settings = os.path.join(tmp, "settings")
    gdir = os.path.join(tmp, "graphs")
    live_dir = os.path.join(tmp, "live")
    proc_root = os.path.join(tmp, "proc")
    os.makedirs(assets)
    os.makedirs(home)
    os.makedirs(settings)
    os.makedirs(gdir)
    os.makedirs(proc_root)

    # Create dummy layer files + manifests
    for lib, man, lname in (
        (npu_extra.SR_LIB, npu_extra.SR_MANIFEST, npu_extra.SR_LAYER),
        (npu_extra.FG_LIB, npu_extra.FG_MANIFEST, npu_extra.FG_LAYER),
    ):
        open(os.path.join(assets, lib), "wb").write(b"\x7fELF")
        json.dump({"file_format_version": "1.2.0", "layer": {"name": lname}}, open(os.path.join(assets, man), "w"))

    # Before package 21 graphs exist -> not ready
    nx = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                            proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir,
                            live_dir=live_dir, proc_root=proc_root)
    st0 = nx.status("12345")
    assert st0["sr"] == "off" and st0["fg"] is False
    assert st0["sr_layer"] and st0["fg_layer"]
    assert not st0["sr_installed"] and not st0["fg_installed"]
    assert not st0["sr_ready"] and not st0["fg_ready"]

    # Add package 21 graphs -> ready!
    for g in npu_extra.SR_GRAPHS + npu_extra.SR_ULTRA_GRAPHS + npu_extra.FG_GRAPHS:
        open(os.path.join(gdir, g), "wb").write(b"QNN")
    st1 = nx.status("12345")
    assert st1["sr_ready"] and st1["sr_ultra_ready"] and st1["fg_ready"]

    # Chip gate off -> not ready
    nx_no = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                               proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir,
                               chip={"npu": False}, live_dir=live_dir, proc_root=proc_root)
    assert not nx_no.sr_ready() and not nx_no.fg_ready()

    # Chip-specific graph_dir (SM8750 v79 / SM8850 v81) is checked too
    v81_dir = os.path.join(tmp, "v81")
    os.makedirs(v81_dir)
    for g in npu_extra.SR_GRAPHS + npu_extra.FG_GRAPHS:
        open(os.path.join(v81_dir, g), "wb").write(b"QNN81")
    nx_v81 = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=os.path.join(tmp, "empty_g"),
                                chip={"npu": True, "graph_dir": v81_dir}, live_dir=live_dir, proc_root=proc_root)
    assert nx_v81.sr_ready() and nx_v81.fg_ready()

    # sync_manifests installs both FG and zero-restart SR manifests when ready
    nx.sync_manifests()
    fg_man_path = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d", npu_extra.FG_INSTALLED_MANIFEST)
    sr_man_path = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d", npu_extra.SR_INSTALLED_MANIFEST)
    assert npu_extra.SR_INSTALLED_MANIFEST < npu_extra.FG_INSTALLED_MANIFEST
    assert os.path.isfile(fg_man_path) and os.path.isfile(sr_man_path)
    m_sr0 = json.load(open(sr_man_path))
    assert "enable_environment" not in m_sr0["layer"]
    assert m_sr0["layer"]["disable_environment"] == {"DISABLE_VELA_NPUSR": "1"}

    # vela_launch.inject_npufg_standby attaches standby env when FG manifest is present
    env_in = {"HOME": home, "SteamAppId": "1091500"}
    env_out = vela_launch.inject_npufg_standby(env_in, home=home, live_dir=live_dir)
    assert env_out["VELA_NPUFG"] == "1" and env_out["VELA_NPUFG_ASYNC"] == "1"
    assert env_out["VKD3D_SWAPCHAIN_LATENCY_FRAMES"] == "2" and env_out["DXVK_MAX_FRAME_LATENCY"] == "1"
    assert env_out["VELA_NPUFG_LIVE_FILE"] == os.path.join(live_dir, "npufg-1091500.ini")
    # Respects DISABLE_VELA_NPUFG=1
    env_dis = vela_launch.inject_npufg_standby({**env_in, "DISABLE_VELA_NPUFG": "1"}, home=home, live_dir=live_dir)
    assert "VELA_NPUFG" not in env_dis

    # Enable Quality 1.5x on a game with existing player options (unified VELA_NPUSR=1 + LIVE_FILE + WSI bypass + LOG_FILE)
    orig = "MANGOHUD=1 %command% -dx12"
    lo1 = nx.apply("12345", orig, sr="quality")
    assert "ENABLE_GAMESCOPE_WSI=1" in lo1 and "GAMESCOPE_WSI_FORCE_BYPASS=1" in lo1
    assert "VELA_NPUSR=1" in lo1 and "VELA_NPUSR_LIVE_FILE=" in lo1 and "VELA_NPUSR_LOG_FILE=" in lo1
    assert "MANGOHUD=1" in lo1 and "-dx12" in lo1
    assert nx.status("12345")["sr_tokens_stale"] is False
    assert "sr=qsr" in open(nx.live_sr_path("12345")).read().strip()
    assert os.path.isfile(sr_man_path)
    m_sr = json.load(open(sr_man_path))
    assert m_sr["layer"]["library_path"] == os.path.join(os.path.abspath(assets), npu_extra.SR_LIB)

    # Stale SR tokens from pre-0.15.1 config (missing GAMESCOPE_WSI_FORCE_BYPASS=1) are flagged for silent upgrade
    st_old = nx.read("12345")
    st_old["tokens"] = [t for t in st_old["tokens"] if t != "GAMESCOPE_WSI_FORCE_BYPASS=1"]
    nx._write("12345", st_old)
    assert nx.status("12345")["sr_tokens_stale"] is True

    # Stale v0.15.7 Steam resolution override (960x540 / 1280x720) is flagged when sr != off and sr_res == game
    assert nx.status("12345", window="960x540")["sr_res_stale"] is True
    assert nx.status("12345", window="1280x720")["sr_res_stale"] is True
    assert nx.status("12345", window="854x480")["sr_res_stale"] is True
    assert nx.status("12345", window="Default")["sr_res_stale"] is False
    assert nx.status("12345", window="1920x1080")["sr_res_stale"] is False
    assert nx.status("12345", window=None)["sr_res_stale"] is False
    assert nx.status("99998", window="960x540")["sr_res_stale"] is False  # sr=off -> never touch player's own Steam override

    # Legacy ultra/sesr migrates cleanly to CuNNy -> unified tokens, live file updated to sr=cunny
    lo_u = nx.apply("12345", lo1, sr="ultra")
    assert "VELA_NPUSR=1" in lo_u and "VELA_NPUSR_LIVE_FILE=" in lo_u and "VELA_NPUSR_MODEL=cunny" in lo_u
    assert "sr=cunny" in open(nx.live_sr_path("12345")).read().strip()
    lo_c = nx.apply("12345", lo_u, sr="cunny")
    assert "VELA_NPUSR_MODEL=cunny" in lo_c and nx.status("12345")["sr"] == "cunny"
    assert npu_extra.normalize_sr_state("sesr") == ("cunny", "game")

    # Also enable 2x NPU FrameGen + switch SR to Performance 2x -> live file written with fg=1 + mult=2
    lo2 = nx.apply("12345", lo_u, sr="performance", fg=True)
    assert "VELA_NPUSR=1" in lo2 and "VELA_NPUSR_15X=1" not in lo2 and "VELA_NPUSR_ULTRA=1" not in lo2
    assert "VELA_NPUFG=1" in lo2 and "VELA_NPUFG_ASYNC=1" in lo2 and "VELA_NPUFG_LIVE_FILE=" in lo2
    live_txt = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt and "mult=2" in live_txt

    # Switch to 3x MFG + Base FPS Cap 40 live -> live file has mult=3 & cap=40
    lo2_3x = nx.apply("12345", lo2, fg=True, fg_mult=3, fg_cap=40)
    assert "VELA_NPUFG_MULT=3" in lo2_3x
    live_txt3 = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt3 and "mult=3" in live_txt3 and "cap=40" in live_txt3
    assert nx.status("12345")["fg_cap"] == 40
    lo2 = nx.apply("12345", lo2_3x, fg=True, fg_mult=2, fg_cap=0)
    assert "VELA_NPUFG_MULT=3" not in lo2 and nx.status("12345")["fg_cap"] == 0

    # Simulate running game WITHOUT layer attached -> fg_needs_restart=True, sr_needs_restart=True
    p1 = os.path.join(proc_root, "4201")
    os.makedirs(p1)
    open(os.path.join(p1, "environ"), "wb").write(b"SteamAppId=12345\x00PATH=/usr/bin\x00")
    st_un = nx.status("12345", running=True)
    assert st_un["fg_needs_restart"] is True and st_un["fg_live"] is False and st_un["fg_running"] is False
    assert st_un["sr_needs_restart"] is True and st_un["sr_running"] == "off"

    # Simulate running game WITH standby live FG + qsr SR attached -> no restart needed!
    open(os.path.join(p1, "environ"), "wb").write(
        b"SteamAppId=12345\x00VELA_NPUFG=1\x00VELA_NPUFG_LIVE_FILE=/tmp/vela-live/npufg-12345.ini\x00VELA_NPUSR=1\x00"
    )
    st_live = nx.status("12345", running=True)
    assert st_live["fg_live"] is True and st_live["fg_running"] is True and st_live["fg_needs_restart"] is False
    assert st_live["sr_running"] == "qsr" and st_live["sr_needs_restart"] is False

    # Turn SR off while keeping FG on -> SR manifest remains in zero-restart standby, static SR without LIVE_FILE asks restart
    lo3 = nx.apply("12345", lo2, sr="off")
    assert "VELA_NPUSR=1" not in lo3 and "GAMESCOPE_WSI_FORCE_BYPASS=1" not in lo3 and "ENABLE_GAMESCOPE_WSI=1" not in lo3 and "VELA_NPUSR_LOG_FILE=" not in lo3
    assert "VELA_NPUFG=1" in lo3
    assert os.path.isfile(sr_man_path) and os.path.isfile(fg_man_path)
    st_sr_off = nx.status("12345", running=True)
    assert st_sr_off["sr_needs_restart"] is True and st_sr_off["fg_needs_restart"] is False

    # Simulate zero-restart standby game (NO VELA_NPUSR=1 in environ, but libVkLayer_VELA_npusr.so mapped in /proc/pid/maps)
    open(os.path.join(p1, "environ"), "wb").write(b"SteamAppId=12345\x00PATH=/usr/bin\x00")
    open(os.path.join(p1, "maps"), "w").write(f"7f000000-7f080000 r-xp 00000000 00:00 1 /var/home/armada/homebrew/plugins/upscale/assets/npu/{npu_extra.SR_LIB}\n")
    lo_zr = nx.apply("12345", orig, sr="qsr")
    st_zr = nx.status("12345", running=True)
    assert st_zr["sr_live"] is True and st_zr["sr_needs_restart"] is False and st_zr["sr_running"] == "qsr"
    os.remove(os.path.join(p1, "maps"))
    lo3 = nx.apply("12345", lo_zr, sr="off", fg=True)

    # Turn FG off -> live file becomes fg=0 (instant live OFF!), launch options restored byte-for-byte
    open(os.path.join(p1, "environ"), "wb").write(
        b"SteamAppId=12345\x00VELA_NPUFG=1\x00VELA_NPUFG_LIVE_FILE=/tmp/vela-live/npufg-12345.ini\x00"
    )
    lo4 = nx.apply("12345", lo3, fg=False)
    assert lo4 == orig, (lo4, orig)
    assert open(nx.live_fg_path("12345")).read().strip() == "fg=0"
    st_fg_off = nx.status("12345", running=True)
    assert st_fg_off["fg_needs_restart"] is False and st_fg_off["fg_running"] is False

    # Simulate running game with OLD static FG (no LIVE_FILE) -> turning FG off asks for restart
    open(os.path.join(p1, "environ"), "wb").write(b"SteamAppId=12345\x00VELA_NPUFG=1\x00")
    st_old_fg = nx.status("12345", running=True)
    assert st_old_fg["fg_loaded"] is True and st_old_fg["fg_live"] is False and st_old_fg["fg_needs_restart"] is True

    # Simulate running game WITH live SR + telemetry JSON -> zero-restart off/qsr/sesr!
    import time as _time
    open(os.path.join(p1, "environ"), "wb").write(
        b"SteamAppId=12345\x00VELA_NPUSR=1\x00VELA_NPUSR_LIVE_FILE=/tmp/vela-live/npusr-12345.ini\x00"
    )
    json.dump({"state": "active", "mode": "qsr", "inW": 960, "inH": 540, "outW": 1920, "outH": 1080, "npuMs": 2.49, "ts": int(_time.time())},
              open(nx.sr_status_path("12345"), "w"))
    lo_sr_l = nx.apply("12345", orig, sr="ultra")
    st_sr_l = nx.status("12345", running=True)
    assert st_sr_l["sr_live"] is True and st_sr_l["sr_needs_restart"] is False and st_sr_l["sr_running"] == "cunny"
    assert st_sr_l["sr_telemetry"] and st_sr_l["sr_telemetry"]["state"] == "active" and st_sr_l["sr_telemetry"]["npuMs"] == 2.49
    # Verify sr_models() puts CuNNy first when cunny_m2x_540_d2s2.bin is present, and hides SESR-M11
    open(os.path.join(gdir, "cunny_m2x_540_d2s2.bin"), "wb").write(b"CUNNY")
    mods = nx.sr_models()
    assert [m["id"] for m in mods] == ["cunny", "qsr"], mods
    assert mods[0]["name"] == "CuNNy" and mods[0]["ready"] is True
    lo_sr_q = nx.apply("12345", lo_sr_l, sr="quality")
    assert nx.status("12345", running=True)["sr_needs_restart"] is False
    lo_sr_0 = nx.apply("12345", lo_sr_q, sr="off")
    assert lo_sr_0 == orig and nx.status("12345", running=True)["sr_needs_restart"] is False

    # ensure_live restores missing live file for enabled games (including temporal=1!)
    nx.apply("99999", "", sr="quality", fg=True, sr_temporal=True)
    live99_sr = open(nx.live_sr_path("99999")).read()
    assert "sr=qsr\n" in live99_sr and "temporal=1\n" in live99_sr, live99_sr
    assert nx.status("99999")["sr_temporal"] is True
    # Live toggle temporal off -> writes temporal=0 immediately with zero restart
    nx.apply("99999", "", sr_temporal=False)
    live99_sr0 = open(nx.live_sr_path("99999")).read()
    assert "temporal=0\n" in live99_sr0 and nx.status("99999")["sr_temporal"] is False, live99_sr0
    nx.apply("99999", "", sr_temporal=True)
    os.remove(nx.live_fg_path("99999"))
    os.remove(nx.live_sr_path("99999"))
    assert nx.ensure_live() == ["99999"]
    live99 = open(nx.live_fg_path("99999")).read().strip()
    assert "fg=1" in live99 and "mult=2" in live99, live99
    live99_sr_r = open(nx.live_sr_path("99999")).read()
    assert "sr=qsr\n" in live99_sr_r and "temporal=1\n" in live99_sr_r, live99_sr_r
    # 1440p/1600p CuNNy graphs recognized
    assert "cunny_m2x_720_d2s2.bin" in npu_extra.SR_CUNNY_GRAPHS and "cunny_m2x_800_d2s2.bin" in npu_extra.SR_CUNNY_GRAPHS

    # Feature 2: NPU SR live sharpness (0=Off, 1=Low, 2=Medium [default], 3=High)
    assert nx.status("88888")["sr_sharp"] == 2
    lo_sh = nx.apply("88888", orig, sr="cunny")
    assert "VELA_NPUSR_SHARP=2" in lo_sh
    assert "sharp=2\n" in open(nx.live_sr_path("88888")).read()
    for lvl in (0, 1, 2, 3):
        lo_sh = nx.apply("88888", lo_sh, sr_sharp=lvl)
        assert f"VELA_NPUSR_SHARP={lvl}" in lo_sh, (lvl, lo_sh)
        live_sh = open(nx.live_sr_path("88888")).read()
        assert f"sharp={lvl}\n" in live_sh, (lvl, live_sh)
        assert nx.status("88888")["sr_sharp"] == lvl
    try:
        nx.apply("88888", lo_sh, sr_sharp=5)
        raise AssertionError("expected ValueError for sr_sharp=5")
    except ValueError:
        pass
    os.remove(nx.live_sr_path("88888"))
    assert "88888" in nx.ensure_live()
    assert "sharp=3\n" in open(nx.live_sr_path("88888")).read()

    # Feature 3: FrameGen Quality (MIT RIFE) vs Fast (AMD Proto C) + fg_rife_ready socket detection
    assert nx.status("88888")["fg_quality"] == "quality"
    assert nx.status("88888")["fg_rife_ready"] is False
    lo_fgq = nx.apply("88888", lo_sh, fg=True)
    assert "VELA_FG_QUALITY=quality" in lo_fgq
    assert "fg_quality=quality\n" in open(nx.live_fg_path("88888")).read()
    lo_fgf = nx.apply("88888", lo_fgq, fg_quality="fast")
    assert "VELA_FG_QUALITY=fast" in lo_fgf and "VELA_FG_QUALITY=quality" not in lo_fgf
    assert "fg_quality=fast\n" in open(nx.live_fg_path("88888")).read()
    assert nx.status("88888")["fg_quality"] == "fast"
    os.remove(nx.live_fg_path("88888"))
    assert "88888" in nx.ensure_live()
    assert "fg_quality=fast\n" in open(nx.live_fg_path("88888")).read()
    try:
        nx.apply("88888", lo_fgf, fg_quality="turbo")
        raise AssertionError("expected ValueError for fg_quality='turbo'")
    except ValueError:
        pass
    # Simulate @fsr4npud_rife425_lite_320_pyr_gs16 listening in /proc/net/unix -> fg_rife_ready=True
    proc_rife = os.path.join(tmp, "proc_net_unix_rife")
    open(proc_rife, "w").write(
        "Num RefCount Protocol Flags Type St Inode Path\n"
        "00000000: 00000002 00000000 00010000 0001 01 12345 @fsr4npud_rife425_lite_320_pyr_gs16\n"
    )
    nx_rife = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                 proc_net_unix=proc_rife, graph_dir=gdir,
                                 live_dir=live_dir, proc_root=proc_root)
    assert nx_rife.fg_rife_ready() is True and nx_rife.status("88888")["fg_rife_ready"] is True
    assert nx.apply("88888", lo_fgf, sr="off", fg=False) == orig

    # Conflict detection + one-click removal (RP6FG=1, ~/lsfg, DISABLE_GAMESCOPE_WSI=1, MangoHud fps_limit)
    mh_dir = os.path.join(home, "homebrew", "settings", "Aparejo", "mangohud")
    os.makedirs(mh_dir, exist_ok=True)
    mh_cfg = os.path.join(mh_dir, "77777.conf")
    open(mh_cfg, "w").write("# Aparejo\nfps_limit=30\nvsync=1\n")

    lo_bad = "MANGOHUD=1 MANGOHUD_CONFIGFILE=~/homebrew/settings/Aparejo/mangohud/77777.conf RP6FG=1 ~/lsfg DISABLE_GAMESCOPE_WSI=1 /usr/libexec/armada/armada-game-launch %command% --play"
    lo_bad_on = nx.apply("77777", lo_bad, sr="performance", fg=True)
    st_bad = nx.status("77777", launch_options=lo_bad_on)
    cids = {c["id"]: c for c in st_bad["conflicts"]}
    assert set(cids.keys()) == {"rp6fg", "lsfg", "wsi_disabled", "mangohud_fps_cap"}, cids
    assert cids["rp6fg"]["tokens"] == ["RP6FG=1"]
    assert cids["lsfg"]["scope"] == "both" and cids["lsfg"]["tokens"] == ["~/lsfg"]
    assert cids["wsi_disabled"]["tokens"] == ["DISABLE_GAMESCOPE_WSI=1"]
    assert cids["mangohud_fps_cap"]["tokens"] == [] and "30 FPS" in cids["mangohud_fps_cap"]["title"]

    # Removing conflict tokens strips ONLY those tokens and also cleans launch_prev so turning Vela Off won't resurrect them
    lo_clean1 = nx.remove_conflict("77777", lo_bad_on, cids["rp6fg"]["tokens"])
    assert "RP6FG=1" not in lo_clean1 and "~/lsfg" in lo_clean1 and "--play" in lo_clean1
    lo_clean2 = nx.remove_conflict("77777", lo_clean1, cids["lsfg"]["tokens"])
    lo_clean3 = nx.remove_conflict("77777", lo_clean2, cids["wsi_disabled"]["tokens"])
    assert set(c["id"] for c in nx.status("77777", launch_options=lo_clean3)["conflicts"]) == {"mangohud_fps_cap"}
    lo_restored = nx.apply("77777", lo_clean3, sr="off", fg=False)
    assert "RP6FG=1" not in lo_restored and "~/lsfg" not in lo_restored and "DISABLE_GAMESCOPE_WSI=1" not in lo_restored
    assert "MANGOHUD=1" in lo_restored and "--play" in lo_restored

    # Uninstall cleanup removes active manifests
    assert nx.manifest_out() is True
    assert not os.path.exists(sr_man_path)
    assert not os.path.exists(fg_man_path)

print("test_npu_extra OK")
