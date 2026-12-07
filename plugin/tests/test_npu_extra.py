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

    # sync_manifests installs both FG and SR manifests gated behind explicit enable_environment (zero footprint for Vela-off / Anti-Cheat)
    nx.sync_manifests()
    fg_man_path = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d", npu_extra.FG_INSTALLED_MANIFEST)
    sr_man_path = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d", npu_extra.SR_INSTALLED_MANIFEST)
    assert npu_extra.SR_INSTALLED_MANIFEST < npu_extra.FG_INSTALLED_MANIFEST
    assert os.path.isfile(fg_man_path) and os.path.isfile(sr_man_path)
    m_sr0 = json.load(open(sr_man_path))
    assert m_sr0["layer"]["enable_environment"] == {"VELA_NPUSR": "1"}
    assert m_sr0["layer"]["disable_environment"] == {"DISABLE_VELA_NPUSR": "1"}

    # vela_launch.inject_npufg_standby attaches standby env ONLY when Vela is active (never for Vela-off or anti-cheat games)
    env_in = {"HOME": home, "SteamAppId": "1091500"}
    env_off = vela_launch.inject_npufg_standby(env_in, home=home, live_dir=live_dir, kits=os.path.join(settings, "kits"))
    assert "VELA_NPUFG" not in env_off, "Vela-off game must not receive standby VELA_NPUFG=1"
    env_ac = vela_launch.inject_npufg_standby({"HOME": home, "SteamAppId": "1172470"}, home=home, live_dir=live_dir, vela_active=True)
    assert "VELA_NPUFG" not in env_ac, "Anti-cheat game must not receive standby VELA_NPUFG=1"
    env_out = vela_launch.inject_npufg_standby(env_in, home=home, live_dir=live_dir, vela_active=True)
    assert env_out["VELA_NPUFG"] == "1" and env_out["VELA_NPUFG_ASYNC"] == "1"
    assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES" not in env_out and "DXVK_MAX_FRAME_LATENCY" not in env_out
    assert env_out["VELA_NPUFG_LIVE_FILE"] == os.path.join(live_dir, "npufg-1091500.ini")
    # Respects DISABLE_VELA_NPUFG=1
    env_dis = vela_launch.inject_npufg_standby({**env_in, "DISABLE_VELA_NPUFG": "1"}, home=home, live_dir=live_dir, vela_active=True)
    assert "VELA_NPUFG" not in env_dis

    # Enable Quality 1.5x on a game with existing player options (unified VELA_NPUSR=1 + LIVE_FILE + WSI bypass + LOG_FILE)
    orig = "MANGOHUD=1 %command% -dx12"
    lo1 = nx.apply("12345", orig, sr="quality")
    assert "ENABLE_GAMESCOPE_WSI=1" in lo1 and "GAMESCOPE_WSI_FORCE_BYPASS=1" in lo1
    assert "VELA_NPUSR=1" in lo1 and "VELA_NPUSR_LIVE_FILE=" in lo1 and "VELA_NPUSR_LOG_FILE=" in lo1
    assert "MANGOHUD=1" in lo1 and "-dx12" in lo1
    assert nx.status("12345")["sr_tokens_stale"] is False
    live_sr0 = open(nx.live_sr_path("12345")).read().strip()
    assert "sr=cunny" in live_sr0 and "edgeaa=2" in live_sr0
    assert nx.status("12345")["sr_edge_aa"] == 2
    assert "VELA_NPUSR_EDGEAA=2" in lo1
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

    # Also enable 2x NPU FrameGen + switch SR to Performance 2x -> live file written with fg=1 + mult=2, no forced latency=1/2
    lo2 = nx.apply("12345", lo_u, sr="performance", fg=True)
    assert "VELA_NPUSR=1" in lo2 and "VELA_NPUSR_15X=1" not in lo2 and "VELA_NPUSR_ULTRA=1" not in lo2
    assert "VELA_NPUFG=1" in lo2 and "VELA_NPUFG_ASYNC=1" in lo2 and "VELA_NPUFG_LIVE_FILE=" in lo2
    assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES=1" not in lo2 and "DXVK_MAX_FRAME_LATENCY=1" not in lo2
    assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES=2" not in lo2 and "DXVK_MAX_FRAME_LATENCY=2" not in lo2
    assert nx.status("12345")["fg_tokens_stale"] is False
    live_txt = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt and "mult=2" in live_txt

    # Switch to 3x MFG + Base FPS Cap 40 live -> live file has mult=3 & cap=40
    assert npu_extra.FG_MULTS == ("auto", 2, 3, 4)
    assert npu_extra.normalize_fg_mult("auto") == "auto" and npu_extra.normalize_fg_mult("AUTO") == "auto" and npu_extra.normalize_fg_mult(0) == "auto"
    lo2_auto = nx.apply("12345", lo2, fg=True, fg_mult="auto", fg_cap=40)
    assert "VELA_FG_MULT=auto" in lo2_auto and "VELA_NPUFG_MULT=" not in lo2_auto
    live_txt_auto = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt_auto and "mult=auto" in live_txt_auto and "cap=40" in live_txt_auto
    assert nx.status("12345")["fg_mult"] == "auto" and nx.status("12345")["fg_cap"] == 40
    lo2_3x = nx.apply("12345", lo2_auto, fg=True, fg_mult=3, fg_cap=40)
    assert "VELA_NPUFG_MULT=3" in lo2_3x and "VELA_FG_MULT=auto" not in lo2_3x
    live_txt3 = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt3 and "mult=3" in live_txt3 and "cap=40" in live_txt3
    assert nx.status("12345")["fg_mult"] == 3 and nx.status("12345")["fg_cap"] == 40

    # fg_quality=ultra: normalized & persisted cleanly; fg_ultra_ready only on v79/v81 with 320p RIFE graph
    assert npu_extra.normalize_fg_quality("ultra") == "ultra"
    assert nx.fg_ultra_ready() is False  # default chip=None -> uncluttered v73 default
    nx_v73 = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None, proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir, chip={"npu": True, "npu_graphs": "v73"})
    assert nx_v73.fg_ultra_ready() is False
    v79_graphs = os.path.join(tmp, "graphs_v79")
    os.makedirs(v79_graphs, exist_ok=True)
    nx_v79 = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None, proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=v79_graphs, chip={"npu": True, "npu_graphs": "v79", "graph_dir": v79_graphs})
    assert nx_v79.fg_ultra_ready() is False
    open(os.path.join(v79_graphs, "rife425_lite_320_pyr_gs16_b34.bin"), "wb").write(b"rife320")
    assert nx_v79.fg_ultra_ready() is True
    lo2_ultra = nx.apply("12345", lo2_3x, fg=True, fg_quality="ultra")
    assert "VELA_FG_QUALITY=ultra" in lo2_ultra
    assert "fg_quality=ultra" in open(nx.live_fg_path("12345")).read()
    assert nx.status("12345")["fg_quality"] == "ultra"
    lo2_3x = nx.apply("12345", lo2_ultra, fg=True, fg_quality="quality")

    # Switch to 4x MFG + Base FPS Cap 36 (36 -> 144 Hz) live -> live file has mult=4 & cap=36
    lo2_4x = nx.apply("12345", lo2_3x, fg=True, fg_mult=4, fg_cap=36)
    assert "VELA_NPUFG_MULT=4" in lo2_4x and "VELA_NPUFG_MULT=3" not in lo2_4x
    live_txt4 = open(nx.live_fg_path("12345")).read().strip()
    assert "fg=1" in live_txt4 and "mult=4" in live_txt4 and "cap=36" in live_txt4
    assert nx.status("12345")["fg_mult"] == 4 and nx.status("12345")["fg_cap"] == 36
    # Values >= 4 clamp to 4, invalid cap falls back to 0
    assert nx.write_live_fg("12345", True, mult=5, cap=37) is True
    live_txt_clamp = open(nx.live_fg_path("12345")).read().strip()
    assert "mult=4" in live_txt_clamp and "cap=0" in live_txt_clamp

    lo2 = nx.apply("12345", lo2_4x, fg=True, fg_mult=2, fg_cap=0)
    assert "VELA_NPUFG_MULT=3" not in lo2 and "VELA_NPUFG_MULT=4" not in lo2 and nx.status("12345")["fg_cap"] == 0

    # Legacy =1 and =2 latency tokens from older Vela builds are flagged fg_tokens_stale and cleanly stripped on upgrade & disable
    for legacy_val in ("1", "2"):
        legacy_app = f"5432{legacy_val}"
        legacy_orig = "MANGOHUD=1 %command% -dx12"
        legacy_lo = (
            f"VELA_NPUFG=1 VELA_NPUFG_ASYNC=1 VELA_FG_QUALITY=quality "
            f"VKD3D_SWAPCHAIN_LATENCY_FRAMES={legacy_val} DXVK_MAX_FRAME_LATENCY={legacy_val} "
            f"VELA_NPUFG_LIVE_FILE={nx.live_fg_path(legacy_app)} "
            f"VELA_NPUFG_LOG_FILE={os.path.join(live_dir, f'npufg-{legacy_app}.log')} "
            + legacy_orig
        )
        legacy_toks = [
            "VELA_NPUFG=1", "VELA_NPUFG_ASYNC=1", "VELA_FG_QUALITY=quality",
            f"VKD3D_SWAPCHAIN_LATENCY_FRAMES={legacy_val}", f"DXVK_MAX_FRAME_LATENCY={legacy_val}",
            f"VELA_NPUFG_LIVE_FILE={nx.live_fg_path(legacy_app)}",
            f"VELA_NPUFG_LOG_FILE={os.path.join(live_dir, f'npufg-{legacy_app}.log')}",
        ]
        nx._write(legacy_app, {
            "launch_prev": legacy_orig,
            "launch_set": legacy_lo,
            "sr": "off", "sr_res": "game", "fg": True, "fg_mult": 2, "fg_cap": 0, "fg_quality": "quality",
            "tokens": legacy_toks,
            "added": {"env": legacy_toks, "args": [], "cmd": False},
        })
        assert nx.status(legacy_app)["fg_tokens_stale"] is True
        lo_upgraded = nx.apply(legacy_app, legacy_lo, fg=True, fg_mult=4, fg_cap=36)
        assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES=1" not in lo_upgraded and "DXVK_MAX_FRAME_LATENCY=1" not in lo_upgraded
        assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES=2" not in lo_upgraded and "DXVK_MAX_FRAME_LATENCY=2" not in lo_upgraded
        assert "VELA_NPUFG_MULT=4" in lo_upgraded and nx.status(legacy_app)["fg_tokens_stale"] is False
        # Also verify direct disable from legacy state (even with a user-added extra flag) strips legacy latency tokens cleanly
        nx._write(legacy_app, {
            "launch_prev": legacy_orig,
            "launch_set": legacy_lo,
            "sr": "off", "sr_res": "game", "fg": True, "fg_mult": 2, "fg_cap": 0, "fg_quality": "quality",
            "tokens": legacy_toks,
            "added": {"env": legacy_toks, "args": [], "cmd": False},
        })
        lo_legacy_off = nx.apply(legacy_app, legacy_lo + " -windowed", fg=False)
        assert f"VKD3D_SWAPCHAIN_LATENCY_FRAMES={legacy_val}" not in lo_legacy_off
        assert f"DXVK_MAX_FRAME_LATENCY={legacy_val}" not in lo_legacy_off
        assert lo_legacy_off == legacy_orig + " -windowed", lo_legacy_off

    # Simulate running game WITHOUT layer attached -> fg_needs_restart=True, sr_needs_restart=True
    p1 = os.path.join(proc_root, "4201")
    os.makedirs(p1)
    open(os.path.join(p1, "environ"), "wb").write(b"SteamAppId=12345\x00PATH=/usr/bin\x00")
    st_un = nx.status("12345", running=True)
    assert st_un["fg_needs_restart"] is True and st_un["fg_live"] is False and st_un["fg_running"] is False
    assert st_un["sr_needs_restart"] is True and st_un["sr_running"] == "off"

    # Simulate running game WITH standby live FG + cunny SR attached -> no restart needed!
    open(os.path.join(p1, "environ"), "wb").write(
        b"SteamAppId=12345\x00VELA_NPUFG=1\x00VELA_NPUFG_LIVE_FILE=/tmp/vela-live/npufg-12345.ini\x00VELA_NPUSR=1\x00VELA_NPUSR_MODEL=cunny\x00"
    )
    st_live = nx.status("12345", running=True)
    assert st_live["fg_live"] is True and st_live["fg_running"] is True and st_live["fg_needs_restart"] is False
    assert st_live["sr_running"] == "cunny" and st_live["sr_needs_restart"] is False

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
    assert st_zr["sr_live"] is True and st_zr["sr_needs_restart"] is False and st_zr["sr_running"] == "cunny"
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
    # Verify sr_models() puts CuNNy, CuNNy Quality in order (QuickSRNet & SESR-M11 retired in v0.23)
    open(os.path.join(gdir, "cunny_m2x_540_d2s2.bin"), "wb").write(b"CUNNY")
    mods = nx.sr_models()
    assert [m["id"] for m in mods] == ["cunny", "cunny_hq"], mods
    assert mods[0]["name"] == "CuNNy" and mods[0]["ready"] is True
    assert mods[1]["name"] == "CuNNy Quality" and mods[1]["ready"] is True
    assert nx.status("12345")["sr_cunny_hq_ready"] is True

    # Package 31 fallback: when only cunny_m2x_540_d2s2 / cunny_4x32_540_d2s2 exist (no cunny_8x32_540_d2s2), cunny_hq is not ready
    gdir_p31 = os.path.join(tmp, "graphs_p31")
    os.makedirs(gdir_p31)
    for g in ("cunny_m2x_540_d2s2.bin", "cunny_4x32_540_d2s2.bin", "qsr_m2x_540_d2s2.bin"):
        open(os.path.join(gdir_p31, g), "wb").write(b"P31")
    nx_p31 = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=gdir_p31,
                                live_dir=live_dir, proc_root=proc_root)
    assert nx_p31.sr_cunny_ready() is True and nx_p31.sr_cunny_hq_ready() is False
    assert [m["id"] for m in nx_p31.sr_models()] == ["cunny"]

    # Socket-only detection for cunny_8x32_540_d2s2 -> sr_cunny_hq_ready=True
    proc_hq = os.path.join(tmp, "proc_net_unix_hq")
    open(proc_hq, "w").write(
        "Num RefCount Protocol Flags Type St Inode Path\n"
        "00000000: 00000002 00000000 00010000 0001 01 12345 @fsr4npud_cunny_8x32_540_d2s2\n"
    )
    nx_hq_sock = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                    proc_net_unix=proc_hq, graph_dir=gdir_p31,
                                    live_dir=live_dir, proc_root=proc_root)
    assert nx_hq_sock.sr_cunny_hq_ready() is True
    assert [m["id"] for m in nx_hq_sock.sr_models()] == ["cunny", "cunny_hq"]

    # CuNNy Quality ("cunny_hq") live .ini + launch option + running_layer_state detection
    lo_hq = nx.apply("12345", lo_sr_l, sr="cunny_hq")
    assert "VELA_NPUSR=1" in lo_hq and "VELA_NPUSR_MODEL=cunny_hq" in lo_hq
    assert "sr=cunny_hq\n" in open(nx.live_sr_path("12345")).read()
    assert nx.status("12345")["sr"] == "cunny_hq"
    open(os.path.join(p1, "environ"), "wb").write(
        b"SteamAppId=12345\x00VELA_NPUSR=1\x00VELA_NPUSR_MODEL=cunny_hq\x00VELA_NPUSR_LIVE_FILE=/tmp/vela-live/npusr-12345.ini\x00"
    )
    assert nx.status("12345", running=True)["sr_running"] == "cunny_hq"
    assert nx.status("12345", running=True)["sr_needs_restart"] is False

    lo_sr_q = nx.apply("12345", lo_hq, sr="quality")
    assert nx.status("12345", running=True)["sr_needs_restart"] is False
    lo_sr_0 = nx.apply("12345", lo_sr_q, sr="off")
    assert lo_sr_0 == orig and nx.status("12345", running=True)["sr_needs_restart"] is False

    # ensure_live restores missing live file for enabled games (including temporal=1 and edgeaa=2!)
    nx.apply("99999", "", sr="quality", fg=True, sr_temporal=True)
    live99_sr = open(nx.live_sr_path("99999")).read()
    assert "sr=cunny\n" in live99_sr and "temporal=1\n" in live99_sr and "edgeaa=2\n" in live99_sr, live99_sr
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
    assert "sr=cunny\n" in live99_sr_r and "temporal=1\n" in live99_sr_r and "edgeaa=2\n" in live99_sr_r, live99_sr_r
    # 1200p/1440p/1600p + Wave 2 720p/1712 CuNNy graphs & sockets recognized
    assert "cunny_m2x_720_d2s2.bin" in npu_extra.SR_CUNNY_GRAPHS and "cunny_m2x_800_d2s2.bin" in npu_extra.SR_CUNNY_GRAPHS
    assert "cunny4x32_m2x_600_d2s2.bin" in npu_extra.SR_CUNNY_GRAPHS and "cunny4x32_m15x_800_d2s3.bin" in npu_extra.SR_CUNNY_GRAPHS
    for g_w2, s_w2 in (
        ("cunny4x32_m15x_720_d2s3.bin", "fsr4npud_cunny4x32_m15x_720_d2s3"),
        ("cunny8x32_m15x_720_d2s3.bin", "fsr4npud_cunny8x32_m15x_720_d2s3"),
        ("cunny_m15x_960_1712_d2s3.bin", "fsr4npud_cunny_m15x_960_1712_d2s3"),
    ):
        assert g_w2 in npu_extra.SR_CUNNY_GRAPHS and g_w2 in npu_extra.SR_GRAPHS, g_w2
        assert s_w2 in npu_extra.SR_CUNNY_SOCKETS and s_w2 in npu_extra.SR_SOCKETS, s_w2
    assert "cunny_8x32_540_d2s2.bin" in npu_extra.SR_CUNNY_HQ_GRAPHS
    assert "cunny8x32_m15x_720_d2s3.bin" in npu_extra.SR_CUNNY_HQ_GRAPHS
    assert "fsr4npud_cunny8x32_m15x_720_d2s3" in npu_extra.SR_CUNNY_HQ_SOCKETS
    proc_hq720 = os.path.join(tmp, "proc_net_unix_hq720")
    open(proc_hq720, "w").write(
        "Num RefCount Protocol Flags Type St Inode Path\n"
        "00000000: 00000002 00000000 00010000 0001 01 12346 @fsr4npud_cunny8x32_m15x_720_d2s3\n"
    )
    nx_hq720 = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                  proc_net_unix=proc_hq720, graph_dir=gdir_p31,
                                  live_dir=live_dir, proc_root=proc_root)
    assert nx_hq720.sr_cunny_hq_ready() is True
    assert npu_extra.steam_resolution_for("cunny_hq", "600p") == "960x600"
    assert npu_extra.steam_resolution_for("cunny", "800p") == "1280x800"

    # Feature 2: NPU SR live sharpness (0=Off [default with Pre+Post AA], 1=Low, 2=Medium, 3=High) & edge smoothing (0|1|2)
    assert nx.status("88888")["sr_sharp"] == 0
    assert nx.status("88888")["sr_edge_aa"] == 2
    lo_sh = nx.apply("88888", orig, sr="cunny")
    assert "VELA_NPUSR_SHARP=0" in lo_sh and "VELA_NPUSR_EDGEAA=2" in lo_sh
    assert "sharp=0\n" in open(nx.live_sr_path("88888")).read()
    assert "edgeaa=2\n" in open(nx.live_sr_path("88888")).read()
    for ea in (0, 1, 2):
        lo_sh = nx.apply("88888", lo_sh, sr_edge_aa=ea)
        assert f"VELA_NPUSR_EDGEAA={ea}" in lo_sh
        assert f"edgeaa={ea}\n" in open(nx.live_sr_path("88888")).read()
        assert nx.status("88888")["sr_edge_aa"] == ea
    try:
        nx.apply("88888", lo_sh, sr_edge_aa=5)
        raise AssertionError("expected ValueError for sr_edge_aa=5")
    except ValueError:
        pass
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

    # Feature 3: FrameGen Quality (MIT RIFE) vs Fast (smart default when NPU upscaler is active!) + fg_rife_ready socket detection
    assert nx.status("88888")["fg_quality"] == "quality"
    assert nx.status("88888")["fg_rife_ready"] is False
    # 88888 has sr="cunny" active -> enabling FG without explicit fg_quality smart-defaults to "fast" (not pinned)
    lo_fgq = nx.apply("88888", lo_sh, fg=True)
    assert "VELA_FG_QUALITY=fast" in lo_fgq
    assert "fg_quality=fast\n" in open(nx.live_fg_path("88888")).read()
    assert nx.status("88888")["fg_quality"] == "fast" and nx.status("88888")["fg_quality_pinned"] is False
    # Explicit fg_quality="quality" pins the user's choice
    lo_fgq_pin = nx.apply("88888", lo_fgq, fg_quality="quality")
    assert "VELA_FG_QUALITY=quality" in lo_fgq_pin
    assert "fg_quality=quality\n" in open(nx.live_fg_path("88888")).read()
    assert nx.status("88888")["fg_quality"] == "quality" and nx.status("88888")["fg_quality_pinned"] is True
    # Explicit fg_quality="fast" switches back to fast
    lo_fgf = nx.apply("88888", lo_fgq_pin, fg_quality="fast")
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

    # Smart fg_quality default on clean game without NPU upscaler -> "quality"; with npu_upscaler_active=True -> "fast"
    lo_fg_clean = nx.apply("88889", orig, fg=True)
    assert "VELA_FG_QUALITY=quality" in lo_fg_clean and nx.status("88889")["fg_quality"] == "quality"
    nx.apply("88889", lo_fg_clean, fg=False)
    lo_fg_opti = nx.apply("88890", orig, fg=True, npu_upscaler_active=True)
    assert "VELA_FG_QUALITY=fast" in lo_fg_opti and nx.status("88890")["fg_quality"] == "fast"
    nx.apply("88890", lo_fg_opti, fg=False)

    # Wave 3: Manual Source Resolution Override (sr_in_res)
    assert nx.status("88891")["sr_in_res"] == "auto"
    lo_ir0 = nx.apply("88891", orig, sr="cunny")
    assert "VELA_NPUSR_IN_RES=" not in lo_ir0
    assert "in_res=auto\n" in open(nx.live_sr_path("88891")).read()
    for ir in ("540p", "600p", "720p", "800p", "960p"):
        lo_ir0 = nx.apply("88891", lo_ir0, sr_in_res=ir)
        assert f"VELA_NPUSR_IN_RES={ir}" in lo_ir0, (ir, lo_ir0)
        assert f"in_res={ir}\n" in open(nx.live_sr_path("88891")).read()
        assert nx.status("88891")["sr_in_res"] == ir
    # Switching SR model preserves sr_in_res!
    lo_ir_sw = nx.apply("88891", lo_ir0, sr="qsr")
    assert "VELA_NPUSR_IN_RES=960p" in lo_ir_sw and nx.status("88891")["sr_in_res"] == "960p"
    os.remove(nx.live_sr_path("88891"))
    assert "88891" in nx.ensure_live()
    assert "in_res=960p\n" in open(nx.live_sr_path("88891")).read()
    # Returning to auto omits VELA_NPUSR_IN_RES token and writes in_res=auto
    lo_ir_auto = nx.apply("88891", lo_ir_sw, sr_in_res="auto")
    assert "VELA_NPUSR_IN_RES=" not in lo_ir_auto and "in_res=auto\n" in open(nx.live_sr_path("88891")).read()
    try:
        nx.apply("88891", lo_ir_auto, sr_in_res="1440p")
        raise AssertionError("expected ValueError for invalid sr_in_res")
    except ValueError:
        pass
    assert nx.apply("88891", lo_ir_auto, sr="off") == orig

    # Wave 3: fg_lowfps_guard persistence & live .ini
    assert nx.status("88892")["fg_lowfps_guard"] is True
    lo_lfg = nx.apply("88892", orig, fg=True)
    assert "lowfps_guard=1\n" in open(nx.live_fg_path("88892")).read()
    assert nx.status("88892")["fg_lowfps_guard"] is True
    lo_lfg = nx.apply("88892", lo_lfg, fg_lowfps_guard=False)
    assert "lowfps_guard=0\n" in open(nx.live_fg_path("88892")).read()
    assert nx.status("88892")["fg_lowfps_guard"] is False
    os.remove(nx.live_fg_path("88892"))
    assert "88892" in nx.ensure_live()
    assert "lowfps_guard=0\n" in open(nx.live_fg_path("88892")).read()
    assert nx.apply("88892", lo_lfg, fg=False) == orig

    # Wave 5: _graph_dirs() searches user_graph_dir (+ v79/v81) when graph_dir == npu.GRAPH_DIR
    import npu as _npu_mod
    nx_user_gd = npu_extra.NpuExtra(assets, home, settings, log=lambda *_: None,
                                    proc_net_unix=os.path.join(tmp, "no_proc"), graph_dir=_npu_mod.GRAPH_DIR,
                                    live_dir=live_dir, proc_root=proc_root)
    gdirs = nx_user_gd._graph_dirs()
    ug = _npu_mod.user_graph_dir(home)
    assert ug in gdirs and os.path.join(ug, "v79") in gdirs and os.path.join(ug, "v81") in gdirs, gdirs
    # Simulate RIFE 320 / 288x160 / 256x160 sockets listening in /proc/net/unix -> fg_rife_ready=True
    for rife_graph, rife_sock in (
        ("rife425_lite_320_pyr_gs16.bin", "fsr4npud_rife425_lite_320_pyr_gs16"),
        ("rife425_lite_288x160_pyr_gs16.bin", "fsr4npud_rife425_lite_288x160_pyr_gs16"),
        ("rife425_lite_256x160_pyr_gs16.bin", "fsr4npud_rife425_lite_256x160_pyr_gs16"),
    ):
        assert rife_graph in npu_extra.FG_FUSED_GRAPHS, rife_graph
        assert rife_sock in npu_extra.FG_FUSED_SOCKETS, rife_sock
        proc_rife = os.path.join(tmp, f"proc_net_unix_{rife_sock}")
        open(proc_rife, "w").write(
            "Num RefCount Protocol Flags Type St Inode Path\n"
            f"00000000: 00000002 00000000 00010000 0001 01 12345 @{rife_sock}\n"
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
