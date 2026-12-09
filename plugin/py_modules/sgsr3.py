"""SGSR 3 inside the game: our OptiScaler fork (Sloptiscaler + SGSR 3) put next to a Steam game's exe.

The game keeps its own DLSS / FSR 2+ / XeSS path; OptiScaler (loaded as dxgi.dll) takes those calls and runs SGSR 3
instead. What is installed into the exe folder:
  dxgi.dll                             our OptiScaler build (assets/sgsr3/OptiScaler.dll)
  OptiScaler.ini                       assets/sgsr3/OptiScaler.ini with the keys from ini_values()
  OptiScaler/plugins/OptiPatcher.asi   opens the DLSS input of UE games on a non-NVIDIA GPU without spoofing
  amd_fidelityfx_dx12.dll              FidelityFX SDK 1.1.4 (MIT): FSR 3.1 (live model "fsr3"), only when the game has none
                                       of its own (V10). NOFG (2026-11-15): no longer for frame generation (SGSR-FG is out)
  dittosr/amd_fidelityfx_upscaler_dx12.dll, dittosr/dittosr.ini
                                       DittoSR 0.5.4 (MIT): live model "dittosr" (0.8.23), with FSR 3
Everything that was there before is copied to <exe dir>/.upscale-sgsr3/backup first; state.json there lists what
existed, so disable() puts the old files back and removes the ones that were not there. OptiScaler.log written
while SGSR 3 was on is moved to the plugin's settings folder.

OptiScaler's own menu stays hidden (no shortcut keys, no splash): the plugin's panel is the interface.
Low latency (the game's Reflex -> fakenvapi -> LatencyFleX, all inside our OptiScaler) and the frame-rate limit are
ini keys; UE4's r.OneFrameThreadLag=0 is latency.py's.

Wine only loads a dxgi.dll from the game folder with WINEDLLOVERRIDES=dxgi=n,b; the algorithm (v1f is the DLL's
default, OPTI_SGSR3_V1CS=1 = v1, OPTI_SGSR3_STUDENT=1 = the student) are environment variables (NOFG: SGSR-FG's
OPTI_SGSRFG=1 is never written again; an older Vela's is taken out). All go into the game's Steam launch options. The frontend reads and writes those (SteamClient), this
module only computes the strings, so it stays testable.

Pure standard library: Decky's frozen Python has no html.parser etc.
"""
import errno
import hashlib
import json
import os
import re
import shutil
import time

import launchers
import launchopts
import learn
import velakit
import vela_launch
import npu
import presets
import profiles
import dxgi_quirks  # fgtest7: OptiScaler's DisableDxgiSpoofing quirk list (tools/gen_dxgi_quirks.py)

# v1f: SGSR 3 v1 rewritten for fp16 on Vulkan (fork patch 0005) with the HUD locks and the temporal box hp (0007);
# v1: the D3D12 compute v1 (patch 0003); student: the S4s4 network (0004)
ALGOS = ["v1f", "v1", "student"]
# OptiScaler [UpscaleRatio] override; "game" leaves the ratio to the quality mode picked in the game's menu
RATIOS = ["game", "1.5", "2.0", "2.25", "3.0"]
FPS_LIMITS = ["off", "30", "40"]
# "Smoothing" (0.3.3, the user's "too sharp, DLSS smooths more" from Control): fork environment per level, calibrated
# against DLSS M on Control / DRG / BMI captures.
# 0.4.0: the softness only on young history (OPTI_SGSR3_FRESH=<k>, report 31 S1), GPU replay against DLSS M
#: k 0.5 beats the global k0 0.5 of 0.3.3 everywhere
# (Control +0.23 / +0.38 dB over sharp, the global one +0.15 / +0.27; DRG +0.10 / +0.06), k 1 has DLSS M's stairs
# in Control (jag 0.99) at -0.3 dB. OPTI_SGSR3_SOFT = the global k0 of the v1f kernel (kernelbias * 2^-k0), kept
# for A/B.
SMOOTH = {"sharp": {}, "dlss": {"OPTI_SGSR3_FRESH": "0.5"}, "soft": {"OPTI_SGSR3_FRESH": "1.0"}}
SMOOTH_ENV_KEYS = ("OPTI_SGSR3_SOFT", "OPTI_SGSR3_FRESH")
# v1f switches of (fork 0007, one key each; set by game profiles, profiles.py "env"):
# SQ sqrt storage (dark flicker), FLOOR box floor, NCAP N <= 4 in motion, FRESH=<k> softness on young history only,
# DISOCC disocclusion from the previous depth (ghosting), QSTOCH stochastic history rounding
VF_ENV_KEYS = ("OPTI_SGSR3_SQ", "OPTI_SGSR3_FLOOR", "OPTI_SGSR3_NCAP", "OPTI_SGSR3_FRESH", "OPTI_SGSR3_DISOCC",
               "OPTI_SGSR3_QSTOCH")
# NOFG (owner 2026-11-15): no "fg" (SGSR-FG) any more: frame generation is out of Vela; an older Vela's stored "fg" is dropped
# (clean_opts) and OptiScaler.ini always gets FrameGen / OptiFG off. latency / fps: the 0.8.9 LL cleanup (main.py _llfg_off)
# mode / model / res: what the panel shows (Vela 0.4.0: Quality / Balanced / Speed, overrides in "advanced section");
# algo / ratio are what the fork gets, resolved from them by resolve_mode(). "custom": algo / ratio as given (an
# install of 0.3.x, whose state has no mode, keeps exactly what it had).
MODES = ["quality", "balance", "speed", "custom"]
MODELS = ["auto", "student", "v1f"]
RESES = ["auto"] + RATIOS
# Vela AI (the student) is the main model since 0.4.0 (Vela SR = v1f is its fallback and the choice of game profiles
# where it is better): the mode only picks the render size. Student on the console: 1.9 ms a 540p frame.
MODE_CONFIG = {"quality": ("student", "1.5"), "balance": ("student", "2.0"), "speed": ("student", "2.25")}
DEFAULT_OPTS = {"algo": "student", "ratio": "2.0", "latency": False, "fps": "off", "smooth": "dlss",
                "mode": "balance", "model": "auto", "res": "auto"}


def resolve_mode(opts, appid=None):
    """algo / ratio from the panel's mode, its overrides and the game's profile (profiles.py)."""
    out = dict(opts)
    mode = out.get("mode", "custom")
    if mode not in MODE_CONFIG:
        return out
    algo, ratio = profiles.mode_config(appid, mode, MODE_CONFIG[mode])
    out["algo"] = algo if out.get("model", "auto") == "auto" else out["model"]
    out["ratio"] = ratio if out.get("res", "auto") == "auto" else out["res"]
    return out

STATE_DIR = ".upscale-sgsr3"
# the FidelityFX SDK DX12 DLL: FSR 3.1 (live "fsr3") and, with AMD's driver library, the FFX backend's FSR 4 (FSR4_READY off).
# Named FG_DLL until NOFG (it came with SGSR-FG in 0.4.x); frame generation no longer installs it
FFX_DLL = "amd_fidelityfx_dx12.dll"
# 0.5.2: FSR 4 as a Vela live model (the fork's FFX backend): AMD's driver FidelityFX library, which the user puts on
# the console (not in the repository: an AMD driver file); with it and FFX_DLL in the game folder OptiScaler finds the
# FSR 4 provider and runs its INT8 model ([FSR] Fsr4ForceModel=2). Off: AMD's driver library gives the Adreno FSR 3.1
# only, the SDK 4.1.2 upscaler offers 3.1.6 / 2.3.4 (29.10); kept so old installs get their files back
AMDXC = "amdxcffx64.dll"
AMDXC_DIR = "homebrew/data/upscale/amd"
FSR4_READY = False
# 0.6.0: FSR 4.1.1 VK INT8 -- the fsr4vk provider (github.com/dvj5411/fsr4vk, GPLv3, AMD model payloads MIT), built by
# Vela from source (tools/build_fsr4vk.sh), runs inside our SGSR 3 on vkd3d-proton's device (Fsr4VkBridge.h)
FSR4VK = "amd_fidelityfx_upscaler_vk.dll"
# 0.8.2: FSR 3.1 as a live model (live "fsr3", fork patch 0014): OptiScaler's FFX backend loads
# amd_fidelityfx_dx12.dll from the exe folder and takes its newest 3.x upscaler (SDK 1.1.4: FSR 3.1.4). The live switch
# needs the DLL there before the game starts, so with a fork that has 0014 (VERSION.json "fsr3_live") ours goes in
# whenever the game has none of its own; a game's own copy stays (its FSR 3.1 runs)
# DITTO (0.8.23, owner 2026-11-22 «Дито добавляй в основу»): DittoSR 0.5.4 (github.com/Vancete/DittoSR, MIT), a FidelityFX-API
# upscaler, is the live model "dittosr" next to FSR 3. The fork loads it from OptiScaler's own folder (the exe folder / the kit's
# files/): dittosr/amd_fidelityfx_upscaler_dx12.dll (DittoSR's build/amd_fidelityfx_dx12.dll renamed) with its settings
# dittosr/dittosr.ini beside it; it cannot load it -> FSR 3 runs and the log says "Vela live: dittosr cannot run ... instead".
# Both files go in whenever FSR 3 can be a model (fsr3_available) and the plugin carries them (assets/sgsr3/dittosr/)
DITTO_DIR = "dittosr"
DITTO_DLL = DITTO_DIR + "/amd_fidelityfx_upscaler_dx12.dll"
DITTO_INI = DITTO_DIR + "/dittosr.ini"
DITTO_FILES = (DITTO_DLL, DITTO_INI)
# VK1 (fork patch 0040): FSR 3.1 in a native Vulkan game -- AMD's amd_fidelityfx_vk.dll from the same FidelityFX SDK 1.1.4
# release as FFX_DLL (PrebuiltSignedDLL/, md5 9718fd774c61be1af6af411cf65394cd); the fork's Vulkan FFX backend loads it from
# the exe folder. DittoSR on Vulkan needs no file of its own: the fork loads the same dittosr/ DLL (one binary for both APIs).
# Goes in with FSR 3 (fsr3_available) when the plugin carries it; a game's own copy stays (its FSR 3.1 VK input)
FFXVK_DLL = "amd_fidelityfx_vk.dll"
INSTALLED = ["dxgi.dll", "OptiScaler.ini", "OptiScaler/plugins/OptiPatcher.asi", FFX_DLL, AMDXC, FSR4VK, DITTO_DLL, DITTO_INI,
             FFXVK_DLL]
OPTIONAL = {FFX_DLL, AMDXC, FSR4VK, DITTO_DLL, DITTO_INI, FFXVK_DLL}  # only while FSR 3 / FSR 4 / DittoSR needs them; otherwise what the game had stays
RUNTIME = ["OptiScaler.log"]          # written by OptiScaler while the game runs
ASSET_OF = {"dxgi.dll": "OptiScaler.dll", "OptiScaler/plugins/OptiPatcher.asi": "OptiPatcher.asi", FFX_DLL: FFX_DLL,
            DITTO_DLL: DITTO_DLL, DITTO_INI: DITTO_INI, FFXVK_DLL: FFXVK_DLL}
# folders Vela may create in a copy setup (removed again on Off when empty)
OUR_DIRS = ("OptiScaler", "OptiScaler/plugins", DITTO_DIR)
REQUIRED_ASSETS = ("OptiScaler.dll", "OptiScaler.ini", "OptiPatcher.asi")
# 0.4.7: games whose FSR 2 is built into the exe (Resident Evil 4): our own interceptor instead of OptiScaler
#, assets/staticfsr/dxgi.dll, no ini; profiles.py "static_fsr2". Its log next to the exe.
STATIC_ASSETS = "staticfsr"
# 0.8.3-re: the interceptor runs FSR 4.1 (fsr4vk provider) and FSR 3.1 (FidelityFX SDK DX12 DLL) too, on the
# panel's live model: both go next to it while the plugin carries them (OPTIONAL: the game's own copy is backed up)
STATIC_INSTALLED = ["dxgi.dll", FSR4VK, FFX_DLL]
# 0.8.11: interceptor builds earlier plugin versions shipped as assets/staticfsr/dxgi.dll (md5 of every Vela zip and
# worktree on the dev machine: 0.7.0 8791a3bf, 0.8.3-re c1b336a4, 0.8.4..0.8.10 55096b0c). An install from 0.8.11 on
# records its own hash in the state (dxgi_md5); this list is for installs made before that
# 0.8.15: + 0.8.13 / 0.8.14 532ca224 (a later build, in both zips), so the 0.8.15 interceptor replaces it even with no state
# 0.8.16: + 0.8.15 / 0.8.16 427567f6 (CF build), so the Fast-aware interceptor (model fsr4fast) replaces it the same way
OLD_STATIC_DXGI = frozenset({"8791a3bfaff0b1fad39d7a02294ebfe7", "c1b336a49d7fe0f3fc2b7a8f8b47cc4e",
                             "55096b0ce856e580c8a0ec5b12db0a02", "532ca224529ff73501dfc78164247341",
                             "427567f6d2c7abe12ca170f7bf603814"})
STATIC_RUNTIME = ["sgsr3intercept.log"]
# 0.8.15: the launch options no longer carry VELA_FSR2_ALGO (0.8.13 and 0.8.14 wrote "=ai" after Vela AI had left: the
# interceptor ignores it, the live file / its default fsr4 name the model). A game set up before has it in Steam's options
# and in the states of sgsr3 / npu; drop_legacy_env takes it out of any launch-options text
LEGACY_ENV = re.compile(r"(?<!\S)VELA_FSR2_ALGO=\S*")


# The one Vela AI setting for every game: the current sample's weight w <= amax, a function of the upscale ratio
# alone (0.4.13), the formula the Vela AI training uses: amax = min(0.9, 0.6 (2 / r)^2.2) -- x1.5 0.9, x2 0.6 (0.4.11,
# 8 game captures vs DLSS M), x2.25 0.463, x3 0.246 (fewer render samples per display pixel; RE4 x3 at 0.25: grain
# 92 -> 67, flicker 16.9 -> 12.1;. Future recipes bake it into their resolve; for L6acw the
# same formula sits in the fork (SGSR3Feature_Dx12, from the real sizes when OPTI_SGSR3_AMAX is not given). The plugin
# passes the value for the ratio it knows: OPTI_SGSR3_AMAX for the fork's modes, VELA_AMAX for the FSR 2 interceptor
# (its ratio is the game's FSR 2 mode: taken from the interceptor's last calibration, x2 before the first run)
# OFF for now (coordinator, 26.10): against DLSS M the formula loses with L6acw, which was trained without the cap
# (x3 -0.95 dB, x1.5 worse in every metric; 0.4.13) -- amax stays 0.6 as in 0.4.11 / 0.4.12. One switch turns it
# on (here and AMAX_BY_RATIO in the fork's SGSR3Feature_Dx12.h), for a model trained with it; the cap C <= 0.6
AMAX_BY_RATIO = False
AMAX_C, AMAX_K, AMAX_P = 0.6, 0.6, 2.2
# with the formula off: 0.4.14's Vela AI (S4s4P2b) limits the current sample inside (alpha = 0.75 pp.x), so no extra
# cut in the fork (its AMAX_FIXED = 0, no key). The FSR 2 interceptor carries P2b too since 0.4.15 (its SPIR-V header
# is built into the DLL; 0.4.14 had L6acw there with 0.6): no VELA_AMAX, one setting for every game
AMAX_FIXED = 0.0
STATIC_AMAX_FIXED = 0.0


def amax_for(ratio, fixed=AMAX_FIXED):
    if not AMAX_BY_RATIO:
        return fixed
    r = max(float(ratio), 1.0)
    return round(min(AMAX_C, AMAX_K * (2.0 / r) ** AMAX_P), 3)


def amax_str(ratio, fixed=AMAX_FIXED):
    return f"{amax_for(ratio, fixed):g}"


def static_env(cfg, ratio=None):
    """Launch keys of the interceptor: replace the game's FSR 2 by Vela, no frame snapshots. No model key: the panel's live
    file names the model, the interceptor's own default (FSR 4) runs until it exists (0.8.15: no VELA_FSR2_ALGO=ai)."""
    a = amax_str(ratio or 2.0, STATIC_AMAX_FIXED)
    return ["VELA_FSR2=replace", "RECON_LEVEL=1"] + ([f"VELA_AMAX={a}"] if float(a) > 0 else []) + \
        list(cfg.get("env", ()))  # amax 0: the interceptor's own (none)


def drop_legacy_env(options):
    """Launch options (or None) without VELA_FSR2_ALGO=...; everything else exactly as it was (0.8.17: the spacing too)."""
    if not options or not LEGACY_ENV.search(options):
        return options
    old = [t for t in launchopts.words(options) if LEGACY_ENV.fullmatch(t)]
    return launchopts.remove(options, {"env": old}) if old else options


_RX_VAMAX = re.compile(r"(?:^|\s)(?:VELA|OPTI_SGSR3)_AMAX=([0-9.]+)")


def log_ratio(summary):
    """display / render width of the interceptor's last calibration, None without one."""
    try:
        return int(summary["output"].split("x")[0]) / int(summary["render"].split("x")[0])
    except (TypeError, KeyError, ValueError, ZeroDivisionError, AttributeError):
        return None


_RX_CAL = re.compile(r"vela: calibration ok:.*?render (\d+)x(\d+).*?display (\d+)x(\d+)")
# 0.8.3-re: which model made the interceptor's frames (the last line wins), what the live file asked for
_RX_SRUNS = re.compile(r"vela: model (\w+) runs")
_RX_SWANT = re.compile(r"vela: live \([^\n]*?\): model (\S+)")
# 0.8.13: sgsr2 = SGSR 2 inside the interceptor
# 0.8.13: fsr2 = the game's own FSR 2 (a model that cannot run here, or a key the DLL does not offer)
# 0.8.15: FSR 4 Lite left Vela. The parsers stay tolerant of the Lite lines an older run (or a dormant Lite path of the DLLs)
# wrote: a Lite model / label is FSR 4 (a lighter FSR 4.1 network), its size line is a refusal like any other, "lossy" is gone.
STATIC_MODE = {"ai": "student", "sr": "v1f", "fsr4": "fsr4", "fsr4fast": "fsr4fast", "fsr4lite": "fsr4", "fsr3": "fsr3", "sgsr2": "sgsr2",
               "fsr2": "fsr2"}
_RX_FRAMES = re.compile(r"frames by Vela (\d+)")
# 0.8.13 (RS d23aa8e): an old / unknown live key -> "vela: model 'ai' is not offered (models: ...) -- the game's FSR 2 runs",
# then the live line says "model fsr2"
_RX_SNOTOFF = re.compile(r"vela: model '([^'\n]*)' is not offered")
# 0.8.13: the 10 s fps line names what ran: "fps 39.4 (presents 395 in 10.0 s; frames by Vela 395), SGSR 2 GPU
# 1.60 ms" / ", FSR 3.1" / ", the game's FSR 2" (0.8.12 and older: no suffix, or a wrong "Vela AI GPU" while FSR 3.1 ran)
_RX_SFPS = re.compile(r"fps ([\d.]+) \(presents \d+ in [\d.]+ s; frames by Vela (\d+)\)(?:, ([^\r\n]+?)(?: GPU ([\d.]+) ms)?)?\r?$",
                      re.M)
STATIC_LABEL = {"FSR 4": "fsr4", "FSR 4 Fast": "fsr4fast", "FSR 4 Lite": "fsr4", "FSR 3.1": "fsr3", "SGSR 2": "sgsr2", "the game's FSR 2": "fsr2"}
STATIC_MODELS = ("fsr4", "fsr4fast", "fsr3", "sgsr2")


def static_log_summary(path, since=0.0):
    """What the interceptor did in the last run (sgsr3intercept.log): calibration, which Vela, frames it made."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_mtime < since:
        return None
    with open(path, "rb") as f:
        if st.st_size > LOG_TAIL:
            f.seek(st.st_size - LOG_TAIL)
        text = f.read().decode("utf-8", "replace")
    cal = _RX_CAL.findall(text)
    fpsl = list(_RX_SFPS.finditer(text))
    frames = [int(n) for n in _RX_FRAMES.findall(text)]
    ai, sr = "Vela AI ready" in text, "Vela SR ready" in text
    wants = list(_RX_SWANT.finditer(text))
    want = wants[-1].group(1) if wants else None
    want = presets.RETIRED_MODELS.get(want, want)
    seg_at = wants[-1].start() if wants else 0
    # 0.8.13: the key the live file had when the DLL does not offer it (the line right before its "model fsr2" live line)
    offs = [m for m in _RX_SNOTOFF.finditer(text, wants[-2].end() if len(wants) > 1 else 0) if m.start() < seg_at] \
        if want == "fsr2" else []
    not_offered = offs[-1].group(1) if offs else None
    if offs:
        seg_at = offs[-1].start()
    seg = text[seg_at:]
    # which model made the frames: the last "vela: model X runs" since the last live change; none yet: the newest fps
    # line's label (0.8.13 DLL: names the model that ran); else the last run line of the whole log (older DLLs, or the
    # first frame of a switch not there yet: the old model still runs, the panel says "switching")
    runs = _RX_SRUNS.findall(seg)
    fps_seg = [m for m in fpsl if m.start() >= seg_at]
    if runs:
        mode = STATIC_MODE.get(runs[-1])
    elif fps_seg and STATIC_LABEL.get(fps_seg[-1].group(3) or ""):
        mode = STATIC_LABEL[fps_seg[-1].group(3)]
    else:
        allruns = _RX_SRUNS.findall(text)
        mode = STATIC_MODE.get(allruns[-1]) if allruns else "student" if ai else "v1f" if sr else None
    made = bool(frames) and frames[-1] > 0 and mode != "fsr2"
    refused = any(k in seg for k in ("is not available here", "frame failed", "FSR 4.1 Lite runs only "))
    # 0.8.13: the chosen model did not run -> "model fsr2 runs ... (the game's own FSR 2)"
    to_fsr2 = want in STATIC_MODELS and mode == "fsr2"
    fsr4 = _RX_FSR4.findall(seg)
    jit = "not_fsr2" if "is not FSR 2's Halton sequence" in text else "locked" if "jitter locked" in seg else \
        "waiting" if want in STATIC_MODELS else None
    last_fps = fpsl[-1] if fpsl else None
    return {"time": st.st_mtime, "sgsr3": made, "calibrated": bool(cal),
            "render": f"{cal[-1][0]}x{cal[-1][1]}" if cal else None,
            "output": f"{cal[-1][2]}x{cal[-1][3]}" if cal else None,
            "mode": mode, "frames": frames[-1] if frames else 0,
            "fsr4_version": fsr4[-1][0] if mode in presets.FSR4_MODELS and fsr4 else None,
            "fsr3_version": "3.1" if mode == "fsr3" else None,
            "fsr4_fallback": "failed" if want in presets.FSR4_MODELS and mode not in presets.FSR4_MODELS and (refused or to_fsr2) else None,
            "fsr4_why": fsr4_why(seg) if want in presets.FSR4_MODELS and mode not in presets.FSR4_MODELS and (refused or to_fsr2)
            else None,
            "fsr3_fallback": "failed" if want == "fsr3" and mode != "fsr3" and (refused or to_fsr2) else None,
            "sgsr2_fallback": "failed" if want == "sgsr2" and mode != "sgsr2" and (refused or to_fsr2) else None,
            "not_offered": not_offered,
            "fps": float(last_fps.group(1)) if last_fps else None,
            "fps_model": STATIC_LABEL.get(last_fps.group(3) or "", last_fps.group(3)) if last_fps else None,
            "gpu_ms": float(last_fps.group(4)) if last_fps and last_fps.group(4) else None,
            "jitter": jit, "npu": npu.parse_fork(seg),
            "hp": False, "lines2": False, "student_fallback": False, "v1f_fallback": False,
            "low_latency": None, "errors": len(re.findall(r"failed|error", text, re.I))}

DEFAULT_PROXY_DLL = "dxgi.dll"
# Exact proxy DLL names supported by OptiScaler's CheckWorkingMode() (dllmain.cpp).
PROXY_DLLS = ("dxgi.dll", "version.dll", "winmm.dll", "dbghelp.dll", "wininet.dll", "winhttp.dll", "d3d12.dll")
# 0.16.0..0.16.2 offered dinput8.dll, which OptiScaler does not support: keep its token in OUR_TOKENS for clean removal.
_LEGACY_PROXY_OVERRIDE_TOKENS = ('WINEDLLOVERRIDES="dinput8=n,b"',)


def dll_override_token(proxy_dll=DEFAULT_PROXY_DLL):
    """WINEDLLOVERRIDES token for the chosen OptiScaler proxy DLL (default: dxgi.dll)."""
    name = str(proxy_dll or DEFAULT_PROXY_DLL).strip().lower()
    if name not in PROXY_DLLS:
        name = DEFAULT_PROXY_DLL
    stem = name[:-4] if name.endswith(".dll") else name
    return f'WINEDLLOVERRIDES="{stem}=n,b"'


DLL_OVERRIDE = dll_override_token(DEFAULT_PROXY_DLL)
PROXY_OVERRIDE_TOKENS = tuple(dll_override_token(d) for d in PROXY_DLLS)
STUDENT_ENV = "OPTI_SGSR3_STUDENT=1"
V1_ENV = "OPTI_SGSR3_V1CS=1"
# NOFG: SGSR-FG's token (0.4.x .. 0.8.8) and Turnip's preemption flag that came with it (0.4.11 .. 0.4.15): never written, still
# taken off (OUR_TOKENS) when an older Vela left them in a game's options
FG_ENV = "OPTI_SGSRFG=1"
FG_TU_ENV = "TU_AUTOTUNE_FLAGS=preempt_optimize"
ALGO_ENV = {"v1f": None, "v1": V1_ENV, "student": None}
OUR_TOKENS = PROXY_OVERRIDE_TOKENS + _LEGACY_PROXY_OVERRIDE_TOKENS + (STUDENT_ENV, V1_ENV, FG_ENV, FG_TU_ENV) + profiles.ENV_TOKENS + profiles.EXTRA_ENV_TOKENS
DX12_ARG = "-dx12"
# 0.8.17: the panel could not read Steam's launch options: nothing is set up or undone on a guess
NOT_READ = "Steam did not give this game's launch options, nothing was changed: try again"
# 0.8.15: Bright Memory: Infinite (1178830): a game's own Steam launch entries (appinfo: config/launch/<n>/
# arguments) may pass their own API flag ("StartGame（DX11）" = -dx11, another = -dx12); our -dx12 on top of the DX11 entry made UE
# exit with "-d3d12, -d3d11, -vulkan, and -opengl are mutually exclusive". Such a game gets no -dx12 from Vela: the player picks
# the DX12 entry when Steam asks (the panel says so).
_RX_API_ARG = re.compile(rb"(?<![\w-])-(dx11|dx12|d3d11|d3d12|vulkan|opengl)(?![\w-])", re.I)
_APPINFO_MAGICS = (0x07564427, 0x07564428, 0x07564429)
_appinfo_cache = {}


def _appinfo_paths(home, roots=None):
    roots = roots or [os.path.join(home, ".local/share/Steam"), os.path.join(home, ".steam/steam")]
    return [os.path.join(root, "appcache", "appinfo.vdf") for root in roots]


def _appinfo_entry(path, want):
    """(magic, the app's bytes, offset of the key string table or None) for appid want; None when the file has no such
    app. File: magic u32, universe u32 (v29: + string table offset i64), then per app: appid u32, size u32, size bytes;
    appid 0 ends the list. OSError goes to the caller."""
    with open(path, "rb") as f:
        head = f.read(8)
        magic = int.from_bytes(head[:4], "little") if len(head) == 8 else 0
        if magic not in _APPINFO_MAGICS:
            return None
        table = None
        if magic == 0x07564429:
            table = int.from_bytes(f.read(8), "little", signed=True)
        while True:
            h = f.read(8)
            if len(h) < 8:
                return None
            a, size = int.from_bytes(h[:4], "little"), int.from_bytes(h[4:], "little")
            if a == 0:
                return None
            if a == want:
                return magic, f.read(size), table
            f.seek(size, 1)


def appinfo_api_args(home, appid, roots=None):
    """The API flags the game's own Steam launch entries pass ({"-dx11", "-dx12"}), read from Steam's appcache/appinfo.vdf
    (the entry's strings are inline in any version). Empty: none or not readable. Cached per (file, mtime)."""
    want = int(appid) if str(appid).isdigit() else -1
    for path in _appinfo_paths(home, roots):
        try:
            mt = os.stat(path).st_mtime
        except OSError:
            continue
        key = (path, mt, want)
        if key in _appinfo_cache:
            return set(_appinfo_cache[key])
        found = set()
        try:
            hit = _appinfo_entry(path, want)
            if hit:
                found = {"-" + m.group(1).lower().decode() for m in _RX_API_ARG.finditer(hit[1])}
        except OSError:
            found = set()
        _appinfo_cache[key] = set(found)
        return found
    return set()


# 0.8.19: what Steam itself records about a game's anti-cheat, from the same appinfo.vdf. Read on two real files (an
# armadaOS console's and a Windows PC's, Steam of 2026-11, about 500 apps each):
#   extended/anti_cheat_support_url        the anti-cheat's ban / support page (EasyAntiCheat games: www.easy.ac/...)
#   */steam_deck_compatibility/.../token   Valve's review result "#SteamDeckVerified_TestResult_UnsupportedAntiCheat..."
#   config/launch/<n>/executable           the anti-cheat's own launcher (EAAntiCheat.GameServiceLauncher.exe, ...)
APPINFO_HEADER = 60  # per app before the key-values: infostate, last updated, PICS token, SHA-1, change number, SHA-1
ANTICHEAT_GENERIC = "anti-cheat"
_anticheat_cache = {}


def _appinfo_strings(blob, magic, path, table_off):
    """[(lower-case key path, value)] of the string values in one app's binary key-values. v29 keys are indexes into the
    string table at table_off; v28 keys are inline. Anything malformed ends the walk (what was read so far is kept)."""
    table = None
    if magic == 0x07564429:
        with open(path, "rb") as f:
            f.seek(table_off)
            data = f.read()
        count = int.from_bytes(data[:4], "little")
        table = data[4:].split(b"\0")[:count]
    out, stack, p, b = [], [], APPINFO_HEADER, blob
    try:
        while p < len(b):
            t = b[p]
            p += 1
            if t == 8:
                if not stack:
                    break
                stack.pop()
                continue
            if table is not None:
                key = table[int.from_bytes(b[p:p + 4], "little", signed=True)]
                p += 4
            else:
                e = b.index(b"\0", p)
                key, p = b[p:e], e + 1
            key = key.decode("utf-8", "replace").lower()
            if t == 0:
                stack.append(key)
            elif t == 1:
                e = b.index(b"\0", p)
                out.append(("/".join(stack + [key]), b[p:e].decode("utf-8", "replace")))
                p = e + 1
            elif t in (2, 3):
                p += 4
            elif t in (7, 10):
                p += 8
            else:
                break
    except (IndexError, ValueError):
        pass
    return out


def appinfo_anticheat(home, appid, roots=None):
    """The anti-cheat Steam's appinfo.vdf names for the game: a set of labels ("EasyAntiCheat", "EA AntiCheat", ...,
    or ANTICHEAT_GENERIC when Steam does not say which). Empty: none, or the file is not readable. Cached per (file,
    mtime)."""
    want = int(appid) if str(appid).isdigit() else -1
    for path in _appinfo_paths(home, roots):
        try:
            mt = os.stat(path).st_mtime
        except OSError:
            continue
        key = (path, mt, want)
        if key in _anticheat_cache:
            return set(_anticheat_cache[key])
        found = set()
        try:
            hit = _appinfo_entry(path, want)
            kvs = _appinfo_strings(hit[1], hit[0], path, hit[2]) if hit else []
        except (OSError, ValueError):
            kvs = []
        for k, v in kvs:
            low = v.lower()
            if k.endswith("extended/anti_cheat_support_url") and low.strip():
                found.add("EasyAntiCheat" if "easy.ac/" in low else ANTICHEAT_GENERIC)
            elif "_compatibility/" in k and k.endswith("/token") and "_testresult_unsupportedanticheat" in low:
                found.add(ANTICHEAT_GENERIC)
            elif "/launch/" in k and k.endswith("/executable"):
                name = low.replace("\\", "/").rsplit("/", 1)[-1]
                found |= {label for m, label in ANTICHEAT_MARKERS.items() if m in name}
        _anticheat_cache[key] = set(found)
        return found
    return set()


def anticheat_labels(found, from_steam=()):
    """scan()["anticheat"]: the anti-cheat found in the game folder and in Steam's appinfo (a named one replaces the
    generic label). At most 4."""
    out = sorted(set(found) | set(from_steam))
    if len(out) > 1 and ANTICHEAT_GENERIC in out:
        out.remove(ANTICHEAT_GENERIC)
    return out[:4]


def has_dx12_entry(args):
    return bool({"-dx12", "-d3d12"} & set(args or ()))


# a standalone API flag in launch options (Steam puts the options' tokens after %command% on the game's command line)
_RX_API_TOKEN = re.compile(r"(?<!\S)(?:-(?:dx12|d3d12|dx11|d3d11|vulkan|force-vulkan|opengl|gl)|--vulkan)(?!\S)", re.I)


def has_api_flag(options):
    return isinstance(options, str) and bool(_RX_API_TOKEN.search(options))


def drop_api_flags(options):
    """Options without a standalone -dx12 / -d3d12 / -dx11 / -d3d11. None stays None. 0.8.17: no longer used on Steam's
    options (it took the player's own flag too); Vela takes out only the -dx12 it added (launchopts record)."""
    if not isinstance(options, str):
        return options
    return re.sub(r"\s+", " ", _RX_API_TOKEN.sub(" ", options)).strip()


# marker of the Decky OptiScaler plugin's own install in the game folder: ours takes its place while on
OTHER_OPTISCALER = ".optiscaler.json"

# the game's own temporal upscalers OptiScaler can take over (file name in the game folder -> label)
INPUT_LIBS = {
    "nvngx_dlss.dll": "DLSS", "sl.dlss.dll": "DLSS", "nvunityplugin.dll": "DLSS",
    "libxess.dll": "XeSS", "libxess_dx11.dll": "XeSS", "xess_dx11.dll": "XeSS",
    "ffx_fsr2_api_x64.dll": "FSR 2", "ffx_fsr2_api_dx12_x64.dll": "FSR 2", "ffx_fsr2_api_dx11_x64.dll": "FSR 2",
    "ffx_fsr3upscaler_x64.dll": "FSR 3", "ffx_fsr3_x64.dll": "FSR 3",
    "amd_fidelityfx_dx12.dll": "FSR 3.1", "amd_fidelityfx_upscaler_dx12.dll": "FSR 3.1", "amd_fidelityfx_dx11.dll": "FSR 3.1",
    # VK1: the Vulkan builds of the same inputs
    "amd_fidelityfx_vk.dll": "FSR 3.1", "ffx_fsr2_api_vk_x64.dll": "FSR 2",
}
# name fragment of a file or folder -> anti-cheat
ANTICHEAT_MARKERS = {"easyanticheat": "EasyAntiCheat", "start_protected_game": "EasyAntiCheat",
                     "eac_launcher": "EasyAntiCheat", "battleye": "BattlEye", "beservice": "BattlEye",
                     "xigncode": "XIGNCODE", "nprotect": "nProtect", "gameguard": "nProtect GameGuard",
                     "gamemon": "nProtect GameGuard", "randgrid": "RICOCHET",
                     "denuvo-anti-cheat": "Denuvo Anti-Cheat", "denuvo_anti_cheat": "Denuvo Anti-Cheat",
                     "mhyprot": "HoYoKProtect", "hoyokprotect": "HoYoKProtect",
                     "blackcipher": "BlackCipher", "ngclient": "Nexon Game Security",
                     "javelin": "EA Javelin", "pbsvc": "PunkBuster", "pbcl": "PunkBuster", "pbag": "PunkBuster",
                     "vanguard": "Vanguard", "equ8": "EQU8",
                     "anticheatexpert": "ACE", "ace-base": "ACE",
                     # EA AntiCheat: EAAntiCheat.GameServiceLauncher.exe / EAAntiCheat.Installer.exe (in Apex Legends'
                     # Steam launch entries)
                     "eaanticheat": "EA AntiCheat"}
# online games whose anti-cheat is not visible in the install folder (or only after an update)
ANTICHEAT_APPIDS = {"393380": "Squad", "578080": "PUBG", "1172470": "Apex Legends", "252490": "Rust",
                    "359550": "Rainbow Six Siege", "230410": "Warframe", "1665460": "eFootball",
                    "553850": "Helldivers 2", "1938090": "Call of Duty", "2073850": "THE FINALS",
                    "2767030": "Marvel Rivals", "1085660": "Destiny 2", "1599340": "Lost Ark"}
SKIP_DIRS = {"_commonredist", "commonredist", "redist", "directx", "dotnet", "vcredist", "__installer",
             "installer", "crashreportclient", "_backup", "backup", "saves", STATE_DIR}
SKIP_EXE = re.compile(r"(unins|setup|vcredist|dxsetup|dotnet|redist|crash|report|easyanticheat|battleye|beservice"
                      r"|anticheat|helper|launcher|start_protected_game|ue4prereq|ueprereq|7z|python)", re.I)
MAX_ENTRIES = 60000
MAX_DEPTH = 10                  # UE plugins: Engine/Plugins/Runtime/Nvidia/DLSS/Binaries/ThirdParty/Win64
LOG_TAIL = 2 * 1024 * 1024


# ---- Steam library ------------------------------------------------------------------------------------------

_VDF_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])')


def parse_vdf(text):
    root, stack, pending = {}, [], None
    stack.append(root)
    for m in _VDF_TOKEN.finditer(text):
        quoted, brace = m.group(1), m.group(2)
        if brace == "{":
            child = {}
            if pending is not None:
                stack[-1][pending] = child
                pending = None
            stack.append(child)
        elif brace == "}":
            if len(stack) > 1:
                stack.pop()
        else:
            val = quoted.replace("\\\\", "\\").replace('\\"', '"')
            if pending is None:
                pending = val
            else:
                stack[-1][pending] = val
                pending = None
    return root


def steam_libraries(home):
    """Every Steam library folder (the one with steamapps/), main install first."""
    libs = []

    def add(p):
        try:
            real = os.path.realpath(p)
        except OSError:
            return
        if os.path.isdir(os.path.join(real, "steamapps")) and real not in libs:
            libs.append(real)

    roots = [os.path.join(home, ".local/share/Steam"), os.path.join(home, ".steam/steam")]
    for root in roots:
        add(root)
    for root in roots:
        for vdf in (os.path.join(root, "steamapps", "libraryfolders.vdf"), os.path.join(root, "config", "libraryfolders.vdf")):
            try:
                with open(vdf, encoding="utf-8", errors="replace") as f:
                    data = parse_vdf(f.read())
            except OSError:
                continue
            for entry in (data.get("libraryfolders") or {}).values():
                if isinstance(entry, dict) and entry.get("path"):
                    add(entry["path"])
    return libs


def find_install(home, appid):
    """(install dir, game name) from appmanifest_<appid>.acf, or (None, None)."""
    for lib in steam_libraries(home):
        acf = os.path.join(lib, "steamapps", f"appmanifest_{appid}.acf")
        try:
            with open(acf, encoding="utf-8", errors="replace") as f:
                st = parse_vdf(f.read()).get("AppState") or {}
        except OSError:
            continue
        inst = st.get("installdir")
        path = os.path.join(lib, "steamapps", "common", inst) if inst else None
        if path and os.path.isdir(path):
            return path, st.get("name") or ""
    if is_shortcut(appid):
        root, name, windows = shortcut_install(home, appid)
        return (root, name) if windows else (None, None)
    return None, None


# ---- non-Steam shortcuts (0.8.22) ---------------------------------------------------------------------------------
# A game added with "Add a Non-Steam Game" (a GOG or itch copy, an exe from a card) has no appmanifest: Steam keeps it in
# <Steam>/userdata/<user>/config/shortcuts.vdf, binary VDF, with its appid, exe and Start In folder.

def is_shortcut(appid):
    """A non-Steam shortcut's appid has the top bit set: at least 2^31 (negative when read as a signed number)."""
    try:
        n = int(appid)
    except (TypeError, ValueError):
        return False
    return n >= 2 ** 31 or n < 0


def parse_binary_vdf(data):
    """Steam's binary KeyValues (shortcuts.vdf): 0x00 map, 0x01 string, 0x02 int32, 0x07 uint64, 0x08 end. A cut file
    gives what was read before the cut."""
    pos = 0

    def cstr():
        nonlocal pos
        end = data.index(b"\x00", pos)
        s = data[pos:end].decode("utf-8", "replace")
        pos = end + 1
        return s

    def read_map():
        nonlocal pos
        out = {}
        while pos < len(data):
            t = data[pos]
            pos += 1
            if t == 0x08:
                return out
            key = cstr()
            if t == 0x00:
                out[key] = read_map()
            elif t == 0x01:
                out[key] = cstr()
            elif t == 0x02:
                out[key] = int.from_bytes(data[pos:pos + 4], "little", signed=True)
                pos += 4
            elif t == 0x07:
                out[key] = int.from_bytes(data[pos:pos + 8], "little")
                pos += 8
            else:
                raise ValueError(f"binary vdf: type {t} at {pos - 1}")
        return out

    try:
        return read_map()
    except (ValueError, IndexError):
        return {}


def _unquote(s):
    s = (s or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s


def shortcuts(home):
    """Every non-Steam shortcut of every Steam user on the device: [{"appid", "name", "exe", "start_dir"}]."""
    out, seen = [], set()
    for root in (os.path.join(home, ".local/share/Steam"), os.path.join(home, ".steam/steam")):
        try:
            real = os.path.realpath(root)
            users = sorted(os.listdir(os.path.join(real, "userdata")))
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        for user in users:
            try:
                with open(os.path.join(real, "userdata", user, "config", "shortcuts.vdf"), "rb") as f:
                    data = parse_binary_vdf(f.read())
            except OSError:
                continue
            for e in (data.get("shortcuts") or {}).values():
                if not isinstance(e, dict):
                    continue
                low = {k.lower(): v for k, v in e.items()}
                if not isinstance(low.get("appid"), int):
                    continue
                out.append({"appid": str(low["appid"] & 0xFFFFFFFF), "name": str(low.get("appname") or ""),
                            "exe": _unquote(low.get("exe")), "start_dir": _unquote(low.get("startdir")),
                            "options": str(low.get("launchoptions") or "")})
    return out


def shortcut_entry(home, appid):
    """The shortcut's own record (shortcuts()), or None."""
    try:
        want = str(int(appid) & 0xFFFFFFFF)
    except (TypeError, ValueError):
        return None
    return next((sc for sc in shortcuts(home) if sc["appid"] == want), None)


# Vela's own words in a shortcut's launch options: they come and go with Vela and are not part of what the shortcut starts
_RX_SIG_OURS = re.compile(r"(?:^|(?<=\s))(?:\S*vela-launch|(?:VELA|OPTI_SGSR3?|RECON)_[A-Z0-9_]*=\S*|"
                          r"WINEDLLOVERRIDES=\S*|VKD3D_[A-Z_]+=\S*|LP0_ENABLE=\S*|-dx1[12]|-d3d1[12]|%command%)(?=\s|$)")


def shortcut_sig(sc):
    """What the shortcut starts: its program and its own launch options (Vela's tokens left out). A game learned for the
    shortcut (learn.py) holds only while this is the same."""
    if not sc:
        return None
    return sc["exe"] + "|" + " ".join(_RX_SIG_OURS.sub(" ", sc.get("options") or "").split())


# 0.8.26 (GitHub #5): Unreal reads its graphics API from the user's Engine.ini too. For a launcher's game, where a launch
# argument cannot reach the game (it goes to the launcher), this is how Vela asks for DirectX 12: the key goes in while Vela is
# on and Off takes exactly that line out (gamecfg "add" entries). From indiesaudi's PR #5 (Ghostrunner under Heroic).
UE_RHI = {"section": "/Script/WindowsTargetPlatform.WindowsTargetSettings",
          "keys": {"DefaultGraphicsRHI": "DefaultGraphicsRHI_DX12"}}
UE_CONFIG_DIRS = ("WindowsNoEditor", "Windows", "WindowsClient")


def ue_engine_ini(prefix, exe):
    """The Engine.ini an Unreal game reads its own settings from in a Wine prefix:
    <prefix>/drive_c/users/<user>/AppData/Local/<Project>/Saved/Config/<Windows...>/Engine.ini, the project named by the exe
    (<Project>-Win64-Shipping.exe). None when the game has not made that folder (it never ran) or names it otherwise."""
    project = re.sub(r"-(win64|wingdk)-shipping\.exe$", "", exe or "", flags=re.I)
    if not prefix or not project or project == exe:
        return None
    users = os.path.join(prefix, "drive_c", "users")
    try:
        names = sorted(os.listdir(users))
    except OSError:
        return None
    for user in names:
        local = os.path.join(users, user, "AppData", "Local")
        try:
            match = next((n for n in os.listdir(local) if n.lower() == project.lower()), None)
        except OSError:
            continue
        if not match:
            continue
        for sub in UE_CONFIG_DIRS:
            d = os.path.join(local, match, "Saved", "Config", sub)
            if os.path.isfile(os.path.join(d, "GameUserSettings.ini")) or os.path.isfile(os.path.join(d, "Engine.ini")):
                return os.path.join(d, "Engine.ini")
    return None


def learn_kind(game):
    """0.8.26 (GitHub #3): where the game of a shortcut can only be learned from the running game: "launcher" (a launcher is
    detected and its own config gives no game), "linux" (a program that is no Windows exe or script: an AppImage launcher such
    as Xodus Nexus, but also an emulator, which never runs a Windows program and so never learns anything); None for a game
    the shortcut or the launcher's config already names (never learned, never changed)."""
    if not game:
        return None
    if game["launcher"]:
        return None if game["dir"] else "launcher"
    return None if game["windows"] else "linux"


def compat_tools(home):
    """NONSTEAM: the compatibility tool Steam runs each app with ({appid: tool name}, e.g. "proton_9", "GE-Proton9-20"),
    from <Steam>/config/config.vdf (InstallConfigStore/Software/Valve/Steam/CompatToolMapping). A shortcut's key is its
    unsigned appid; "0" is the default for Steam games, which shortcuts do not get."""
    out = {}
    for root in (os.path.join(home, ".local/share/Steam"), os.path.join(home, ".steam/steam")):
        try:
            with open(os.path.join(root, "config", "config.vdf"), encoding="utf-8", errors="replace") as f:
                node = parse_vdf(f.read())
        except OSError:
            continue
        for key in ("installconfigstore", "software", "valve", "steam", "compattoolmapping"):
            node = next((v for k, v in node.items() if k.lower() == key and isinstance(v, dict)), {}) \
                if isinstance(node, dict) else {}
        for appid, e in node.items():
            if isinstance(e, dict) and e.get("name") and appid not in out:
                out[appid] = e["name"]
    return out


def is_pe(path):
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"MZ"
    except OSError:
        return False


def _inside(path, folder):
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(folder)]) == os.path.abspath(folder)
    except ValueError:
        return False


WINDOWS_SCRIPTS = (".exe", ".bat", ".cmd", ".lnk")


def shortcut_game(home, appid):
    """NONSTEAM: what a non-Steam shortcut runs, or None when Steam has no such shortcut:
    {"name", "dir", "windows", "launcher", "prefix", "compat_tool"}.
    - A shortcut to a Windows program (an .exe, or a .bat / .lnk / PE file Steam runs through a compatibility tool): its
      Start In folder when the exe is inside it, else the exe's folder; an Unreal *-Win64-Shipping.exe with Steam's own
      Start In (its folder) gives the game's root, where Unreal keeps the upscaler plugins (launchers.game_root).
    - A shortcut that starts a launcher (Heroic, Lutris; launchers.detect): the game folder from the launcher's own config
      (launchers.game); "launcher" names it. Without a config entry dir is None: Vela cannot see the game's folder.
    - A shortcut to anything else (an emulator's AppImage, flatpak, a script; on armadaOS Start In may be the home folder)
      is a Linux program: its folder is given without a scan, so another game's exe nearby is never taken.
    dir is None when the folder is not there (a card taken out)."""
    try:
        want = str(int(appid) & 0xFFFFFFFF)
    except (TypeError, ValueError):
        return None
    sc = next((x for x in shortcuts(home) if x["appid"] == want), None)
    if sc is None:
        return None
    tool = compat_tools(home).get(want, "")
    out = {"name": sc["name"], "dir": None, "windows": False, "launcher": None, "prefix": None, "compat_tool": tool}
    exe, start = sc["exe"], sc["start_dir"]
    exe_dir = os.path.dirname(exe) if exe else ""
    found = launchers.detect(exe, sc["options"])
    if found:
        kind, ident = found
        g = launchers.game(home, kind, ident)
        out["launcher"] = kind
        if g:
            out.update({"dir": g["dir"], "windows": g["windows"], "prefix": g["prefix"]})
        return out
    if exe.lower().endswith(".exe") or tool and (exe.lower().endswith(WINDOWS_SCRIPTS) or is_pe(exe)):
        if start and os.path.normcase(os.path.normpath(start)) == os.path.normcase(os.path.normpath(exe_dir)):
            start = launchers.game_root(exe)  # Steam's own Start In; an Unreal exe's root when it is one
        for d in ((start,) if start and _inside(exe, start) else ()) + (exe_dir,):
            if d and os.path.isdir(d):
                out.update({"dir": d, "windows": True})
                break
        if tool:
            pfx = os.path.join(home, ".local", "share", "Steam", "steamapps", "compatdata", want, "pfx")
            out["prefix"] = pfx if os.path.isdir(pfx) else None
        return out
    d = exe_dir if exe_dir and os.path.isdir(exe_dir) else start if start and os.path.isdir(start) else None
    out["dir"] = d
    return out


def shortcut_install(home, appid):
    """(game folder, name, windows) of a non-Steam shortcut (shortcut_game), or (None, None, False) when it is not there."""
    g = shortcut_game(home, appid)
    if not g or not g["dir"]:
        return None, None, False
    return g["dir"], g["name"], g["windows"]


# ---- game folder ----------------------------------------------------------------------------------------------

def _rel_posix(path, root):
    return os.path.relpath(path, root).replace(os.sep, "/")


def _resolve_override_exe(root, override_exe):
    """Validate and resolve a user-chosen relative .exe path strictly inside root; returns (dir, name, rel_posix) or None."""
    if not root or not isinstance(override_exe, str):
        return None
    raw = override_exe.strip().replace("\\", "/").lstrip("/")
    if not raw or not raw.lower().endswith(".exe"):
        return None
    parts = [p for p in raw.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return None
    full = os.path.normpath(os.path.join(root, *parts))
    if not _inside(full, root) or not os.path.isfile(full):
        return None
    return os.path.dirname(full), os.path.basename(full), _rel_posix(full, root)


def _infer_engine(exe_dir, exe_name, unity_dirs):
    if re.search(r"-(win64|wingdk)-shipping\.exe$", exe_name, re.I):
        return "Unreal"
    norm_d = os.path.normcase(os.path.normpath(exe_dir))
    if any(os.path.normcase(os.path.normpath(u)) == norm_d for u in unity_dirs) or \
            os.path.isfile(os.path.join(exe_dir, "UnityPlayer.dll")):
        return "Unity"
    if godot_signs(exe_dir, exe_name):
        return "Godot"
    return ""


def scan_dir(root, appid="", override_exe=None):
    """One bounded walk: where the game's exe is, candidate exes, which upscaler inputs it ships, anti-cheat."""
    exes, inputs, anticheat, unity_dirs = [], [], [], []
    budget = MAX_ENTRIES
    errors = []  # R822 (BG3 report AKG5XB: exe null, inputs [] and no word why): what the walk could not read goes into the scan
    for current, dirnames, filenames in os.walk(root, onerror=lambda e: errors.append(f"{type(e).__name__}: {e}"[:200])):
        rel = os.path.relpath(current, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        # folders by name; files only if they are binaries (game assets may be called "vanguard_tank" etc.)
        for name in dirnames + [f for f in filenames if f.lower().endswith((".exe", ".dll", ".sys"))]:
            low = name.lower()
            anticheat += [label for m, label in ANTICHEAT_MARKERS.items() if m in low]
        dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS and depth < MAX_DEPTH]
        budget -= len(dirnames) + len(filenames)
        if budget <= 0:
            break
        for name in filenames:
            low = name.lower()
            if low in INPUT_LIBS and INPUT_LIBS[low] not in inputs:
                inputs.append(INPUT_LIBS[low])
            if low == "unityplayer.dll":
                unity_dirs.append(current)
            if low.endswith(".exe") and not SKIP_EXE.search(low):
                try:
                    size = os.path.getsize(os.path.join(current, name))
                except OSError:
                    size = 0
                exes.append((current, name, size))
    auto_engine, auto_exe = pick_exe(exes, unity_dirs)
    if auto_exe and not auto_engine and godot_signs(auto_exe[0], auto_exe[1]):
        auto_engine = "Godot"
    engine, exe = auto_engine, auto_exe
    ov = _resolve_override_exe(root, override_exe)
    if ov:
        ov_dir, ov_name, _ = ov
        try:
            ov_size = os.path.getsize(os.path.join(ov_dir, ov_name))
        except OSError:
            ov_size = 0
        exe = (ov_dir, ov_name, ov_size)
        engine = _infer_engine(ov_dir, ov_name, unity_dirs)
    unity_norm = {os.path.normcase(os.path.normpath(u)) for u in unity_dirs}
    seen_rel = set()
    candidates = []
    for cur_d, cur_name, cur_size in exes:
        c_rel = _rel_posix(os.path.join(cur_d, cur_name), root)
        if c_rel in seen_rel:
            continue
        seen_rel.add(c_rel)
        is_auto = auto_exe is not None and cur_d == auto_exe[0] and cur_name == auto_exe[1]
        is_ue = bool(re.search(r"-(win64|wingdk)-shipping\.exe$", cur_name, re.I))
        is_unity = os.path.normcase(os.path.normpath(cur_d)) in unity_norm
        candidates.append((0 if is_auto else 1, 0 if is_ue else 1 if is_unity else 2, -cur_size, c_rel,
                           {"rel": c_rel, "name": cur_name, "size": cur_size, "auto": is_auto}))
    if ov:
        ov_dir, ov_name, ov_rel = ov
        if ov_rel not in seen_rel:
            candidates.append((1, 2, -exe[2], ov_rel,
                               {"rel": ov_rel, "name": ov_name, "size": exe[2], "auto": False}))
    candidates.sort(key=lambda item: item[:4])
    cand_out = [item[4] for item in candidates[:24]]
    if appid in ANTICHEAT_APPIDS and not anticheat:
        anticheat.append(ANTICHEAT_APPIDS[appid])
    out = {"engine": engine, "exe_dir": exe[0] if exe else None, "exe": exe[1] if exe else None,
           "exe_rel": _rel_posix(os.path.join(exe[0], exe[1]), root) if exe else None,
           "candidates": cand_out,
           "inputs": inputs, "anticheat": sorted(set(anticheat))[:4]}
    if not exe:
        # R822: no game exe found -> the report says why: the walk's errors, whether the folder is there, and the names (only
        # names, at most 60) at its top and in bin/ (BG3 keeps bg3.exe / bg3_dx11.exe there)
        out["scan_note"] = {"root_is_dir": os.path.isdir(root), "errors": errors[:5], "entries": MAX_ENTRIES - budget,
                            "top": _names(root), "bin": _names(os.path.join(root, "bin"))}
    return out


def _names(d, cap=60):
    """R822: up to cap names in folder d (sorted, dirs with a trailing /), [] when it cannot be read."""
    try:
        return sorted(n + ("/" if os.path.isdir(os.path.join(d, n)) else "") for n in os.listdir(d))[:cap]
    except OSError:
        return []


GODOT_PCK_MAGIC = b"GDPC"


def godot_signs(exe_dir, exe):
    """0.8.16: a Godot export (e.g. "Sir, We Have an Orc Problem" = swhaop.exe + libgodotsteam*): its FSR 2.2 is the
    engine's own code on Vulkan, OptiScaler's pattern search does not catch it, so Vela has nothing to replace. Signs, each
    cheap: a .pck next to the exe, a GodotSteam / GDExtension library, or the pack embedded in the exe (Godot's
    PackedSourcePCK: the file ends with the pack size (uint64) and the magic "GDPC"; only the last 4 bytes are read)."""
    signs = []
    try:
        names = os.listdir(exe_dir)
    except OSError:
        names = []
    low = [n.lower() for n in names]
    if any(n.endswith(".pck") for n in low):
        signs.append("pck")
    if any(n.startswith("libgodot") or n.startswith("godotsteam") for n in low):
        signs.append("godot_lib")
    try:
        with open(os.path.join(exe_dir, exe), "rb") as f:
            f.seek(-4, os.SEEK_END)
            if f.read(4) == GODOT_PCK_MAGIC:
                signs.append("embedded_pck")
    except OSError:
        pass
    return signs


def pick_exe(exes, unity_dirs):
    """The real game binary: UE's *-Win64-Shipping.exe (not the stub at the root), Unity's player exe, else the biggest."""
    ue = [e for e in exes if re.search(r"-(win64|wingdk)-shipping\.exe$", e[1], re.I)]
    if ue:
        ue.sort(key=lambda e: ("/engine/" in e[0].replace(os.sep, "/").lower() + "/", -e[2]))
        return "Unreal", ue[0]
    for d in unity_dirs:
        here = [e for e in exes if e[0] == d]
        if here:
            return "Unity", max(here, key=lambda e: e[2])
    big = [e for e in exes if e[2] >= 1024 * 1024]
    if big:
        return "", max(big, key=lambda e: e[2])
    return "", None


# ---- OptiScaler.ini -------------------------------------------------------------------------------------------

# DX11FSR (0.8.23, fork patch 0027): OptiScaler's Dx11Upscaler for the live model. DX11 runs every model over OptiScaler's
# D3D11 -> D3D12 bridge: sgsr3_12 = SGSR 3 with the FSR 4 VK provider (FSR 4, FSR 4 Fast, the NPU), ffx_12 = FSR 3.1 from
# amd_fidelityfx_dx12.dll (the DX12 path's FFX backend), sgsr2_12 = SGSR 2. The fork also follows the live file at run time
# (a model change re-creates the upscaler, as in DX12); the ini only decides the first one. No model known: sgsr3_12
# DITTO: DittoSR is the FFX backend with DittoSR's DLL (ffx_12, as FSR 3)
DX11_UPSCALER = {"fsr4": "sgsr3_12", "fsr4fast": "sgsr3_12", "fsr3": "ffx_12", "sgsr2": "sgsr2_12"}
# VK1 (fork patch 0040): OptiScaler's VulkanUpscaler for the live model in a native Vulkan game. sgsr3 = FSR 4 VK
# provider via SGSR 3 bridge; ffx = FSR 3.1 from amd_fidelityfx_vk.dll (FFXVK_DLL), DittoSR on the same backend
# through its own module; sgsr2 = SGSR 2 (Vulkan). The fork follows the live file at run time; the ini decides the
# first upscaler. No model known: sgsr2
VULKAN_UPSCALER = {"fsr4": "sgsr3", "fsr4fast": "sgsr3", "fsr3": "ffx", "sgsr2": "sgsr2"}


def dx11_upscaler(model):
    """OptiScaler's Dx11Upscaler for a live model (fsr4lite: as fsr4)."""
    return DX11_UPSCALER.get(presets.RETIRED_MODELS.get(model, model), "sgsr3_12")


def vulkan_upscaler(model):
    """OptiScaler's VulkanUpscaler for a live model (fsr4lite: as fsr4)."""
    return VULKAN_UPSCALER.get(presets.RETIRED_MODELS.get(model, model), "sgsr2")


def live_model(appid, live_dir="/tmp/vela-live"):
    """The model= line of the game's live file (live.py writes it; the fork reads it), None without one."""
    try:
        with open(os.path.join(live_dir, f"{appid}.ini"), encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip() == "model":
                    return v.strip() or None
    except (OSError, ValueError):
        pass
    return None


def ini_values(opts):
    """Keys we set in the template; the rest stays at OptiScaler's defaults ("auto")."""
    lowlat = bool(opts.get("latency"))
    fps = opts.get("fps", "off")
    inputs = set(opts.get("inputs") or ())
    # Smart DxgiSpoofing: do NOT force Dxgi=true when the game already has native FSR 3.1 / FFX or XeSS inputs
    # (prevents Unity HDRP / Adreno spoofing issues unless explicitly required by a game profile).
    has_native_non_dlss = bool(inputs & {"FSR 3.1", "XeSS"})
    vals = {
        ("Upscalers", "Dx12Upscaler"): "sgsr3",
        ("Upscalers", "Dx11Upscaler"): dx11_upscaler(opts.get("live_model")),
        ("Upscalers", "VulkanUpscaler"): vulkan_upscaler(opts.get("live_model")),  # VK1
        # Vulkan spoofing turns Adreno into "NVIDIA" inside vkd3d-proton and D3D12CreateDevice fails;
        # DXGI spoofing and OptiPatcher are what open the DLSS input. VK1: opts "vulkan_spoof" (a native Vulkan game whose
        # only input is DLSS: no vkd3d in the process, and the game shows DLSS only on an NVIDIA GPU) turns it on
        ("Spoofing", "Dxgi"): "false" if has_native_non_dlss else "true",
        ("Spoofing", "StreamlineSpoofing"): "auto",
        ("Spoofing", "Vulkan"): "true" if opts.get("vulkan_spoof") else "auto",
        ("Spoofing", "VulkanExtensionSpoofing"): "true" if opts.get("vulkan_spoof") else "auto",
        ("Plugins", "LoadAsiPlugins"): "true",
        ("Hotfix", "CheckForUpdate"): "false",
        ("Log", "LogToFile"): "true",
        ("Log", "LogLevel"): "2",
        ("UpscaleRatio", "UpscaleRatioOverrideEnabled"): "false",
        ("UpscaleRatio", "UpscaleRatioOverrideValue"): "auto",
        # OptiScaler's overlay stays, its menu, FPS overlay and FG hotkeys and the splash do not
        ("Menu", "ShortcutKey"): "-1",
        ("Menu", "FpsShortcutKey"): "-1",
        ("Menu", "FpsCycleShortcutKey"): "-1",
        ("Menu", "FGShortcutKey"): "-1",
        ("Menu", "DisableSplash"): "true",
        # NOFG (owner 2026-11-15): no frame generation, whatever an older Vela stored: OptiScaler's own FG and SGSR-FG off
        ("FrameGen", "Enabled"): "false",
        ("FrameGen", "FGInput"): "auto",
        ("FrameGen", "FGOutput"): "auto",
        ("OptiFG", "HUDFix"): "auto",
        # every input the game may offer goes to SGSR 3: whatever the player picks in the game's menu (DLSS, FSR 2,
        # FSR 3 / FidelityFX API, XeSS) is replaced. FSR built into the exe (no ffx_* DLL) needs OptiScaler's pattern
        # search (slower game start), so only when the folder has no FSR DLL
        ("FSR", "Fsr4ForceModel"): "2" if opts.get("fsr4_driver") else "auto",
        ("Inputs", "EnableDlssInputs"): "true",
        ("Inputs", "EnableXeSSInputs"): "true",
        ("Inputs", "EnableFsr2Inputs"): "auto",
        ("Inputs", "UseFsr2Inputs"): "true",
        ("Inputs", "EnableFsr3Inputs"): "auto",
        ("Inputs", "UseFsr3Inputs"): "true",
        ("Inputs", "EnableFfxInputs"): "true",
        ("Inputs", "UseFfxInputs"): "true",
        ("Inputs", "Fsr2Pattern"): "true" if opts.get("fsr_pattern") else "auto",
        ("Inputs", "Fsr3Pattern"): "true" if opts.get("fsr_pattern") else "auto",
        # low latency: the game's Reflex -> fakenvapi -> LatencyFleX
        # When Vela Low Latency is OFF, force-disable Reflex (1) and LatencyFleX (false) so OptiScaler
        # never silently engages LatencyFleX in the background.
        ("fakenvapi", "ForceReflex"): "2" if lowlat else "1",
        ("fakenvapi", "ForceLatencyFlex"): "true" if lowlat else "false",
        # frame-rate limit through Reflex / LatencyFleX: sleeps before the input is read (not a FIFO queue)
        ("Framerate", "FramerateLimit"): fps if fps in FPS_LIMITS and fps != "off" else "auto",
    }
    # 0.8.15: no UpscaleRatioOverride whatever the stored
    # ratio: the game's own DLSS / FSR quality preset sets the render. LogLevel stays 2 (Info: the fork's Vela lines are [I];
    # Debug wrote ~23k lines in 90 s in Bright Memory when another plugin's ini was in the folder)
    # fgtest7 (report 9NPQFQ): games whose OptiScaler quirk turns DXGI spoofing off (Quirks.h DisableDxgiSpoofing, mirrored in
    # dxgi_quirks.py) get Dxgi=false, the value the quirk sets: our Dxgi=true would cancel it (dllmain: the quirk applies only
    # when the ini has no Dxgi value)
    if dxgi_quirks.disables_dxgi(opts.get("exe")):
        vals[("Spoofing", "Dxgi")] = "false"
    # per-game OptiScaler keys (profiles.py "ini") win over both, e.g. Cyberpunk's Dxgi=false, Control's Dxgi=true
    vals.update(profiles.ini_overrides(opts.get("appid", "")))
    if opts.get("log_file"):  # overlay setups: the log goes to the kit's folder, not into the game folder
        vals[("Log", "LogFileName")] = opts["log_file"]
    if opts.get("vela_live_path"):  # Heroic / copy-mode: pin live ini path so SteamAppId=0 never races on 0.ini
        vals[("Vela", "VelaLivePath")] = opts["vela_live_path"]
    return vals


def wine_path(path):
    """A Linux path as the game sees it under Proton (Z: is the root)."""
    return "Z:" + path.replace("/", "\\")


def fsr_pattern(scan):
    """OptiScaler's FSR 2/3 pattern search: when the folder ships no FSR DLL (FSR, if any, is built into the exe)."""
    return not any(i.startswith("FSR") for i in scan.get("inputs") or [])


def menu_hint(scan):
    """Which item to pick in the game's graphics menu, from the upscaler DLLs found in the game folder (= en.json menu.*)."""
    found = scan.get("inputs") or []
    fsr = [i for i in found if i.startswith("FSR")]
    if fsr:
        return f"choose {fsr[0]}" + (" or DLSS" if "DLSS" in found else "")
    if "DLSS" in found:
        return "choose DLSS" + (" or XeSS" if "XeSS" in found else "")
    if "XeSS" in found:
        return "choose XeSS (or FSR, if there is one)"
    return "choose DLSS or FSR — whichever the menu has"


def ini_set(text, section, key, value):
    """Set key=value inside [section]; adds the key (or the section) if it is missing. Keeps the line endings."""
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    start = next((i for i, l in enumerate(lines) if l.strip().lower() == f"[{section.lower()}]"), None)
    if start is None:
        return text.rstrip(nl) + f"{nl}{nl}[{section}]{nl}{key}={value}{nl}"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    rx = re.compile(rf"^\s*{re.escape(key)}\s*=", re.I)
    for i in range(start + 1, end):
        if rx.match(lines[i]):
            lines[i] = f"{key}={value}"
            return nl.join(lines)
    lines.insert(start + 1, f"{key}={value}")
    return nl.join(lines)


def ini_get(text, section, key):
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s.strip("[]").lower()
        elif cur == section.lower() and "=" in s and not s.startswith(";"):
            k, v = s.split("=", 1)
            if k.strip().lower() == key.lower():
                return v.strip()
    return None


def make_ini(template, opts):
    for (section, key), value in ini_values(opts).items():
        template = ini_set(template, section, key, value)
    return template


# ---- launch options -------------------------------------------------------------------------------------------

def smooth_env(level):
    return [f"{k}={v}" for k, v in SMOOTH.get(level, {}).items()]


def strip_ours(options, dx12_ours=False):
    """Launch options without every token that looks like this module's (0.8.16 and older cleaned Steam's options with it,
    and took the player's own VKD3D_* / WINEDLLOVERRIDES="dxgi=n,b" / OPTI_SGSR3_* too). 0.8.17: not used on Steam's options;
    ours_token is the same test for one token, for setups made before the record of what Vela added (launchopts.derive)."""
    out = options or ""
    for tok in OUR_TOKENS:
        out = re.sub(rf"(?<!\S){re.escape(tok)}(?!\S)", " ", out)
    # every fork key (0.4.1): ours, the profiles', and A/B keys set by hand (OPTI_SGSR3_NOHP=1 ...) go together
    out = re.sub(r"(?<!\S)OPTI_SGSR3?_[A-Z0-9_]+=\S*", " ", out)
    out = re.sub(r"(?<!\S)(VELA_[A-Z0-9_]+|RECON_LEVEL)=\S*", " ", out)
    if dx12_ours:
        out = re.sub(r"(?<!\S)-dx12(?!\S)", " ", out)
    return re.sub(r"\s+", " ", out).strip()


_RX_OURS = re.compile(r"(?:OPTI_SGSR3?_[A-Z0-9_]+|VELA_[A-Z0-9_]+|RECON_LEVEL)=\S*")


def ours_token(tok):
    """Whether a token looks like one this module adds (the test strip_ours applies): only for setups made before 0.8.17,
    together with the options before Vela (launchopts.derive)."""
    return tok in OUR_TOKENS or bool(_RX_OURS.fullmatch(tok))


def legacy_record(before, set_by_us, dx12_added):
    """What a setup made before 0.8.17 added (its state has no record): Vela's tokens of the options it wrote that the
    options before it did not have; its -dx12 when the state says so."""
    return launchopts.derive(before, set_by_us, ours_token, [DX12_ARG] if dx12_added else [])


def launch_build(options, record, algo, unreal, extra_env=(), own_api=False, proxy_dll=DEFAULT_PROXY_DLL):
    """0.8.17: Steam's options with SGSR 3: (new options, the record of what Vela added). record: what Vela added before
    (taken out first, exactly); every other token stays as it is, where it is. extra_env: the game profile's. A variable
    the player sets himself (same NAME=) is not added: his value wins (WINEDLLOVERRIDES as before). -dx12 only for Unreal
    when the player's options pass no API flag, and never when the game's Steam launch entries pass their own (own_api,
    appinfo_api_args; 0.8.15: -dx12 on top of the DX11 entry's -dx11 is a fatal UE error); the player's own flag is his."""
    base = launchopts.remove(options or "", record)
    add_dx = unreal and not own_api and not _RX_API_TOKEN.search(base)
    env = [dll_override_token(proxy_dll)]
    if ALGO_ENV.get(algo):
        env.append(ALGO_ENV[algo])
    env += list(extra_env)
    return launchopts.replace(options or "", record, env, [DX12_ARG] if add_dx else [])


def launch_on(options, algo, unreal, dx12_ours=False, extra_env=(), own_api=False):
    """launch_build for options this module wrote itself with no record of them (tests, old callers): every token that
    looks like ours counts as ours, -dx12 when dx12_ours. Returns (new options, whether -dx12 was added by us)."""
    rec = launchopts.derive(None, options or "", ours_token, [DX12_ARG] if dx12_ours else [])
    new, rec = launch_build(options, rec, algo, unreal, extra_env, own_api)
    return new, DX12_ARG in rec["args"]


def launch_off(current, before, set_by_us, dx12_ours, record=None):
    """Launch options after disabling: exactly what was there before Vela if nobody touched them since, else the options
    as they are now without exactly the tokens Vela added (record; None: legacy_record). The player's tokens, the ones
    from before and his later edits, stay where they are. current None (Steam's options not read): None, write nothing."""
    if current is None:
        return None
    if current == set_by_us and isinstance(before, str):
        return before
    if record is None:
        record = legacy_record(before, set_by_us, dx12_ours)
    return launchopts.remove(current, record)



def drop_kit_env(options, kit_options):
    """0.8.20: Steam's options without the env tokens in front of %command% that the kit's options set as well
    (quotes ignored: WINEDLLOVERRIDES=dxgi=n,b is WINEDLLOVERRIDES="dxgi=n,b"); everything else stays byte for byte.
    A copy setup whose record holds Vela's own tokens as the player's (launch_prev == launch_set, seen after 0.8.19)
    gets those tokens back from the restore; without this the migration would put them into Steam's options next to the
    launcher token, and Off would leave VELA_NPU=1 and dxgi=n,b behind."""
    if options is None:
        return None
    norm = lambda t: t.replace('"', "").replace("'", "")
    kt = launchopts.tokens(kit_options)
    ki = launchopts._cmd_index(kt)
    kit_env = {norm(t) for t, _, _ in (kt[:ki] if ki is not None else kt) if launchopts.env_name(t)}
    st = launchopts.tokens(options)
    si = launchopts._cmd_index(st)
    drop = [t for t, _, _ in (st[:si] if si is not None else st) if launchopts.env_name(t) and norm(t) in kit_env]
    return launchopts.remove(options, {"env": drop, "args": [], "cmd": False}) if drop else options

_GAME_TWEAKS_CACHE = {}  # path -> ((mtime_ns, size), parsed_dict)


def _read_armada_game_tweaks(home):
    if not home:
        return None
    path = os.path.join(home, ".config", "armada", "game-tweaks.json")
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        _GAME_TWEAKS_CACHE.pop(path, None)
        return None
    hit = _GAME_TWEAKS_CACHE.get(path)
    if hit and hit[0] == key:
        return hit[1]
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = None
    except (OSError, ValueError):
        data = None
    _GAME_TWEAKS_CACHE[path] = (key, data)
    return data


def _tweaks_env_conflicts(data, appid):
    """Return sorted overridden Vela env keys ('VKD3D_CONFIG', 'WINEDLLOVERRIDES') in armada game-tweaks.json."""
    if not isinstance(data, dict):
        return []
    found = set()
    aid = str(appid or "")
    candidates = []
    if aid and isinstance(data.get(aid), dict):
        candidates.append(data[aid])
    games = data.get("games")
    if aid and isinstance(games, dict) and isinstance(games.get(aid), dict):
        candidates.append(games[aid])
    for gkey in ("global", "default"):
        if isinstance(data.get(gkey), dict):
            candidates.append(data[gkey])
    for entry in candidates:
        env_map = entry.get("env") if isinstance(entry.get("env"), dict) else entry
        for k in ("VKD3D_CONFIG", "WINEDLLOVERRIDES"):
            v = env_map.get(k)
            if isinstance(v, str) and v.strip():
                found.add(k)
    return sorted(found)


def detect_launch_warnings(launch_options, dev=None, appid=None, home=None, s3_status=None):
    """Detect conflicting manual launch flags (e.g. VKD3D_FEATURE_LEVEL=12_2 on Adreno 740 / SM8550,
    manual VKD3D_SWAPCHAIN_LATENCY_FRAMES=1 / DXVK_MAX_FRAME_LATENCY=1, llvmpipe overrides, or armada game-tweaks.json).
    Never warns on tu_enable_ssbo_emulation."""
    warnings = []
    if isinstance(launch_options, str) and launch_options.strip():
        words = launchopts.words(launch_options)
        ci = next((i for i, w in enumerate(words) if w == launchopts.CMD or launchopts.CMD in w), len(words))
        before = words[:ci]

        soc = str((dev or {}).get("soc") or "").upper()
        gpu = str((dev or {}).get("gpu") or "")
        is_a740 = soc == "SM8550" or "740" in gpu
        if is_a740:
            profile_env = set(profiles.env_tokens(appid)) if appid else set()
            if "VKD3D_FEATURE_LEVEL=12_2" not in profile_env:
                bad = []
                for tok in before:
                    name = launchopts.env_name(tok)
                    if name == "VKD3D_FEATURE_LEVEL":
                        val = tok.split("=", 1)[1].strip().strip('"').strip("'")
                        if val == "12_2":
                            bad.append(tok)
                if bad:
                    warnings.append({
                        "id": "vkd3d_fl12_2_a740",
                        "scope": "upscale",
                        "title": "VKD3D_FEATURE_LEVEL=12_2",
                        "detail": "VKD3D_FEATURE_LEVEL=12_2 in launch options can prevent DirectX 12 games from starting on Adreno 740 (SM8550).",
                        "tokens": bad,
                    })

        lvp_toks = []
        for tok in before:
            name = launchopts.env_name(tok)
            if name in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "MESA_VK_DEVICE_SELECT"):
                val = tok.split("=", 1)[1].lower()
                if "lvp" in val or "llvmpipe" in val:
                    lvp_toks.append(tok)
        if lvp_toks:
            warnings.append({
                "id": "llvmpipe_env",
                "scope": "both",
                "title": "llvmpipe",
                "detail": "Launch options select the llvmpipe software CPU renderer instead of the hardware GPU.",
                "tokens": lvp_toks,
            })

        lat_toks = []
        for tok in before:
            name = launchopts.env_name(tok)
            if name in ("VKD3D_SWAPCHAIN_LATENCY_FRAMES", "DXVK_MAX_FRAME_LATENCY"):
                val = tok.split("=", 1)[1].strip().strip('"').strip("'")
                if val == "1":
                    lat_toks.append(tok)
        if lat_toks:
            warnings.append({
                "id": "manual_latency_1",
                "scope": "both",
                "title": " / ".join(lat_toks),
                "detail": "Frame latency limit = 1 in launch options can reduce FPS by keeping the CPU and GPU from overlapping.",
                "tokens": lat_toks,
            })

    if home and appid:
        tw = _read_armada_game_tweaks(home)
        ov = _tweaks_env_conflicts(tw, appid)
        if ov:
            warnings.append({
                "id": "armada_game_tweaks",
                "scope": "upscale",
                "title": "Armada Game Tweaks",
                "detail": f"Armada Game Tweaks overrides {', '.join(ov)}, which can interfere with Vela.",
                "tokens": [],
            })

    s3_log = (s3_status or {}).get("log") or {}
    if s3_log.get("llvmpipe"):
        warnings.append({
            "id": "llvmpipe_gpu",
            "scope": "both",
            "title": "llvmpipe",
            "detail": "The game ran on the llvmpipe CPU renderer instead of the Adreno GPU. Set graphics adapter to 0 in the game settings.",
            "tokens": [],
        })
    elif (s3_status or {}).get("adapter_index") not in (None, 0):
        warnings.append({
            "id": "adapter_index",
            "scope": "both",
            "title": "Adapter Index",
            "detail": f"The game config selects adapterIndex={(s3_status or {}).get('adapter_index')}, which can route rendering to the llvmpipe CPU renderer instead of GPU 0.",
            "tokens": [],
        })

    return warnings


# ---- OptiScaler.log -------------------------------------------------------------------------------------------

_RX_INIT = re.compile(r"Initializing SGSR([23]) (\d+)x(\d+) -> (\d+)x(\d+)")
# 0.7.1: a live model change or a re-create at the game's subrect starts a new upscaler in the same log (patch 0010/0012):
# the status describes the last one, from the line that asked for it on
_RX_RECREATE = re.compile(r"Vela live: (?:handle \d+ model|the game draws)")
# 0.8.2: FSR 3.1 through the FFX backend (patch 0014): the switch line, then the version it took
_RX_LIVE = re.compile(r"Vela live: handle \d+ model (\w+) -> [^\n]*?(?:\(the game draws (\d+)x(\d+)\))?\r?$", re.M)
_RX_FSR3 = re.compile(r"Vela: FFX upscaler index \d+ \(([\d.]+)\) for FSR 3")
# DITTO (0.8.23): DittoSR runs through the same FFX backend: after the switch line "model dittosr", the backend's upscaler line
# (labelled DittoSR, or FSR 3 by a fork that names the backend only) and no fallback line = DittoSR runs. The fork cannot load
# dittosr/amd_fidelityfx_upscaler_dx12.dll (or DittoSR refuses): "Vela live: dittosr cannot run in this game; FSR 3 instead",
# then FSR 3 runs (its upscaler line after that one)
# PANELFIX: the real lines are "(3.1.4) for FSR 3" and "(DittoSR (FSR 3.1.5 API) 0.5.4) for DittoSR": the label inside the
# brackets has brackets of its own, so take everything up to the last ") for" on the line
_RX_FFX_UP = re.compile(r"Vela: FFX upscaler index \d+ \((.+)\) for (?:FSR 3|DittoSR)")
_RX_DITTO_DOWN = re.compile(r"Vela live: dittosr cannot run[^\n]*? instead")
# 0.8.13: "Vela live: fsr4 cannot run in this game; SGSR 2 instead" (provider refused, a frame
# failed); the handles are then re-created on SGSR 2 until the panel picks another model
_RX_DOWN = re.compile(r"Vela live: (\w+) cannot run in this game; SGSR 2 instead")
_RX_FSR4 = re.compile(r"Vela FSR 4 VK: FSR ([\d.]+(?: Lite)?) VK INT8 context \d+x\d+ -> \d+x\d+"
                      r"(?: \(hdr \w+(?:, network every (\d+) frames)?\))?")


# The game's graphics API, from OptiScaler's own lines (DX11FSR: Vela's models run in DX11 too, over OptiScaler's D3D11 ->
# D3D12 bridge, Dx11Upscaler / DX11_UPSCALER; a DX11 run is told apart only when no upscaler started). The swapchain decides: games probe DLSS on D3D12 at start and then present on DX11 (Shadow of the Tomb
# Raider in DX11 mode). DLSS initialised on D3D11 alone counts too when D3D12 was never initialised.
_DX11_SWAPCHAIN = "creating Dx11 swapchain"
_DX11_SIGNS = ("NVSDK_NGX_D3D11_Init",)
_DX12_SIGNS = ("NVSDK_NGX_D3D12_Init",)
# FSR 4's provider refused the game's output texture (ffx error 6 = output format; R9G9B9E5 is handled by the fork since
# patch 0021, so a line now means another format)
_RX_OUT_FORMAT = re.compile(r"ffxDispatch failed \(6\)|provider needs[^\n]*format")
# PANELWHY (0.8.23): why FSR 4 did not start, from the fork's own lines (Fsr4VkBridge.h Unsupported(), SGSR3 inputs):
#   "Unsupported Vela FSR 4 VK: depth format VkFormat 129 is not one the provider takes"   (colour / depth / motion vectors
#   [(MV pass)] / output), "SGSR3 inputs: ... depth -1, ..." (the game gave no depth buffer: the frame fails at once)
_RX_FSR4_FMT = re.compile(r"Vela FSR 4 VK: (colour|depth|motion vectors|output)\b[^\n]*? format VkFormat -?\d+ is not one the provider takes")
_FSR4_FMT_WHY = {"colour": "colour_format", "depth": "depth_format", "motion vectors": "mv_format", "output": "output_format"}
_RX_NO_DEPTH = re.compile(r"SGSR3 inputs: [^\n]*?, depth -1,|SGSR3: missing inputs: [^\n]*?depth (?:false|0)\b")
_RX_FSR4_WANT = re.compile(r"SGSR3: Vela live model fsr4")
FSR4_WHY = ("depth_format", "mv_format", "colour_format", "output_format", "no_depth", "unknown")


def fsr4_why(text):
    """PANELWHY: why FSR 4 could not start in this run, one id the panel words (FSR4_WHY): the last refused input format
    since the last time FSR 4 was asked for, else no depth buffer, else "unknown". Only meaningful when FSR 4 fell back."""
    starts = [m.start() for m in _RX_FSR4_WANT.finditer(text)]
    downs = [m.end() for m in _RX_DOWN.finditer(text)]
    end = downs[-1] if downs else len(text)
    begin = max([s for s in starts if s < end], default=0)
    seg = text[begin:end]
    fmts = _RX_FSR4_FMT.findall(seg)
    if fmts:
        return _FSR4_FMT_WHY[fmts[-1]]
    if _RX_OUT_FORMAT.search(seg):
        return "output_format"
    if _RX_NO_DEPTH.search(seg):
        return "no_depth"
    return "unknown"


def run_api(text, created):
    """"dx11" when the run used DirectX 11 and no upscaler of Vela's was created, else None."""
    if created:
        return None
    if _DX11_SWAPCHAIN in text:
        return "dx11"
    if any(k in text for k in _DX12_SIGNS):
        return None
    return "dx11" if any(k in text for k in _DX11_SIGNS) else None


_RX_LLVMPIPE_ADAPTER = re.compile(r"(?:Adapter Desc|Using adapter|Selected(?: GPU)?):[^\n]*llvmpipe", re.I)
_RX_VK_LOG = re.compile(r"NVSDK_NGX_VULKAN_Init|hkvkCreateSwapchainKHR|Upscalers\.VulkanUpscaler|Creating Vulkan", re.I)
_RX_DX12_LOG = re.compile(r"hkD3D12CreateDevice|creating Dx12 swapchain|NVSDK_NGX_D3D12_Init", re.I)
_RX_DX11_LOG = re.compile(r"hkD3D11CreateDevice|creating Dx11 swapchain|NVSDK_NGX_D3D11_Init", re.I)
_RX_RDR2_API = re.compile(r"<API>\s*kSettingAPI_(Vulkan|DX12)\s*</API>", re.I)
_RX_RDR2_ADAPTER = re.compile(r'<adapterIndex\s+value="(\d+)"', re.I)


def observed_api(text):
    """Best-effort runtime API ('vulkan' | 'dx12' | 'dx11' | None) observed in OptiScaler.log."""
    has_vk = bool(_RX_VK_LOG.search(text))
    has_dx12 = bool(_RX_DX12_LOG.search(text))
    has_dx11 = bool(_RX_DX11_LOG.search(text))
    if has_dx12:
        return "dx12"
    if has_vk:
        return "vulkan"
    if has_dx11:
        return "dx11"
    return None


def log_llvmpipe(text):
    """True when the log indicates llvmpipe was chosen as the active GPU (not just enumerated next to Adreno)."""
    if _RX_LLVMPIPE_ADAPTER.search(text):
        return True
    return "llvmpipe" in text.lower() and "adreno" not in text.lower()


def rdr2_system_xml(prefix):
    """Read (api, adapter_index) from Rockstar Games RDR2 Settings/system.xml inside a Wine prefix, if present."""
    if not prefix:
        return None, None
    p = os.path.join(prefix, "drive_c", "users", "steamuser", "Documents", "Rockstar Games", "Red Dead Redemption 2", "Settings", "system.xml")
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            txt = f.read(32768)
    except OSError:
        return None, None
    ma = _RX_RDR2_API.search(txt)
    mi = _RX_RDR2_ADAPTER.search(txt)
    api = ma.group(1).lower() if ma else None
    idx = int(mi.group(1)) if mi else None
    return api, idx


def log_summary(path, since=0.0):
    """What the last game run did, from OptiScaler.log: SGSR 3 (or SGSR 2, a Vela live model) created (sizes), which
    algorithm really ran (v1f, the student, v1 when the Vulkan interop is missing, FSR 4.1 inside SGSR 3), the temporal box, the low-latency path. Live model changes re-create the upscaler
    while the game runs: the model, sizes and fallbacks are the last upscaler's."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_mtime < since:
        return None
    with open(path, "rb") as f:
        if st.st_size > LOG_TAIL:
            f.seek(st.st_size - LOG_TAIL)
        text = f.read().decode("utf-8", "replace")
    inits = list(_RX_INIT.finditer(text))
    seg = text
    if inits:
        start = 0
        for m in _RX_RECREATE.finditer(text, 0, inits[-1].start()):
            start = m.start()
        seg = text[start:]
    fallback = any(k in seg for k in ("student (Vulkan interop) is not available", "the student failed; v1f",
                                      "frame sizes differ from the student's", "v1f started as the student's fallback"))
    student = "SGSR3 student:" in seg and not fallback
    v1f_fail = "v1f (Vulkan interop) is not available" in seg
    v1f = "SGSR3 v1f: v1f" in seg and not v1f_fail
    # FSR 4.1 (4.1.1, or 4.0.2 by VELA_FSR4_VER) runs inside SGSR 3 (Fsr4VkBridge.h); refused, the student (Vela AI) runs.
    # 0.8.15: an older run's Lite line ("FSR 4.1.2 Lite VK INT8 context", "FSR 4.1 Lite runs only ...") is read as FSR 4
    # and as a refusal, never as a model of its own
    fsr4 = _RX_FSR4.findall(seg)
    fsr4_fail = "FSR 4.1 Lite runs only " in seg or "FSR 4 VK is not available here" in seg
    mode = None
    if inits and inits[-1].group(1) == "2":
        mode = "sgsr2"
    elif inits:
        mode = "student" if student else "v1f" if v1f else "v1"
        if fsr4 and not fsr4_fail and not fallback:
            mode = "fsr4"
    want = re.findall(r"SGSR3: Vela live model (\w+)", seg)
    # 0.8.16 (fork patch 0018): FSR 4 Fast is the same FSR 4 VK context line; the live model the feature was made for names it
    if mode == "fsr4" and want and want[-1] == "fsr4fast":
        mode = "fsr4fast"
    # ANF (fork patch 0050): the last live model is anf and the fork's ANF init line is in this run
    if want and want[-1] == "anf" and "Vela ANF: ready" in seg:
        mode = "anf"
    # FSR 3.1 (live fsr3): the last switch asked for it; it runs when the FFX backend took a 3.x upscaler after it
    lives = list(_RX_LIVE.finditer(text))
    # DITTOFIX: InitFFX logs a second "Vela live: handle ... model dittosr -> DittoSR 0.5.4" line AFTER
    # "Vela: FFX upscaler index ... for DittoSR"; walk back over consecutive lines of the same live model so
    # seg3/segd cover the full init sequence AND preserve "(the game draws WxH)" from the TryEvaluate line.
    live_start = lives[-1].start() if lives else 0
    live_render = None
    if lives:
        last_model = lives[-1].group(1)
        for m in reversed(lives):
            if m.group(1) != last_model:
                break
            live_start = m.start()
            if live_render is None and m.group(2):
                live_render = f"{m.group(2)}x{m.group(3)}"
    fsr3_want = bool(lives) and lives[-1].group(1) == "fsr3"
    seg3 = text[live_start:] if fsr3_want else ""
    fsr3 = _RX_FSR3.findall(seg3)
    fsr3_ok = bool(fsr3) and not any(k in seg3 for k in ("_createContext error", "can't load amd_fidelityfx_dx12"))
    if fsr3_ok:
        mode = "fsr3"
    # DITTO: DittoSR (live dittosr), or FSR 3 after DittoSR's fallback line
    ditto_want = bool(lives) and lives[-1].group(1) == "dittosr"
    segd = text[live_start:] if ditto_want else ""
    ditto_down = _RX_DITTO_DOWN.search(segd)
    ditto_ups = _RX_FFX_UP.findall(segd[ditto_down.end():] if ditto_down else segd)
    ditto_ok = bool(ditto_ups) and not ditto_down and "_createContext error" not in segd
    ditto_fsr3 = bool(ditto_down) and bool(ditto_ups)  # fell back: FSR 3 runs
    if ditto_ok:
        mode = "dittosr"
    elif ditto_fsr3:
        mode = "fsr3"
    ffx_ok = fsr3_ok or ditto_ok or ditto_fsr3
    # 0.8.13: SGSR 2 runs because the chosen FSR 4 cannot run here (no other model picked after that line)
    downs = list(_RX_DOWN.finditer(text))
    down = None
    if downs and mode == "sgsr2":
        d = downs[-1]
        if all(m.group(1) == d.group(1) for m in _RX_LIVE.finditer(text, d.end())):
            down = presets.RETIRED_MODELS.get(d.group(1), d.group(1))
    if down in presets.FSR4_MODELS:
        fsr4_fail = True
        want = [down]
    m = re.findall(r"LowLatency algo: (\w+)", text)
    last = inits[-1].groups() if inits else None
    return {
        "time": st.st_mtime,
        "sgsr3": bool(inits) or ffx_ok,
        "render": live_render if ffx_ok else
        f"{last[1]}x{last[2]}" if last else None,
        "output": f"{last[3]}x{last[4]}" if last else None,
        "mode": mode,
        "fsr4_version": fsr4[-1][0] if mode in presets.FSR4_MODELS else None,
        "fsr3_version": fsr3[-1] if fsr3_ok else ditto_ups[-1] if ditto_fsr3 else None,
        "fsr3_fallback": "failed" if fsr3_want and not fsr3_ok else None,
        # DITTO: DittoSR was asked for and did not run (FSR 3 instead, or nothing)
        "dittosr_fallback": "failed" if ditto_want and not ditto_ok else None,
        # the live model asked for FSR 4.1 and SGSR 3 ran Vela AI instead: "failed"
        "fsr4_fallback": "failed" if fsr4_fail and want and want[-1].startswith("fsr4") else None,
        # PANELWHY: the reason in one id (fsr4_why), only when FSR 4 fell back
        "fsr4_why": fsr4_why(text) if fsr4_fail and want and want[-1].startswith("fsr4") else None,
        "hp": mode == "v1f" and "temporal box hp" in seg,
        "lines2": mode == "v1f" and "line threshold 2" in seg,
        "student_fallback": fallback and "SGSR3 student" in seg or "student (Vulkan interop) is not available" in seg,
        "v1f_fallback": v1f_fail,
        "sgsr2_instead": down,
        "low_latency": m[-1] if m else None,
        "errors": len(re.findall(r"SGSR3[^\n]*(failed|missing inputs)", seg)),
        # 0.8.0: the network on the NPU (the fork's "Vela NPU:" log lines)
        "npu": npu.parse_fork(seg),
        # 0.8.20: the run explains itself: DirectX 11 (Vela needs DX12), an output format FSR 4 cannot write
        "api": run_api(text, bool(inits) or ffx_ok),
        "observed_api": observed_api(text),
        "llvmpipe": log_llvmpipe(text),
        "out_format": bool(_RX_OUT_FORMAT.search(text)),
    }


# ---- install / restore ----------------------------------------------------------------------------------------

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".upscale-tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_copy(src, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".upscale-tmp"
    shutil.copyfile(src, tmp)
    try:
        shutil.copymode(src, tmp)
    except OSError:
        pass  # FAT/exFAT SD cards may reject POSIX chmod
    os.replace(tmp, path)


def _safe_replace(src, dst):
    """Move src -> dst atomically on the same filesystem, falling back to copy2+unlink across filesystems (e.g. SSD <-> exFAT SD)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        tmp = dst + ".upscale-tmp"
        try:
            shutil.copy2(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        os.remove(src)


class Sgsr3:
    def __init__(self, assets_dir, home, settings_dir, log=print):
        self.assets = assets_dir
        self.home = home
        self.logs_dir = os.path.join(settings_dir, "sgsr3-logs")
        self.log = log
        self.learned = learn.Store(settings_dir, log=log)  # 0.8.26: games of launcher shortcuts, learned while they run
        self.cache = {}      # appid -> (time, scan)
        self.md5_cache = {}  # path -> ((size, mtime), md5)
        self.log_cache = {}  # path -> ((size, mtime, since), summary); the UI polls status every few seconds
        # 0.8.20: kits per game in the settings folder (<kits>/<appid>), shown to the game by vela-launch's overlay
        self.kits_dir = os.path.join(settings_dir, "kits")
        self.settings_dir = settings_dir
        self.overrides_path = os.path.join(settings_dir, "sgsr3-overrides.json")
        self._overrides = None
        self.new_mode = "copy"  # how a new setup gets its files: "wrapper", "launcher" or "copy" (main sets it)
        self.probe = None       # fn(exe_dir, work, scratch) -> (ok, why); None: velakit.probe_game
        self._probes = {}       # appid -> (time, overlay works)
        self._stamps = {}       # V14: appid -> {kit file path: (size, mtime_ns) | None} as refresh_dll left them
        try:
            with open(os.path.join(assets_dir, "VERSION.json"), encoding="utf-8") as f:
                self.version = json.load(f)
        except (OSError, ValueError):
            self.version = {}

    # -- per-game target .exe and proxy DLL overrides (optional power-user control)

    def _load_overrides(self):
        cur = getattr(self, "_overrides", None)
        if cur is None:
            path = getattr(self, "overrides_path", None)
            data = self._read_json(path) if path else None
            cur = self._overrides = data if isinstance(data, dict) else {}
        return cur

    def _save_overrides(self):
        path = getattr(self, "overrides_path", None)
        if not path:
            return
        data = self._load_overrides()
        _atomic_write(path, json.dumps(data, indent=2, sort_keys=True).encode("utf-8"))

    def get_override(self, appid):
        """Per-game manual override: {"exe": str | None, "proxy_dll": str | None}. None = Auto."""
        raw = self._load_overrides().get(str(appid))
        if not isinstance(raw, dict):
            return {"exe": None, "proxy_dll": None}
        exe = raw.get("exe") if isinstance(raw.get("exe"), str) and raw.get("exe").strip() else None
        proxy = raw.get("proxy_dll") if isinstance(raw.get("proxy_dll"), str) else None
        if proxy:
            proxy = proxy.strip().lower()
            if proxy not in PROXY_DLLS:
                proxy = None
        return {"exe": exe, "proxy_dll": proxy}

    def proxy_dll(self, appid, st=None):
        """Active proxy DLL filename for appid (static_fsr2 always uses dxgi.dll)."""
        if profiles.static_fsr2(appid):
            return DEFAULT_PROXY_DLL
        if isinstance(st, dict):
            p = str(st.get("proxy_dll") or "").strip().lower()
            if p in PROXY_DLLS:
                return p
        return self.get_override(appid).get("proxy_dll") or DEFAULT_PROXY_DLL

    def validate_override(self, appid, exe=None, proxy_dll=None):
        """Validate and normalize (exe, proxy_dll) override without mutating state."""
        appid = str(appid)
        norm_proxy = None
        if proxy_dll is not None:
            p = str(proxy_dll).strip().lower()
            if p and p != "auto":
                if p not in PROXY_DLLS:
                    raise ValueError(f"unsupported proxy DLL {proxy_dll}")
                if profiles.static_fsr2(appid) and p != DEFAULT_PROXY_DLL:
                    raise ValueError("this game uses the built-in FSR 2 interceptor and only supports dxgi.dll")
                norm_proxy = p
        norm_exe = None
        if exe is not None:
            e = str(exe).strip().replace("\\", "/")
            if e and e.lower() != "auto":
                sc = self.scan(appid)
                root = sc.get("install_dir")
                if not root:
                    raise RuntimeError("the game is not installed")
                resolved = _resolve_override_exe(root, e)
                if not resolved:
                    raise ValueError(f"target exe not found inside the game folder: {exe}")
                norm_exe = resolved[2]
        return {"exe": norm_exe, "proxy_dll": norm_proxy}

    def set_override(self, appid, exe=None, proxy_dll=None):
        """Persist per-game target .exe / proxy DLL override and invalidate scan caches."""
        appid = str(appid)
        norm = self.validate_override(appid, exe=exe, proxy_dll=proxy_dll)
        data = self._load_overrides()
        entry = {}
        if norm["exe"]:
            entry["exe"] = norm["exe"]
        if norm["proxy_dll"]:
            entry["proxy_dll"] = norm["proxy_dll"]
        if entry:
            data[appid] = entry
        else:
            data.pop(appid, None)
        self._save_overrides()
        self.cache.pop(appid, None)
        self._probes.pop(appid, None)
        self._stamps.pop(appid, None)
        return self.get_override(appid)

    # -- what is where

    def scan(self, appid, fresh=False):
        appid = str(appid)
        hit = self.cache.get(appid)
        if hit and not fresh and time.time() - hit[0] < 120:
            return hit[1]
        root, name = find_install(self.home, appid)
        native = None
        learned = pending = None
        game = shortcut_game(self.home, appid) if is_shortcut(appid) else None
        if game:
            # 0.8.22: a shortcut to a Linux program (an emulator): its folder, no scan, so the check says "a Linux game"
            native = game["dir"] if not game["windows"] else None
            root = game["dir"] if game["windows"] else None
            name = game["name"] if game["dir"] else name
            kind = learn_kind(game) if getattr(self, "learned", None) is not None else None
            if kind:
                # 0.8.26 (GitHub #3): a launcher that gave no game, or a program that may be a launcher: the game folder Vela
                # saw run for this shortcut (learn.py), while the shortcut still starts what it did
                sc_rec = shortcut_entry(self.home, appid)
                sig = shortcut_sig(sc_rec)
                entry = self.learned.get(appid, sig)
                if entry and not (kind == "linux" and entry.get("launcher")):
                    learned = (entry, sc_rec, kind)
                    root, native = entry["install_dir"], None
                    name = game["name"] or os.path.basename(root)
                else:
                    e = self.learned.entry(appid) or {}
                    if e.get("sig") in (None, sig) and e.get("launcher"):
                        pending = "launcher"  # it started another shortcut's game: a launcher, not one game
                    elif kind == "launcher":
                        pending = "start_once"  # the game has not run yet with the panel open: start it once
        res = {"appid": appid, "install_dir": root or native, "name": name, "engine": "", "exe_dir": None, "exe": None,
               "exe_rel": None, "candidates": [],
               "inputs": [], "anticheat": [ANTICHEAT_APPIDS[appid]] if appid in ANTICHEAT_APPIDS else []}
        if game:
            # NONSTEAM: the launcher that starts the game (None: the shortcut runs the game itself), its Wine prefix
            res.update({"launcher": game["launcher"], "prefix": game["prefix"], "compat_tool": game["compat_tool"]})
        ov_exe = self.get_override(appid).get("exe")
        if root:
            res.update(scan_dir(root, appid, override_exe=ov_exe))
        if learned:
            entry, sc_rec, kind = learned
            if not (ov_exe and root and _resolve_override_exe(root, ov_exe)):
                exe = os.path.join(root, entry["exe"])  # the exe that ran, not the biggest one in the folder
                res.update({"exe_dir": os.path.dirname(exe), "exe": os.path.basename(exe),
                            "exe_rel": _rel_posix(exe, root)})
            res.update({"launcher": res.get("launcher") or "learned", "prefix": entry.get("prefix") or res.get("prefix"),
                        "learned": {"folder": os.path.basename(root), "confirmed": bool(entry.get("confirmed")),
                                    "prefix": entry.get("prefix"), "markers": entry.get("markers"),
                                    "run_id": entry.get("run_id"), "kind": kind}})
            if entry.get("machine"):
                res["machine"] = entry["machine"]
        elif pending:
            res["pending"] = pending
        if is_shortcut(appid):
            profiles.link_shortcut(appid, res["exe"])  # 0.8.22: a shortcut of a profiled game gets that game's profile
        res["anticheat"] = anticheat_labels(res["anticheat"], appinfo_anticheat(self.home, appid))
        self.cache[appid] = (time.time(), res)
        return res

    def _md5(self, path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (st.st_size, st.st_mtime)
        hit = self.md5_cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
        value = md5(path)
        self.md5_cache[path] = (key, value)
        return value

    # -- where the kit is (0.8.20)

    def dx12_cfg(self, appid):
        """The settings-file entry (gamecfg) that makes a launcher's Unreal game start in DirectX 12, or None."""
        sc = self.scan(appid)
        if not sc.get("launcher") or sc.get("engine") != "Unreal":
            return None
        path = ue_engine_ini(sc.get("prefix"), sc.get("exe"))
        if not path:
            return None
        return {"root": "abs", "file": path, "format": "ini", "add": True, **UE_RHI}

    def kit_root(self, appid):
        return os.path.join(self.kits_dir, str(appid))

    def kit_files(self, appid):
        """The overlay's lower layer: what the game sees in its exe folder."""
        return os.path.join(self.kit_root(appid), "files")

    def _is_kit(self, d):
        return bool(d) and os.path.basename(d) == "files" and \
            os.path.normcase(os.path.dirname(os.path.dirname(os.path.normpath(d)))) == \
            os.path.normcase(os.path.normpath(self.kits_dir))

    @staticmethod
    def _read_json(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def where(self, appid, sc=None):
        """The folder Vela's files for the game are in: the kit (an overlay setup) or the game's exe folder (a copy setup,
        or not set up). None: the game was not found."""
        sc = sc or self.scan(appid)
        if not sc["exe_dir"]:
            return None
        k = self.kit_files(sc["appid"])
        return k if os.path.isfile(self._state_path(k)) else sc["exe_dir"]

    def install_mode(self, appid, sc=None):
        """"wrapper", "launcher" or "copy" for a game Vela is set up in, else None."""
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        if st is None:
            return None
        return st.get("mode", "launcher") if self._is_kit(d) else "copy"

    def setup_mode(self, appid, launch_options=None):
        """The game's mode, or the one a setup now would give it (_new_mode)."""
        return self.install_mode(appid) or self._new_mode(appid, launch_options)

    def _new_mode(self, appid, launch_options=None):
        """The device's overlay mode when the overlay works over this game's folder, else "copy". The Armada wrappers run
        from armada-game-launch: options without it (Steam's options as read) get the launcher token instead."""
        if self.new_mode not in ("wrapper", "launcher"):
            return "copy"
        if isinstance(launch_options, str) and launchopts.wrapped_cmd(launch_options):
            # V02 (audit 2026-11-09): eval $( echo "%command%" | sed ... ): no launcher can stand in front of that shell
            # command; the files go into the game folder and Vela's variables in front, which works with it
            return "copy"
        sc = self.scan(appid)
        if sc.get("launcher"):
            # NONSTEAM: the launcher starts the game, not Steam's command: an overlay around that command cannot hold it
            # (an AppImage launcher does not start inside bwrap, and one already open starts the game outside it; seen in
            # indiesaudi's launcher-games PR #3, 2026-11-16). The files go into the game folder, which every launch reads
            return "copy"
        if not sc["exe_dir"]:
            return "copy"
        stub = self.launcher_stub(appid, sc)
        if stub:
            # RSL (2026-11-22, RDR2 1174180): Steam starts the game through a launcher stub (PlayRDR2.exe -> Rockstar Games
            # Launcher -> RDR2.exe), which failed inside the overlay ("Unable to launch game, please verify your game
            # files"; the same launch without the overlay started the game). The files go into the game folder, as before
            # 0.8.20, with the backup and the restore of the copy setup
            if sc["appid"] not in self.__dict__.setdefault("_stub_said", set()):  # once per game (the panel asks often)
                self._stub_said.add(sc["appid"])
                self.log(f"sgsr3: {sc['appid']}: {stub} starts the game through its own launcher: files go into the game folder")
            return "copy"
        if not self.overlay_ok(appid, sc):
            return "copy"
        if self.new_mode == "wrapper" and isinstance(launch_options, str) and \
                "armada-game-launch" not in launch_options:
            return "launcher"
        return self.new_mode

    def overlay_ok(self, appid, sc=None):
        """bwrap's overlay works over the game's exe folder (probed with the launcher's own mounts, kept two minutes)."""
        sc = sc or self.scan(appid)
        hit = self._probes.get(sc["appid"])
        if hit and time.time() - hit[0] < 120:
            return hit[1]
        work = velakit.work_dir(sc["install_dir"], sc["exe_dir"], sc["appid"])
        try:
            ok, why = (self.probe or velakit.probe_game)(sc["exe_dir"], work,
                                                         os.path.join(self.kit_root(sc["appid"]), "probe"))
        except Exception as e:  # a probe that breaks means no overlay, never a failed setup
            ok, why = False, str(e)
        velakit.tidy_work(work)
        if not ok:
            self.log(f"sgsr3: {sc['appid']}: overlay not available ({why}): files go into the game folder")
        self._probes[sc["appid"]] = (time.time(), ok)
        return ok

    def launcher_stub(self, appid, sc=None):
        """RSL: the launcher stub (vela_launch.LAUNCHER_STUBS) Steam starts the game through, else None."""
        sc = sc or self.scan(appid)
        return vela_launch.launcher_stub(sc.get("exe_dir"), sc.get("install_dir"))

    def stub_move_pending(self, appid):
        """RSL / exFAT move: an overlay setup that must move to copy mode (launcher stub or moved to non-overlay FS like exFAT SD)."""
        if self.install_mode(appid) not in ("wrapper", "launcher"):
            return False
        if bool(self.launcher_stub(appid)):
            return True
        k = self._read_json(os.path.join(self.kit_root(appid), "launch.json")) or {}
        return bool(k.get("overlay_failed"))

    def migrate_pending(self, appid, launch_options=None):
        """A game set up by copying files into its folder that can move to the overlay (the panel does it, game closed)."""
        if self.install_mode(appid) != "copy":
            return False
        lo = launch_options
        if not isinstance(lo, str):
            d = self.where(appid)
            st = self.read_state(d) if d else None
            lo = (st or {}).get("launch_set") or (st or {}).get("launch_prev")
        return self._new_mode(appid, lo) != "copy"

    def kit_options(self, appid):
        """Vela's own options of an overlay setup (env before %command%, game arguments after it: what vela-launch
        applies); "%command%" when the game has none."""
        k = self._read_json(os.path.join(self.kit_root(appid), "launch.json")) or {}
        o = k.get("options")
        return o if k.get("on") and isinstance(o, str) else launchopts.CMD

    def set_kit_options(self, appid, options):
        path = os.path.join(self.kit_root(appid), "launch.json")
        k = self._read_json(path)
        if not k or not k.get("on") or not isinstance(options, str):
            return False
        if k.get("options") != options:
            k["options"] = options
            _atomic_write(path, json.dumps(k, indent=2).encode("utf-8"))
        return True

    def steam_options(self, appid, launch_options, on):
        """Launcher mode: Steam's options with the launcher token in front (on), or without exactly that token again.
        The player's tokens stay as they are (launchopts)."""
        if launch_options is None:
            return None
        path = os.path.join(self.kit_root(appid), "steam.json")
        rec = self._read_json(path)
        if on:
            if velakit.LAUNCHER_TOKEN in launchopts.words(launch_options):
                return launch_options
            if launchopts.wrapped_cmd(launch_options):
                # V02: options changed to a wrapped %command% after the setup: the launcher in front would start "eval" as a
                # program. They stay as the player wrote them (the game starts, without Vela)
                self.log(f"sgsr3: {appid}: launch options wrap %command% in a shell command, Vela's launcher is not put in front")
                return launch_options
            new, rec = launchopts.add(launch_options, [velakit.LAUNCHER_TOKEN])
            _atomic_write(path, json.dumps(rec).encode("utf-8"))
            return new
        new = launchopts.remove(launch_options, rec or {"env": [velakit.LAUNCHER_TOKEN]})
        if rec:
            os.replace(path, os.path.join(self.kit_root(appid), "steam.off.json"))
        return new

    def _write_launch(self, appid, sc, d, st, options, files):
        """launch.json: what vela-launch needs, nothing from the plugin."""
        k = {"on": True, "appid": str(appid), "mode": st.get("mode"), "game_dir": sc["exe_dir"], "layer": d,
             "work_dir": velakit.work_dir(sc["install_dir"], sc["exe_dir"], sc["appid"]), "files": sorted(files),
             "options": options if isinstance(options, str) else launchopts.CMD}
        if profiles.dx12_only(appid):  # DX12O: vela-launch decides at launch time from the game's own command (Steam's options untouched)
            k["dx12_only"] = True
        _atomic_write(os.path.join(self.kit_root(appid), "launch.json"), json.dumps(k, indent=2).encode("utf-8"))

    def kit_missing(self, appid):
        """KIT1 (2026-11-11, Control 870780): the files the kit's launch.json lists that are not in the kit (vela-launch leaves such a
        kit out of every launch: "kit incomplete"). [] for a whole kit, a kit that is off, or no overlay setup."""
        root = self.kit_root(appid)
        k = self._read_json(os.path.join(root, "launch.json")) or {}
        if not k.get("on") or not isinstance(k.get("layer"), str):
            return []
        return [rel for rel in k.get("files") or () if not os.path.isfile(os.path.join(k["layer"], *rel.split("/")))]

    def _sync_launch_files(self, appid, files):
        """KIT1: launch.json's "files" = what the kit holds for the options now. True when it was rewritten."""
        path = os.path.join(self.kit_root(appid), "launch.json")
        k = self._read_json(path)
        files = sorted(files)
        if not isinstance(k, dict) or not k.get("on") or sorted(k.get("files") or []) == files:
            return False
        old = sorted(k.get("files") or [])
        k["files"] = files
        _atomic_write(path, json.dumps(k, indent=2).encode("utf-8"))
        self.log(f"sgsr3: {appid}: kit list mended: launch.json listed {old}, the kit holds {files}")
        return True

    def left_out(self, appid, since):
        """V03c (audit 2026-11-09): vela-launch left the kit out of the launch that began at `since` (its last launch.log line
        says so and is not older than that start): the game runs without Vela. None: no such line, or not an overlay setup."""
        path = os.path.join(self.kit_root(appid), "launch.log")
        try:
            if since is None or os.path.getmtime(path) < since:
                return None
            with open(path, encoding="utf-8", errors="replace") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
        except OSError:
            return None
        last = lines[-1] if lines else ""
        return last.split("Vela left out of this launch:", 1)[1].strip() if "Vela left out of this launch:" in last else None

    def _launch_follow(self, appid, sc):
        """V03 (audit 2026-11-09): launch.json follows the game's folder. It was written only by enable; after the game was
        moved to another library vela-launch found no game_dir and left the kit out of every launch (the game ran without
        Vela, the panel said On). If the new filesystem cannot mount overlayfs (e.g. exFAT SD card), flag overlay_failed
        so the setup automatically migrates to copy mode. True when it was rewritten."""
        path = os.path.join(self.kit_root(appid), "launch.json")
        k = self._read_json(path)
        if not isinstance(k, dict) or not k.get("on") or not sc.get("exe_dir") or k.get("game_dir") == sc["exe_dir"]:
            return False
        old = k.get("game_dir")
        k["game_dir"] = sc["exe_dir"]
        k["work_dir"] = velakit.work_dir(sc["install_dir"], sc["exe_dir"], sc["appid"])
        self._probes.pop(str(appid), None)
        if self.probe is not None or self.new_mode in ("wrapper", "launcher"):
            if not self.overlay_ok(appid, sc):
                k["overlay_failed"] = True
            else:
                k.pop("overlay_failed", None)
        _atomic_write(path, json.dumps(k, indent=2).encode("utf-8"))
        self.log(f"sgsr3: {appid}: the game folder moved ({old} -> {sc['exe_dir']}): launch.json follows")
        return True

    def kits_uninstall(self):
        """V08 (audit 2026-11-09): the plugin is being uninstalled. Every kit that is on gets "on": false in its launch.json, so
        vela-launch (which lives outside the plugin) passes the game through, and "uninstalled": true, so a later plugin start
        can switch it on again (for Decky an update is an uninstall followed by an install). Returns the appids."""
        done = []
        try:
            names = sorted(os.listdir(self.kits_dir))
        except OSError:
            return done
        for appid in names:
            path = os.path.join(self.kits_dir, appid, "launch.json")
            k = self._read_json(path)
            if isinstance(k, dict) and k.get("on"):
                k["on"] = False
                k["uninstalled"] = True
                _atomic_write(path, json.dumps(k, indent=2).encode("utf-8"))
                done.append(appid)
        return done

    def kits_reinstall(self):
        """V08: plugin start. A kit an uninstall switched off is on again when its state still says the game is set up (a kit
        the player switched Off has no marker and stays off). Returns the appids switched on."""
        done = []
        try:
            names = sorted(os.listdir(self.kits_dir))
        except OSError:
            return done
        for appid in names:
            root = os.path.join(self.kits_dir, appid)
            path = os.path.join(root, "launch.json")
            k = self._read_json(path)
            if not isinstance(k, dict) or not k.get("uninstalled"):
                continue
            k.pop("uninstalled")
            if os.path.isfile(os.path.join(root, "state.json")):
                k["on"] = True
                done.append(appid)
            _atomic_write(path, json.dumps(k, indent=2).encode("utf-8"))
        return done

    def kits_sync_paths(self):
        """Repair stale settings-folder paths inside kits after a plugin folder rename (e.g. upscale -> Vela).
        Fixes launch.json 'layer' / VELA_NPU_LOG_FILE and kit OptiScaler.ini LogFileName so logs and overlays stay aligned."""
        fixed = []
        try:
            names = sorted(os.listdir(self.kits_dir))
        except OSError:
            return fixed
        settings_dir = getattr(self, "settings_dir", os.path.dirname(self.kits_dir))
        parent_dir = os.path.dirname(settings_dir)
        old_npu_prefixes = [os.path.join(parent_dir, old, "npu") for old in ("upscale", "Upscale")
                            if os.path.normcase(os.path.abspath(os.path.join(parent_dir, old))) != os.path.normcase(os.path.abspath(settings_dir))]
        new_npu_prefix = os.path.join(settings_dir, "npu")
        for appid in names:
            root = os.path.join(self.kits_dir, appid)
            files_dir = os.path.join(root, "files")
            if not os.path.isdir(files_dir):
                continue
            changed = False
            lpath = os.path.join(root, "launch.json")
            k = self._read_json(lpath)
            if isinstance(k, dict):
                lchanged = False
                if isinstance(k.get("layer"), str) and k["layer"] != files_dir:
                    k["layer"] = files_dir
                    lchanged = True
                opts = k.get("options")
                if isinstance(opts, str):
                    new_opts = opts
                    for old_p in old_npu_prefixes:
                        if old_p in new_opts:
                            new_opts = new_opts.replace(old_p, new_npu_prefix)
                    if new_opts != opts:
                        k["options"] = new_opts
                        lchanged = True
                if lchanged:
                    _atomic_write(lpath, json.dumps(k, indent=2).encode("utf-8"))
                    changed = True
            ini_path = os.path.join(files_dir, "OptiScaler.ini")
            if os.path.isfile(ini_path):
                try:
                    raw = open(ini_path, encoding="utf-8", errors="replace").read()
                    want_log = "LogFileName=" + wine_path(os.path.join(root, "OptiScaler.log"))
                    new_raw, n = re.subn(r"^LogFileName=Z:\S.*$", lambda _m: want_log, raw, count=1, flags=re.M)
                    if n and new_raw != raw:
                        _atomic_write(ini_path, new_raw.encode("utf-8"))
                        changed = True
                except OSError:
                    pass
            if changed:
                fixed.append(appid)
        return fixed

    def _kit_off(self, appid, st):
        """Off in an overlay setup: the launcher stops using the kit, the state is kept as state.off.json."""
        root = self.kit_root(appid)
        k = self._read_json(os.path.join(root, "launch.json")) or {}
        k["on"] = False
        _atomic_write(os.path.join(root, "launch.json"), json.dumps(k, indent=2).encode("utf-8"))
        os.replace(os.path.join(root, "state.json"), os.path.join(root, "state.off.json"))
        if k.get("work_dir"):
            velakit.tidy_work(k["work_dir"])

    def _log_path(self, d, kit):
        """The run log: in an overlay setup OptiScaler writes it into the kit's folder (LogFileName); the interceptor, and
        a copy setup, next to the game's exe."""
        if not self._is_kit(d):
            return (None if kit["static"] else self._ini_log(d)) or os.path.join(d, kit["log"])
        if kit["static"]:
            return os.path.join((self.read_state(d) or {}).get("exe_dir") or d, kit["log"])
        return os.path.join(os.path.dirname(d), kit["log"])

    @staticmethod
    def _ini_log(d):
        """The log file a copy setup's OptiScaler.ini names by its full path (a launcher's game, _ini_text), as a Linux path;
        None when the ini leaves the log next to the exe."""
        try:
            with open(os.path.join(d, "OptiScaler.ini"), encoding="utf-8", errors="replace") as f:
                m = re.search(r"^LogFileName=Z:(\\\S.*)$", f.read(), re.M)
        except OSError:
            return None
        return m.group(1).strip().replace("\\", "/") if m else None

    def kit(self, appid, proxy_dll=None):
        """What goes into the game folder: OptiScaler (files, assets, under proxy_dll) or, for a static_fsr2 profile, the
        interceptor DLL alone."""
        cfg = profiles.static_fsr2(appid)
        if cfg:
            return {"static": cfg, "proxy_dll": DEFAULT_PROXY_DLL, "installed": STATIC_INSTALLED, "runtime": STATIC_RUNTIME,
                    "src": {"dxgi.dll": os.path.join(os.path.dirname(self.assets), STATIC_ASSETS, "dxgi.dll"),
                            FSR4VK: os.path.join(self.assets, FSR4VK), FFX_DLL: os.path.join(self.assets, FFX_DLL)},
                    "log": "sgsr3intercept.log"}
        proxy = str(proxy_dll or "").strip().lower()
        if proxy not in PROXY_DLLS:
            proxy = self.proxy_dll(appid)
        installed = [proxy] + [rel for rel in INSTALLED if rel != DEFAULT_PROXY_DLL]
        src = {proxy: os.path.join(self.assets, "OptiScaler.dll")}
        for rel, a in ASSET_OF.items():
            if rel != DEFAULT_PROXY_DLL:
                src[rel] = os.path.join(self.assets, *a.split("/"))
        src[AMDXC] = os.path.join(self.home, AMDXC_DIR, AMDXC)
        src[FSR4VK] = os.path.join(self.assets, FSR4VK)
        return {"static": None, "proxy_dll": proxy, "installed": installed, "runtime": RUNTIME, "src": src, "log": "OptiScaler.log"}

    def static_ratio(self, appid, exe_dir):
        """The upscale ratio of the interceptor's last calibration: its log in the game folder, else the one kept when
        Vela was last switched off (sgsr3-logs); None before the first run."""
        for path in (os.path.join(exe_dir, STATIC_RUNTIME[0]), os.path.join(self.logs_dir, f"{appid}-{STATIC_RUNTIME[0]}")):
            r = log_ratio(static_log_summary(path))
            if r:
                return r
        return None

    def dll_md5(self):
        """md5 of the DLL the plugin carries, from the file itself: a new build dropped into assets/sgsr3 needs no
        VERSION.json edit to be recognised in the games."""
        return self._md5(os.path.join(self.assets, "OptiScaler.dll")) or self.version.get("md5")

    def ffx_available(self):
        """The FidelityFX SDK DX12 DLL (FSR 3.1) is in the plugin."""
        return os.path.isfile(os.path.join(self.assets, FFX_DLL))

    def fsr4_available(self):
        """FSR 4 can be a model: AMD's driver library is on the console and the FidelityFX SDK DLL is in the plugin.
        Off (0.5.3): on the console the fork reports "fsr4: false" for the Adreno even with Fsr4ForceModel=2 (the
        driver library is never loaded), and its FFX backend crashed Into the Dead when the game released a feature
        (FFXFeatureDx12::~FFXFeatureDx12 on the delayed-destroy thread, 29.10)."""
        return os.path.isfile(os.path.join(self.assets, FSR4VK))

    def fsr3_available(self):
        """0.8.2: FSR 3.1 can be a live model: the fork has patch 0014 (VERSION.json "fsr3_live") and the
        FidelityFX SDK DLL is in the plugin."""
        return self.ffx_available() and bool(self.version.get("fsr3_live"))

    def dittosr_available(self):
        """DITTO (0.8.23): DittoSR can be a live model: FSR 3 can (its fallback, the same FFX backend), the fork loads DittoSR
        (VERSION.json "dittosr_live") and the plugin carries DittoSR's DLL and its settings (assets/sgsr3/dittosr/)."""
        return self.fsr3_available() and bool(self.version.get("dittosr_live")) and \
            all(os.path.isfile(os.path.join(self.assets, *rel.split("/"))) for rel in DITTO_FILES)

    def anf_available(self):
        """ANF (branch anf-model): the DLL the plugin carries has the model (VERSION.json "anf_live": fork patches 0050-0054). The NPU side
        (package 18 families, chip, NPU ready) is checked by main._models; without this key ANF stays hidden."""
        return bool(self.version.get("anf_live"))

    def ffxvk_available(self):
        """VK1: AMD's FidelityFX SDK 1.1.4 Vulkan DLL (FSR 3.1 in a native Vulkan game) is in the plugin."""
        return os.path.isfile(os.path.join(self.assets, FFXVK_DLL))

    def fsr4_driver(self):
        """AMD's driver FSR 4 route (FFX backend + amdxcffx64.dll): off, see FSR4_READY."""
        return FSR4_READY and os.path.isfile(os.path.join(self.home, AMDXC_DIR, AMDXC)) and self.ffx_available()

    def _log(self, path, since):
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = ("opti", st.st_size, st.st_mtime, since)
        hit = self.log_cache.get(path)
        if not hit or hit[0] != key:
            hit = (key, log_summary(path, since))
            self.log_cache[path] = hit
        return hit[1]

    def _static_log(self, path, since):
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = ("static", st.st_size, st.st_mtime, since)
        hit = self.log_cache.get(path)
        if not hit or hit[0] != key:
            hit = (key, static_log_summary(path, since))
            self.log_cache[path] = hit
        return hit[1]

    def _state_path(self, d):
        if self._is_kit(d):
            return os.path.join(os.path.dirname(d), "state.json")
        return os.path.join(d, STATE_DIR, "state.json")

    def _bdir(self, d):
        if self._is_kit(d):
            return os.path.join(os.path.dirname(d), "backup")
        return os.path.join(d, STATE_DIR, "backup")

    def read_state(self, exe_dir):
        try:
            with open(self._state_path(exe_dir), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError, TypeError):
            return None

    def _write_state(self, exe_dir, st):
        _atomic_write(self._state_path(exe_dir), json.dumps(st, indent=2).encode("utf-8"))

    def launch_set(self, appid):
        """The launch options this module recorded for the game (None: not set up)."""
        d = self.where(appid)
        st = self.read_state(d) if d else None
        return None if st is None else st.get("launch_set")

    def api_args(self, appid):
        """0.8.15: the API flags of the game's own Steam launch entries (appinfo_api_args)."""
        return appinfo_api_args(self.home, appid)

    @staticmethod
    def record(st):
        """What Vela added to the game's launch options (0.8.17 states keep it; older ones: legacy_record)."""
        if isinstance((st or {}).get("added"), dict):
            return {**launchopts.empty_record(), **st["added"]}
        st = st or {}
        return legacy_record(st.get("launch_prev"), st.get("launch_set"), st.get("dx12_added", False))

    def launch_legacy(self, appid):
        """0.8.17: the game was set up by an older Vela (no record of what it added): the panel's launch_fix migrates it."""
        d = self.where(appid)
        st = self.read_state(d) if d else None
        return bool(st) and not isinstance(st.get("added"), dict)

    def migrate_launch(self, appid, launch):
        """0.8.17: a setup made before 0.8.17 gets its record. When Steam's options are still the ones Vela wrote, they are
        rebuilt from the player's options before Vela with the same tokens of Vela's: what 0.8.16 and older took out of
        them (VKD3D_FEATURE_LEVEL=12_2, VKD3D_SHADER_MODEL=6_6, the player's -dx12 ...) comes back. Options the player edited
        since are kept as they are. launch: Steam's options without the NPU layer's tokens. Returns the options to set."""
        d = self.where(appid)
        st = self.read_state(d) if d else None
        if not st or isinstance(st.get("added"), dict):
            return launch
        rec = self.record(st)
        prev, mine = st.get("launch_prev"), st.get("launch_set")
        if launch is not None and launch == mine and isinstance(prev, str):
            new, rec = launchopts.add(prev, rec["env"], rec["args"])
            st["launch_set"] = launch = new
            st["dx12_added"] = DX12_ARG in rec["args"]
        st["added"] = rec
        self._write_state(d, st)
        self.log(f"sgsr3: {appid}: launch options of an older Vela: Vela's own tokens {rec}, launch: {launch}")
        return launch

    def dx12_fix_pending(self, appid):
        """0.8.15: a -dx12 Vela added is still in the options of a game whose Steam launch entries pass their own API flag.
        0.8.17: only Vela's own -dx12 (the record); a flag the player had (Bright Memory's -dx12 / -dx11) is his."""
        d = self.where(appid)
        st = self.read_state(d) if d else None
        if not st or st.get("kind", "optiscaler") != "optiscaler":
            return False
        return DX12_ARG in self.record(st)["args"] and bool(self.api_args(appid))

    def drop_our_dx12(self, appid):
        """dx12_fix_pending: Vela's -dx12 out of the record and of the recorded options. True: done."""
        if not self.dx12_fix_pending(appid):
            return False
        d = self.where(appid)
        st = self.read_state(d)
        rec = self.record(st)
        rec["args"] = [a for a in rec["args"] if a != DX12_ARG]
        st["launch_set"] = launchopts.remove(st.get("launch_set"), {"args": [DX12_ARG]})
        st["added"], st["dx12_added"] = rec, False
        self._write_state(d, st)
        self.log(f"sgsr3: {appid}: API flag out of the launch options (the game's Steam launch entries pass "
                 f"{sorted(self.api_args(appid))})")
        return True

    def rewrite_launch_set(self, appid, fn):
        """0.8.15: the recorded launch options through fn (the undo compares Steam's options with them). True: changed."""
        d = self.where(appid)
        st = self.read_state(d) if d else None
        if st is None or not isinstance(st.get("launch_set"), str):
            return False
        new = fn(st["launch_set"])
        if new == st["launch_set"]:
            return False
        st["launch_set"] = new
        if isinstance(st.get("added"), dict):  # a token fn took out is not Vela's to take out again
            left = launchopts.words(new)
            st["added"] = {**st["added"], "env": [t for t in st["added"].get("env", []) if t in left],
                           "args": [t for t in st["added"].get("args", []) if t in left]}
        self._write_state(d, st)
        return True

    def static_dxgi(self, d, st, kit):
        """0.8.11: the interceptor dxgi.dll in a static_fsr2 game: "ours" (the plugin's build), "old" (an older build of
        ours: the hash recorded at install, a build an earlier version shipped, or -- an install before 0.8.11 recorded
        none -- not written since our last install), "foreign" (anything else: a game update, a verify, another mod),
        "missing"."""
        target = os.path.join(d, "dxgi.dll")
        cur = self._md5(target)
        if not cur:
            return "missing"
        if cur == self._md5(kit["src"]["dxgi.dll"]):
            return "ours"
        orig = (st.get("files") or {}).get("dxgi.dll") or {}
        if orig.get("existed") and cur == orig.get("md5"):
            return "foreign"  # the game's own file is back (verify)
        if cur == st.get("dxgi_md5") or cur in OLD_STATIC_DXGI:
            return "old"
        if st.get("dxgi_md5"):
            return "foreign"
        try:
            written = os.path.getmtime(target)
        except OSError:
            return "foreign"
        return "old" if written <= float(st.get("updated_at") or st.get("installed_at") or 0) + 2 else "foreign"

    def kit_dxgi(self, d, st):
        """V20 (audit 2026-11-09): the OptiScaler kit's proxy DLL (dxgi.dll by default, or user-selected proxy_dll),
        told apart like static_dxgi does for the static kit:
        "ours" (the plugin's build), "old" (an older build of ours: the hash Vela recorded when it wrote the file; a setup
        made before this fix recorded none: then a file not written since Vela's last write), "foreign" (anything else: the
        game's own file back after a verify, another mod), "missing"; None: the plugin's own DLL is not there to compare."""
        ours = self.dll_md5()
        if not ours:
            return None
        proxy = str((st or {}).get("proxy_dll") or DEFAULT_PROXY_DLL).strip().lower()
        if proxy not in PROXY_DLLS:
            proxy = DEFAULT_PROXY_DLL
        target = os.path.join(d, proxy)
        cur = self._md5(target)
        if not cur:
            return "missing"
        if cur == ours:
            return "ours"
        orig = (st.get("files") or {}).get(proxy) or {}
        if orig.get("existed") and cur == orig.get("md5"):
            return "foreign"  # the game's own file is back (verify)
        if st.get("dxgi_md5"):
            return "old" if cur == st["dxgi_md5"] else "foreign"
        try:
            written = os.path.getmtime(target)
        except OSError:
            return "foreign"
        return "old" if written <= float(st.get("updated_at") or st.get("installed_at") or 0) + 2 else "foreign"

    def _refresh_static(self, appid, d, st, kit):
        """0.8.11: the static_fsr2 kit follows the plugin like OptiScaler's does (game closed: the caller checks): an older
        interceptor of ours and the FSR 4 provider we put there are replaced; a foreign dxgi.dll is never touched (the
        panel shows "Game files changed"). The game's own files stay in the backup. Returns True when copied."""
        ours = self._md5(kit["src"]["dxgi.dll"])
        state = self.static_dxgi(d, st, kit)
        target = os.path.join(d, "dxgi.dll")
        old_md5 = self._md5(target)
        vk = os.path.join(d, FSR4VK)
        src_vk = kit["src"][FSR4VK]
        vk_old = FSR4VK in st.get("files", {}) and os.path.isfile(src_vk) and self._md5(vk) != self._md5(src_vk)
        if state == "missing" and ours:
            state = "old"  # 0.8.15: a missing interceptor goes back like an older one (a foreign one never is touched)
        copied_dxgi = bool(state == "old" and ours)
        if copied_dxgi:
            _atomic_copy(kit["src"]["dxgi.dll"], target)
        if vk_old:
            _atomic_copy(src_vk, vk)
        if state in ("ours", "old") and ours and st.get("dxgi_md5") != ours:
            st["dxgi_md5"] = ours  # an install before 0.8.11: record the hash once
            if state == "ours" and not vk_old:
                self._write_state(d, st)
                return False
        if not copied_dxgi and not vk_old:
            return False
        st["updated_at"] = time.time()
        self._write_state(d, st)
        self.log(f"sgsr3: {appid} interceptor updated (game closed): "
                 + (f"dxgi.dll {(old_md5 or '')[:8]} -> {(ours or '')[:8]}" if copied_dxgi else "dxgi.dll current")
                 + (f", {FSR4VK} -> {(self._md5(src_vk) or '')[:8]}" if vk_old else ""))
        return True

    def _game_own(self, d, st, sc, rel):
        """V10 (audit 2026-11-09): whether the game has its own file rel in its exe folder. A copy setup: the backup record
        (what was there before Vela's file). An overlay setup: the game's exe folder itself; the record is about the kit's
        folder, which never held the game's file, so it said "none" always and Vela's SDK 1.1.4 amd_fidelityfx_dx12.dll was
        mounted over a game's own (possibly newer) one."""
        if d and self._is_kit(d):
            exe = (sc or {}).get("exe_dir") or st.get("exe_dir")
            return bool(exe) and os.path.isfile(os.path.join(exe, *rel.split("/")))
        return bool((st.get("files") or {}).get(rel, {}).get("existed"))

    def _kit_wanted(self, kit, clean, st, d=None, sc=None):
        """The kit files (besides OptiScaler.ini) Vela puts into the game folder for these options: the DLL and OptiPatcher
        always, the FidelityFX DLL / AMD's driver library / the FSR 4 provider while a model needs them (enable() and the
        repair use the same list). d, sc (V10): where the setup is and the game's scan (_game_own)."""
        fsr4 = not kit["static"] and self.fsr4_driver()
        fsr3 = self.ffx_available() if kit["static"] else self.fsr3_available()
        ditto = not kit["static"] and self.dittosr_available()  # DITTO: OptiScaler kits only (the interceptor has no DittoSR)
        out = set()
        for rel in kit["installed"]:
            if rel == "OptiScaler.ini":
                continue
            if rel not in OPTIONAL or (rel == FFX_DLL and fsr4) or \
                    (rel == FFX_DLL and fsr3 and not self._game_own(d, st, sc, rel)) or \
                    (rel == AMDXC and fsr4) or (rel == FSR4VK and self.fsr4_available()) or \
                    (rel in DITTO_FILES and ditto) or \
                    (rel == FFXVK_DLL and fsr3 and not kit["static"] and self.ffxvk_available() and
                     not self._game_own(d, st, sc, rel)):
                out.add(rel)
        return out

    def _ini_text(self, sc, opts, d=None):
        extra = {"log_file": wine_path(os.path.join(os.path.dirname(d), "OptiScaler.log"))} if self._is_kit(d) else {}
        if not extra and sc.get("learned"):
            # a launcher may run the game from a temporary copy of its exe folder (Xodus Nexus): a log "next to the exe" would
            # be written there and go with it. It goes to Vela's own folder instead
            os.makedirs(self.logs_dir, exist_ok=True)
            extra = {"log_file": wine_path(os.path.join(self.logs_dir, f"{sc['appid']}-OptiScaler.log"))}
        if (d is not None and not self._is_kit(d)) or is_shortcut(sc.get("appid")):
            extra["vela_live_path"] = wine_path(f"/tmp/vela-live/{sc['appid']}.ini")
        with open(os.path.join(self.assets, "OptiScaler.ini"), encoding="utf-8", newline="") as f:
            return make_ini(f.read(), {**opts, "appid": sc["appid"], "exe": sc.get("exe"), "inputs": sc.get("inputs"),
                                       "fsr_pattern": fsr_pattern(sc),
                                       "fsr4_driver": self.fsr4_driver(),
                                       "live_model": live_model(sc["appid"]), **extra})

    def refresh_dll(self, appid):
        """V14 (audit 2026-11-09): the full check (_refresh_dll below), then the kit's files as they are now are remembered for
        kit_unchanged, so the 10 s loop can skip the full check while nothing touched them."""
        out = self._refresh_dll(appid)
        self._stamps[str(appid)] = {p: self._stat(p) for p in self._kit_paths(appid)}
        return out

    @staticmethod
    def _stat(path):
        try:
            st = os.stat(path)
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _kit_paths(self, appid):
        """The files the full check looks after: every kit file the state lists, OptiScaler.ini, the state, launch.json."""
        sc = self.scan(appid)
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        if st is None:
            return []
        paths = [os.path.join(d, *rel.split("/")) for rel in sorted(st.get("files") or {})]
        paths += [os.path.join(d, "OptiScaler.ini"), self._state_path(d)]
        if self._is_kit(d):
            paths.append(os.path.join(self.kit_root(appid), "launch.json"))
        return paths

    def kit_unchanged(self, appid):
        """V14: True when every file refresh_dll looked after still has the size and time it had then (one stat per file: no
        folder walk, no ini build). False: never checked in this plugin run, or a file is gone / changed (another plugin's
        install or uninstall in the same folder, 0.8.15): the caller runs the full check now."""
        was = self._stamps.get(str(appid))
        return was is not None and all(self._stat(p) == v for p, v in was.items())

    def _refresh_dll(self, appid):
        """The kit in a closed game Vela is on in follows the plugin and is whole (the caller checks the game is closed; the
        user restarts the game himself; the game's own files stay in the backup). Returns True when anything was written.
        0.5.4: an older dxgi.dll of ours is replaced. 0.8.11: the static_fsr2 interceptor too (_refresh_static).
        0.8.15 (seen with Bright Memory: Infinite): EVERY kit file is checked, each written atomically (tmp + rename), and
        nothing is ever deleted: a missing or changed dxgi.dll / OptiPatcher.asi / FSR 4 provider / FidelityFX DLL goes back,
        and OptiScaler.ini is rewritten when it is missing or not the one Vela writes for the game's options (another plugin's
        ini had LogLevel=1, Debug: ~23k lines in 90 s). Before, only dxgi.dll and the provider came back and the ini stayed
        gone. What removed them that night: the Decky OptiScaler plugin's install + uninstall in the same folder (its log
        00:07:01, its profile and manifest gone 00:07:09; its uninstall deletes the files its marker lists), then Vela's own
        "Off" with the game running restored the backup (that plugin's dxgi.dll and ini) and stopped on the restore check of
        the running game's OptiScaler.log, leaving Vela on with those files (disable(): runtime files are not checked now)."""
        sc = self.scan(appid)
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        kit = self.kit(appid, proxy_dll=st.get("proxy_dll") if st else None)
        moved = st is not None and self._is_kit(d) and self._launch_follow(appid, sc)  # V03: the game folder moved
        if st is not None and kit["static"] and st.get("kind") == "static_fsr2":
            return self._refresh_static(appid, d, st, kit) or moved
        if st is None or kit["static"] or st.get("kind", "optiscaler") != "optiscaler":
            return False
        opts = dict(DEFAULT_OPTS)
        opts.update(self.migrate(st.get("opts")))
        st.setdefault("files", {})
        bdir = self._bdir(d)
        fixed = []
        wanted = self._kit_wanted(kit, opts, st, d, sc)
        if self._is_kit(d) and FFX_DLL not in wanted and self._game_own(d, st, sc, FFX_DLL):
            # V10: a kit an older Vela set up carries Vela's FidelityFX DLL although the game has its own: Vela's copy goes
            # out of the kit (Vela's own folder; only a file that IS Vela's build), so nothing is mounted over the game's
            target = os.path.join(d, FFX_DLL)
            if os.path.isfile(target) and self._md5(target) == self._md5(kit["src"].get(FFX_DLL)):
                os.remove(target)
                fixed.append(f"{FFX_DLL} out of the kit (the game has its own)")
        self._note_dirs(d, st, wanted)
        for rel in sorted(wanted):
            src = kit["src"].get(rel)
            want = self._md5(src) if src else None
            target = os.path.join(d, *rel.split("/"))
            if not want or self._md5(target) == want:
                continue
            if rel not in st["files"]:
                st["files"][rel] = self._backup_one(d, bdir, rel)  # an install that did not list it: the game's file first
            _atomic_copy(src, target)
            fixed.append(rel)
        if self._is_kit(d):
            # KIT1: launch.json lists exactly what the kit holds for these options (V10 above took Vela's FidelityFX DLL out of
            # Control's kit and left it in the list: vela-launch refused the kit on every launch). A wanted file still missing is
            # an error in the log (and kit_missing() in the status), never a silent Vela-off
            gone = [rel for rel in sorted(wanted) if not os.path.isfile(os.path.join(d, *rel.split("/")))]
            if gone:
                self.log(f"sgsr3: {appid}: ERROR kit incomplete: {', '.join(gone)} missing (no source in the plugin?)")
            if self._sync_launch_files(appid, sorted(wanted) + ["OptiScaler.ini"]):
                fixed.append("launch.json files")
        try:
            ini = self._ini_text(sc, opts, d)
        except OSError:
            ini = None  # the plugin's template is missing: leave the game's ini as it is
        if ini is not None:
            ini_path = os.path.join(d, "OptiScaler.ini")
            try:
                with open(ini_path, encoding="utf-8", newline="") as f:
                    cur = f.read()
            except (OSError, UnicodeDecodeError):
                cur = None
            if cur != ini:
                _atomic_write(ini_path, ini.encode("utf-8"))
                fixed.append("OptiScaler.ini")
        if not fixed:
            return bool(moved)
        proxy = kit["proxy_dll"]
        st.update({"version": self.version.get("dll", ""), "updated_at": time.time(),
                   "proxy_dll": proxy,
                   "dxgi_md5": self._md5(kit["src"][proxy])})  # V20: the build in the kit now (kit_dxgi)
        self._write_state(d, st)
        self.log(f"sgsr3: {appid} kit repaired (game closed): {', '.join(fixed)}"
                 + (f"; {proxy} updated to {self.version.get('dll', '')}" if proxy in fixed else ""))
        return True

    def status(self, appid, run_since=None):
        """run_since (V03, audit 2026-11-09): when the game's current run started; a log older than it is the previous run's and
        is not shown (a run that started without Vela showed "Works" from the last good run's log)."""
        sc = self.scan(appid)
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        other = bool(sc["exe_dir"]) and os.path.isfile(os.path.join(sc["exe_dir"], OTHER_OPTISCALER))
        out = {"scan": sc, "available": bool(sc["exe_dir"]) and not sc["anticheat"], "installed": st is not None,
               "opts": dict(DEFAULT_OPTS), "version": self.version.get("dll", ""), "intact": None, "log": None,
               "fsr4_available": self.fsr4_available(), "fsr3_available": self.fsr3_available(),
               "dittosr_available": self.dittosr_available(), "anf_available": self.anf_available(), "other_optiscaler": other, "menu_hint": menu_hint(sc),
               "profile": profiles.public(sc["appid"]),
               "kit_missing": self.kit_missing(sc["appid"]) if st is not None and self._is_kit(d) else []}  # KIT1
        out["opts"] = resolve_mode({**DEFAULT_OPTS, **profiles.defaults(sc["appid"])}, sc["appid"])
        out["modes"] = {m: dict(zip(("algo", "ratio"), profiles.mode_config(sc["appid"], m, MODE_CONFIG[m])))
                        for m in MODE_CONFIG}
        kit = self.kit(sc["appid"], proxy_dll=st.get("proxy_dll") if st else None)
        ov = self.get_override(sc["appid"])
        out["target"] = {
            "exe": sc.get("exe_rel"),
            "exe_override": ov.get("exe"),
            "proxy_dll": kit["proxy_dll"],
            "proxy_override": None if kit["static"] else ov.get("proxy_dll"),
            "proxy_options": [DEFAULT_PROXY_DLL] if kit["static"] else list(PROXY_DLLS),
            "candidates": sc.get("candidates") or [],
            "static_fsr2": bool(kit["static"]),
        }
        out["static_fsr2"] = kit["static"]
        if kit["static"]:
            out["opts"] = {**out["opts"], "algo": "student" if kit["static"].get("algo", "ai") == "ai" else "v1f"}
            # 0.8.3-re: the interceptor's live models; FSR 3.1 needs only the SDK DLL (no fork patch)
            out["fsr3_available"] = self.ffx_available()
            out["dittosr_available"] = False  # DITTO: the interceptor has no DittoSR
            out["anf_available"] = False      # ANF: the interceptor has no ANF
            out["live_models"] = ["fsr4", "fsr4fast", "fsr3", "sgsr2"]  # 0.8.13: no Vela AI / SR in the panel
        if st:
            opts = dict(DEFAULT_OPTS)
            opts.update(self.migrate(st.get("opts")))
            out["opts"] = opts
            out["installed_version"] = st.get("version", "")
            out["install_mode"] = st.get("mode", "launcher") if self._is_kit(d) else "copy"
            if kit["static"]:
                # 0.8.11: an older interceptor of ours is not "changed" (refresh_dll replaces it while the game is closed)
                sd = self.static_dxgi(d, st, kit) if os.path.isfile(kit["src"]["dxgi.dll"]) else None
                out["intact"] = None if sd is None else sd in ("ours", "old")
                out["dxgi_old"] = sd == "old"
            else:
                sd = self.kit_dxgi(d, st)  # V20: an older build of ours is not "changed" either
                out["intact"] = None if sd is None else sd in ("ours", "old")
                out["dxgi_old"] = sd == "old"
            path = self._log_path(d, kit)
            if kit["static"]:
                out["log"] = self._static_log(path, max(st.get("installed_at", 0) or 0, run_since or 0))
                # amax follows the game's FSR 2 mode: when the last run had another ratio than the launch options
                # were made for, the panel re-applies them (game closed) -- amax_stale
                m = _RX_VAMAX.search(st.get("launch_set") or "")
                want = amax_str(self.static_ratio(sc["appid"], sc["exe_dir"]) or 2.0, STATIC_AMAX_FIXED)
                # no key = the interceptor's own 0; launch options of 0.4.11-0.4.14 carry VELA_AMAX=0.6 -> re-applied
                out["amax"] = {"set": m.group(1) if m else None, "want": want,
                               "stale": float(m.group(1) if m else 0) != float(want)}
            else:
                out["log"] = self._log(path, max(st.get("installed_at", 0) or 0, run_since or 0))
        cfg_api, cfg_adapter = rdr2_system_xml(sc.get("prefix")) if sc.get("appid") == "1174180" else (None, None)
        out["api"] = (out.get("log") or {}).get("observed_api") or cfg_api
        if cfg_adapter is not None:
            out["adapter_index"] = cfg_adapter
        return out

    # -- enable / reconfigure

    @staticmethod
    def migrate(opts):
        """Options saved by 0.3.x (no mode): "custom", so their algorithm and ratio stay as the player chose."""
        opts = dict(opts or {})
        if opts and "mode" not in opts:
            opts["mode"] = "custom"
        return opts

    @staticmethod
    def clean_opts(opts, base=None):
        clean = dict(DEFAULT_OPTS)
        clean.update(base or {})
        clean.update({k: (opts or {})[k] for k in DEFAULT_OPTS if k in (opts or {})})
        if clean["algo"] not in ALGOS:
            raise ValueError(f"unknown algorithm {clean['algo']}")
        if clean["ratio"] not in RATIOS:
            raise ValueError(f"unknown ratio {clean['ratio']}")
        if clean["fps"] not in FPS_LIMITS:
            raise ValueError(f"unknown frame-rate limit {clean['fps']}")
        if clean["smooth"] not in SMOOTH:
            raise ValueError(f"unknown smoothing {clean['smooth']}")
        if clean["mode"] not in MODES:
            raise ValueError(f"unknown mode {clean['mode']}")
        if clean["model"] not in MODELS:
            raise ValueError(f"unknown model {clean['model']}")
        if clean["res"] not in RESES:
            raise ValueError(f"unknown resolution {clean['res']}")
        clean.pop("fg", None)  # NOFG: an older Vela's SGSR-FG choice is not kept
        clean["latency"] = bool(clean["latency"])
        return clean

    def enable(self, appid, opts, launch_options, resolution=None, mode=None):
        """Install (or update the options of) SGSR 3 for the game. Returns the launch options to set."""
        sc = self.scan(appid, fresh=True)
        if sc["anticheat"]:
            raise RuntimeError(f"anti-cheat in the game ({', '.join(sc['anticheat'])}), SGSR 3 is not installed")
        if not sc["exe_dir"]:
            raise RuntimeError("the game's Windows exe was not found" if sc["install_dir"] else "the game is not installed")
        d = self.where(appid, sc)
        st = self.read_state(d)
        kit = self.kit(appid, proxy_dll=st.get("proxy_dll") if st else None)
        proxy = kit["proxy_dll"]
        if kit["static"]:
            if not os.path.isfile(kit["src"]["dxgi.dll"]):
                raise RuntimeError(f"plugin file assets/{STATIC_ASSETS}/dxgi.dll is missing")
        else:
            for asset in REQUIRED_ASSETS:
                if not os.path.isfile(os.path.join(self.assets, asset)):
                    raise RuntimeError(f"plugin file assets/sgsr3/{asset} is missing")
        if st is None:
            # 0.8.20: a new setup goes into the kit when the overlay works (mode: what main planned with Steam's options)
            mode = mode or self._new_mode(appid)
            if mode != "copy":
                d = self.kit_files(appid)
        else:
            mode = st.get("mode", "launcher") if self._is_kit(d) else "copy"
        if st is None and launch_options is None:
            # 0.8.17: never set up a game on options Vela could not read (0.8.16 wrote its own over the player's)
            raise RuntimeError(NOT_READ)
        clean = resolve_mode(self.clean_opts(opts, {**profiles.defaults(appid), **self.migrate((st or {}).get("opts"))}),
                             appid)
        if kit["static"]:  # the game's FSR 2 sets the render size; Vela AI / SR as the profile says, no smoothing
            clean.update({"algo": "student" if kit["static"].get("algo", "ai") == "ai" else "v1f", "ratio": "game"})
        if st is None:
            st = self._backup(d, launch_options, resolution, kit, mode)
        else:
            self._backup_missing(d, st, kit)
        rec = self.record(st)
        if launch_options is None:
            # Steam's options not read (the LL / FG cleanup at plugin start): the files change, the launch options and
            # the record stay; the panel sends Steam's options later (llfg_pending) and they get the same exact edit
            new_launch, dx12_added = st.get("launch_set"), st.get("dx12_added", False)
        elif kit["static"]:
            new_launch, rec = launch_build(launch_options, rec, "v1f", False,
                                           static_env(kit["static"], self.static_ratio(appid, d)))
        else:
            # "game" ratio: the fork takes amax from the real sizes itself
            amax = [f"OPTI_SGSR3_AMAX={amax_str(clean['ratio'])}"] \
                if AMAX_BY_RATIO and clean["algo"] == "student" and clean["ratio"] != "game" else []
            # NONSTEAM: no -dx12 for a launcher's game: arguments after %command% go to the launcher, not to the game
            new_launch, rec = launch_build(launch_options, rec, clean["algo"],
                                           sc["engine"] == "Unreal" and not sc.get("launcher"),
                                           profiles.env_tokens(appid) + amax +
                                           (smooth_env(clean["smooth"]) if clean["algo"] == "v1f" else []),
                                           bool(self.api_args(appid)),
                                           proxy_dll=proxy)
        if launch_options is not None:
            dx12_added = DX12_ARG in rec["args"]
        ini = None
        if not kit["static"]:
            ini = self._ini_text(sc, clean, d)
        bdir = self._bdir(d)
        wanted = self._kit_wanted(kit, clean, st, d, sc)
        self._note_dirs(d, st, wanted)
        for rel in kit["installed"]:
            target = os.path.join(d, *rel.split("/"))
            if rel == "OptiScaler.ini":
                _atomic_write(target, ini.encode("utf-8"))
            elif rel in wanted:
                _atomic_copy(kit["src"][rel], target)
            else:
                # not wanted now: whatever the game had there before us
                info = st["files"].get(rel, {"existed": False})
                if info.get("existed"):
                    if self._md5(target) != info.get("md5"):
                        _atomic_copy(os.path.join(bdir, *rel.split("/")), target)
                elif os.path.isfile(target):
                    os.remove(target)
        # 0.8.11 (static kit), V20 (every kit): the build Vela wrote, to tell an older build of ours from a foreign file
        st["proxy_dll"] = proxy
        st["dxgi_md5"] = self._md5(kit["src"][proxy])
        st.update({"opts": clean, "version": "static-fsr2" if kit["static"] else self.version.get("dll", ""),
                   "launch_set": new_launch, "kind": "static_fsr2" if kit["static"] else "optiscaler",
                   "dx12_added": dx12_added, "added": rec, "updated_at": time.time()})
        if self._is_kit(d):
            st.update({"mode": mode, "exe_dir": sc["exe_dir"], "install_dir": sc["install_dir"]})
        self._write_state(d, st)
        if self._is_kit(d):
            self._write_launch(appid, sc, d, st, new_launch,
                               sorted(wanted) + ([] if kit["static"] else ["OptiScaler.ini"]))
            missing = self.kit_missing(appid)
            if missing:  # KIT1: loud, not a kit vela-launch refuses on every launch
                raise RuntimeError(f"kit incomplete: {', '.join(missing)} missing in {d}")
        self.log(f"sgsr3: {appid} on in {d} ({mode}): {clean}, launch: {new_launch}, Vela's tokens: {rec}")
        return {"launch_options": new_launch if launch_options is not None else None, "status": self.status(appid)}

    def set_ini(self, appid, opts):
        """Rewrite only OptiScaler.ini (low latency / frame-rate limit changed): no launch option change."""
        sc = self.scan(appid)
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        if st is None or self.kit(appid)["static"]:
            return None  # the interceptor has no ini (low latency / FPS limit are OptiScaler's)
        clean = resolve_mode(self.clean_opts(opts, self.migrate(st.get("opts"))), appid)
        _atomic_write(os.path.join(d, "OptiScaler.ini"), self._ini_text(sc, clean, d).encode("utf-8"))
        st.update({"opts": clean, "updated_at": time.time()})
        self._write_state(d, st)
        return self.status(appid)

    @staticmethod
    def _note_dirs(d, st, wanted):
        """DITTO: a folder of ours (OUR_DIRS) a wanted file is about to create is recorded in dirs_created, so Off removes it
        again (a setup made before 0.8.23 never listed dittosr/)."""
        made = st.setdefault("dirs_created", [])
        for rel in OUR_DIRS:
            if any(w.startswith(rel + "/") for w in wanted) and rel not in made and \
                    not os.path.isdir(os.path.join(d, *rel.split("/"))):
                made.append(rel)

    def _backup_one(self, d, bdir, rel):
        src = os.path.join(d, *rel.split("/"))
        if os.path.isfile(src):
            dst = os.path.join(bdir, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                shutil.copy2(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
            return {"existed": True, "md5": md5(src), "size": os.path.getsize(src)}
        return {"existed": False}

    def _backup(self, d, launch_options, resolution, kit=None, mode=None):
        kit = kit or self.kit("")
        bdir = self._bdir(d)
        os.makedirs(bdir, exist_ok=True)
        files = {rel: self._backup_one(d, bdir, rel) for rel in kit["installed"] + kit["runtime"]}
        dirs_created = [] if kit["static"] else \
            [rel for rel in OUR_DIRS if not os.path.isdir(os.path.join(d, *rel.split("/")))]
        st = {"files": files, "dirs_created": dirs_created, "installed_at": time.time(),
              "launch_prev": launch_options, "resolution_prev": resolution, "dx12_added": False}
        if self._is_kit(d):
            st["mode"] = mode
        # state first: if anything below fails, disable() can still put things back
        self._write_state(d, st)
        return st

    def _backup_missing(self, d, st, kit=None):
        """An install from an older plugin version did not list every file this one may write: back those up now,
        before they are touched (they are still the game's)."""
        kit = kit or self.kit("")
        missing = [rel for rel in kit["installed"] + kit["runtime"] if rel not in st["files"]]
        if missing:
            bdir = self._bdir(d)
            for rel in missing:
                st["files"][rel] = self._backup_one(d, bdir, rel)
            self._write_state(d, st)

    # -- disable

    def disable(self, appid, launch_options):
        """Put back what was there before. Returns the launch options and resolution override to restore."""
        sc = self.scan(appid, fresh=True)
        d = self.where(appid, sc)
        st = self.read_state(d) if d else None
        if st is None:
            raise RuntimeError("SGSR 3 is not installed in this game")
        bdir = self._bdir(d)
        kit = self.kit(appid, proxy_dll=st.get("proxy_dll"))
        self._keep_log(d, appid, st, kit["log"], self._log_path(d, kit))
        # every file the state lists (an install of the other kind before a profile change is undone as well)
        for rel in list(dict.fromkeys(kit["installed"] + kit["runtime"] + list(st["files"]))):
            info = st["files"].get(rel)
            if info is None:
                continue  # an older plugin version's install never touched this file
            path = os.path.join(d, *rel.split("/"))
            if info.get("existed"):
                _atomic_copy(os.path.join(bdir, *rel.split("/")), path)
            elif os.path.isfile(path):
                os.remove(path)
        for rel in sorted(st.get("dirs_created", []), key=len, reverse=True):
            try:
                os.rmdir(os.path.join(d, *rel.split("/")))
            except OSError:
                pass  # not empty: something else was put there, leave it
        restored = launch_off(launch_options, st.get("launch_prev"), st.get("launch_set"), st.get("dx12_added", False),
                              self.record(st))
        # 0.8.15: only the files Vela put in are checked; a runtime file (OptiScaler.log) is written by a running game
        # (Bright Memory 00:15:41: the check failed on it after every file was restored, and Vela stayed on half-undone)
        runtime = set(kit["runtime"]) | set(RUNTIME) | set(STATIC_RUNTIME)
        changed = [rel for rel, info in st["files"].items() if info.get("existed") and rel not in runtime
                   and md5(os.path.join(d, *rel.split("/"))) != info.get("md5")]
        if changed:
            raise RuntimeError(f"restore check failed for {', '.join(changed)}; backup kept in {STATE_DIR}")
        if self._is_kit(d):
            self._kit_off(appid, st)  # nothing was in the game folder
        else:
            shutil.rmtree(os.path.join(d, STATE_DIR), ignore_errors=True)
        self.log(f"sgsr3: {appid} off, files restored in {d}, launch: {restored}")
        return {"launch_options": restored, "resolution": st.get("resolution_prev"), "status": self.status(appid)}

    # 0.8.13: every run's log is kept (the next launch overwrites the game folder's one): the last KEEP_RUNS per
    # game in <settings>/sgsr3-logs/<appid>-<YYYYmmdd-HHMMSS>.log (the log's own time = the end of that run), older ones
    # moved into sgsr3-logs/_old (never deleted)
    KEEP_RUNS = 5

    def keep_runs(self, appid, running):
        """Copy the game's last log (sgsr3intercept.log / OptiScaler.log) while the game is closed, once per run.
        Returns the new file's path or None. The reconcile loop calls it every 10 s, so the log of a run is saved
        before the game can start again and overwrite it."""
        if running:
            return None
        sc = self.scan(appid)
        d = self.where(appid, sc) if sc.get("exe_dir") else None
        st = self.read_state(d) if d else None
        if st is None:
            return None
        path = self._log_path(d, self.kit(appid))
        try:
            mtime = os.path.getmtime(path)
            if mtime < st.get("installed_at", 0) or os.path.getsize(path) == 0:
                return None
        except OSError:
            return None
        name = f"{appid}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(mtime))}.log"
        dst = os.path.join(self.logs_dir, name)
        if os.path.exists(dst) or os.path.exists(os.path.join(self.logs_dir, "_old", name)):
            return None
        try:
            os.makedirs(self.logs_dir, exist_ok=True)
            shutil.copyfile(path, dst + ".part")
            os.replace(dst + ".part", dst)
        except OSError as e:
            self.log(f"sgsr3: {appid} log not kept: {e}")
            return None
        self._trim_runs(appid)
        return dst

    def _trim_runs(self, appid):
        rx = re.compile(re.escape(str(appid)) + r"-\d{8}-\d{6}\.log$")
        try:
            runs = sorted(n for n in os.listdir(self.logs_dir) if rx.match(n))
        except OSError:
            return
        if len(runs) <= self.KEEP_RUNS:
            return
        old = os.path.join(self.logs_dir, "_old")
        os.makedirs(old, exist_ok=True)
        for n in runs[:-self.KEEP_RUNS]:
            try:
                _safe_replace(os.path.join(self.logs_dir, n), os.path.join(old, n))
            except OSError as e:
                self.log(f"sgsr3: {appid} log {n} not moved: {e}")

    def _keep_log(self, d, appid, st, name="OptiScaler.log", path=None):
        """The log of the runs (OptiScaler.log or the interceptor's) goes to the settings folder instead of being lost."""
        path = path or os.path.join(d, name)
        try:
            if os.path.getmtime(path) < st.get("installed_at", 0):
                return
            os.makedirs(self.logs_dir, exist_ok=True)
            shutil.copyfile(path, os.path.join(self.logs_dir, f"{appid}-{name}"))
        except OSError:
            pass
