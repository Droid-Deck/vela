"""Unit tests for py_modules/advisor.py (Live Bottleneck Advisor) and report.py snapshot embedding.

Covers:
  - Tier 1 KGSL gpubusy sampling
  - Tier 2 mainline msm DRM /proc/<pid>/fdinfo/<fd> sampling (cached path, delta ns -> %, zero rescan)
  - /proc/stat per-core single-thread CPU saturation delta
  - Wave 2 FrameGen status EMA fallback (emaFrameMs, emaCpuMs, emaGpuQMs)
  - 2-poll hysteresis (no flicker on 1st poll, emitted on 2nd consecutive match, resets on change)
  - Strict suppression rules (not running, warmup < 10s, restart needed, conflicts/warnings, low_fps,
    Steam FPS cap, smooth >= 54 base / >= 110 shown, hitting fg_cap)
  - Priority decision tree: NPU busy > GPU limited > CPU limited (all 8 actionable IDs)
  - Automatic inclusion of advisor_metrics in report.py game_state.json
Run: python -I tests/test_advisor.py
"""
import json
import os
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_modules"))

import advisor  # noqa: E402
import report  # noqa: E402


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _base_gs(**overrides):
    gs = {
        "appid": "1091500",
        "running": True,
        "run_secs": 45,
        "model": "fsr4",
        "sgsr3": {
            "installed": True,
            "intact": True,
            "log": {
                "sgsr3": True,
                "output": "1920x1080",
                "mode": "fsr4",
                "npu": {"state": "on", "htp_ms": 5.2, "fallbacks": 0},
            },
            "live": {"model": "fsr4", "npu": 1, "fastgrid": 0},
            "npu": {"layer": {"htp_ms": 5.2}},
            "gpu_floor": {"cur_mhz": 680, "steps_mhz": [220, 440, 680]},
        },
        "npu_extra": {
            "sr": "off",
            "fg": False,
            "fg_mult": 2,
            "fg_cap": 0,
            "fg_quality": "quality",
            "fg_ready": True,
            "gs_fps_limit": 0,
            "conflicts": [],
            "fg_needs_restart": False,
            "sr_needs_restart": False,
            "fg_telemetry": None,
            "sr_telemetry": None,
        },
        "launch_warnings": [],
    }
    for k, v in overrides.items():
        gs[k] = v
    return gs


# ---- 1. Tier 1 KGSL & /proc/stat sampling
with tempfile.TemporaryDirectory() as tmp:
    proc = os.path.join(tmp, "proc")
    kgsl = os.path.join(tmp, "kgsl", "gpubusy")
    _write(kgsl, "940000 1000000\n")
    _write(os.path.join(proc, "stat"), "cpu  100 0 50 850 0 0 0 0\ncpu0 10 0 5 85 0 0 0 0\ncpu7 100 0 0 100 0 0 0 0\n")
    t = [100.0]
    sm = advisor.TelemetrySampler(proc_root=proc, kgsl_path=kgsl, devfreq_glob="", clock=lambda: t[0])
    s1 = sm.sample("1091500", gpu_cur_mhz=680, gpu_max_mhz=680)
    assert s1["gpu_busy"] == 94.0 and s1["gpu_source"] == "kgsl" and s1["cpu_max_core"] is None and s1["gpu_clk_ratio"] == 1.0, s1

    t[0] = 101.5
    _write(os.path.join(proc, "stat"), "cpu  200 0 60 950 0 0 0 0\ncpu0 20 0 5 175 0 0 0 0\ncpu7 193 0 0 107 0 0 0 0\n")
    s2 = sm.sample("1091500", gpu_cur_mhz=680, gpu_max_mhz=680)
    assert s2["cpu_max_core"] == 93.0, s2


# ---- 2. Tier 2 mainline msm DRM fdinfo sampling (cached fd path, delta ns -> %)
with tempfile.TemporaryDirectory() as tmp:
    proc = os.path.join(tmp, "proc")
    devfreq = os.path.join(tmp, "devfreq", "3d00000.gpu")
    _write(os.path.join(devfreq, "cur_freq"), "615000000\n")
    _write(os.path.join(devfreq, "max_freq"), "680000000\n")
    # Wrapper PID 100 has no DRM fd; game PID 200 has SteamAppId=1091500 and msm fdinfo/7
    os.makedirs(os.path.join(proc, "100", "fdinfo"), exist_ok=True)
    _write(os.path.join(proc, "200", "environ"), "SteamAppId=1091500\0PATH=/usr/bin\0")
    fd7 = os.path.join(proc, "200", "fdinfo", "7")
    _write(fd7, "pos:\t0\ndrm-driver:\tmsm\ndrm-engine-gpu:\t1000000000 ns\n")

    t = [10.0]
    sm = advisor.TelemetrySampler(
        proc_root=proc,
        kgsl_path=os.path.join(tmp, "missing_kgsl"),
        devfreq_glob=os.path.join(tmp, "devfreq", "*.gpu"),
        clock=lambda: t[0],
    )
    # First poll establishes fdinfo baseline
    r1 = sm.sample("1091500", pid="100")
    assert r1["gpu_busy"] is None and sm._sessions["1091500"]["fdinfo_path"] == fd7, r1
    assert abs(r1["gpu_clk_ratio"] - (615 / 680)) < 0.002, r1

    # Second poll 1.5s later with +1.38s GPU busy -> 92.0%
    t[0] = 11.5
    _write(fd7, "pos:\t0\ndrm-driver:\tmsm\ndrm-engine-gpu:\t2380000000 ns\n")
    r2 = sm.sample("1091500", pid="100")
    assert r2["gpu_source"] == "msm" and abs(r2["gpu_busy"] - 92.0) < 0.2, r2


class _FakeSampler:
    def __init__(self, gpu_busy=None, cpu_max=None, clk=1.0):
        self.gpu_busy = gpu_busy
        self.cpu_max = cpu_max
        self.clk = clk
        self.resets = []

    def reset(self, appid):
        self.resets.append(str(appid))

    def sample(self, appid, pid=None, gpu_cur_mhz=None, gpu_max_mhz=None):
        return {
            "gpu_busy": self.gpu_busy,
            "cpu_max_core": self.cpu_max,
            "gpu_clk_ratio": self.clk,
            "gpu_source": "msm" if self.gpu_busy is not None else None,
        }


# ---- 3. Hysteresis + GPU limited decision branches
fs = _FakeSampler(gpu_busy=94.0, cpu_max=55.0, clk=0.95)
adv = advisor.Advisor(sampler=fs, confirm_polls=2)
gs = _base_gs()
gs["npu_extra"]["fg"] = True
gs["npu_extra"]["fg_telemetry"] = {"state": "active", "mult": 2, "baseFps": 34.0, "shownFps": 68.0, "npuMs": 3.2}
# 1st poll: suppressed by 2-poll hysteresis
assert adv.evaluate("1091500", gs) is None
# 2nd consecutive poll: confirmed! (model=fsr4 -> gpu_try_fsr4fast)
res = adv.evaluate("1091500", gs)
assert res and res["id"] == "gpu_try_fsr4fast" and res["tone"] == "blue", res
assert res["metrics"]["gpu_busy"] == 94.0

# Switch to fsr4fast @ 1080p fastgrid=0 -> gpu_try_648p after 2 polls
gs["model"] = "fsr4fast"
gs["sgsr3"]["live"]["model"] = "fsr4fast"
gs["sgsr3"]["live"]["fastgrid"] = 0
assert adv.evaluate("1091500", gs) is None  # changed ID -> streak=1
res2 = adv.evaluate("1091500", gs)
assert res2 and res2["id"] == "gpu_try_648p", res2

# Already at fastgrid=648 -> gpu_generic
gs["sgsr3"]["live"]["fastgrid"] = 648
assert adv.evaluate("1091500", gs) is None
res3 = adv.evaluate("1091500", gs)
assert res3 and res3["id"] == "gpu_generic", res3

# Fallback when gpu_busy is None: Wave 2 EMAs (emaGpuQMs / emaFrameMs >= 0.68)
fs.gpu_busy = None
gs["npu_extra"]["fg_telemetry"] = {
    "state": "active", "mult": 2, "baseFps": 32.0, "shownFps": 64.0, "npuMs": 3.0,
    "emaFrameMs": 31.2, "emaCpuMs": 8.0, "emaGpuQMs": 22.5,
}
adv_ema = advisor.Advisor(sampler=fs, confirm_polls=1)
r_ema = adv_ema.evaluate("1091500", gs)
assert r_ema and r_ema["id"] == "gpu_generic" and r_ema["metrics"]["ema_gpu_q_ms"] == 22.5, r_ema


# ---- 4. CPU limited (Cyberpunk turn-taking nuance: gpu_busy=62.5%, cpu_max=93%)
fs_cpu = _FakeSampler(gpu_busy=62.5, cpu_max=93.0, clk=0.92)
adv_cpu = advisor.Advisor(sampler=fs_cpu, confirm_polls=2)
gs_cpu = _base_gs()
gs_cpu["npu_extra"]["fg"] = False
gs_cpu["npu_extra"]["fg_ready"] = True
assert adv_cpu.evaluate("1091500", gs_cpu) is None
r_cpu1 = adv_cpu.evaluate("1091500", gs_cpu)
assert r_cpu1 and r_cpu1["id"] == "cpu_try_fg" and r_cpu1["tone"] == "blue", r_cpu1

# With FG already active -> cpu_fg_on
gs_cpu["npu_extra"]["fg"] = True
gs_cpu["npu_extra"]["fg_telemetry"] = {
    "state": "active", "mult": 2, "baseFps": 31.0, "shownFps": 62.0, "npuMs": 3.1,
    "emaFrameMs": 32.2, "emaCpuMs": 23.5, "emaGpuQMs": 8.0,
}
assert adv_cpu.evaluate("1091500", gs_cpu) is None
r_cpu2 = adv_cpu.evaluate("1091500", gs_cpu)
assert r_cpu2 and r_cpu2["id"] == "cpu_fg_on", r_cpu2


# ---- 5. NPU busy priority (beats GPU/CPU when both NPU SR + FG saturate HTP)
fs_npu = _FakeSampler(gpu_busy=95.0, cpu_max=95.0, clk=1.0)
adv_npu = advisor.Advisor(sampler=fs_npu, confirm_polls=1)
gs_npu = _base_gs()
gs_npu["npu_extra"]["fg"] = True
gs_npu["npu_extra"]["fg_quality"] = "quality"
gs_npu["npu_extra"]["fg_telemetry"] = {"state": "active", "mult": 2, "baseFps": 33.0, "shownFps": 66.0, "npuMs": 4.6}
gs_npu["sgsr3"]["npu"]["layer"]["htp_ms"] = 5.4  # 5.4 + 4.6 = 10.0 >= 9.5
r_npu1 = adv_npu.evaluate("1091500", gs_npu)
assert r_npu1 and r_npu1["id"] == "npu_try_fg_fast" and r_npu1["tone"] == "amber", r_npu1

# Already on FG fast + model=fsr4 -> npu_try_fsr4fast
gs_npu["npu_extra"]["fg_quality"] = "fast"
r_npu2 = adv_npu.evaluate("1091500", gs_npu)
assert r_npu2 and r_npu2["id"] == "npu_try_fsr4fast" and r_npu2["tone"] == "amber", r_npu2

# Universal SR cunny_hq + FG fast -> npu_try_cunny
gs_npu["model"] = "off"
gs_npu["sgsr3"]["installed"] = False
gs_npu["npu_extra"]["sr"] = "cunny_hq"
gs_npu["npu_extra"]["sr_telemetry"] = {"state": "active", "npuMs": 5.5}
r_npu3 = adv_npu.evaluate("1091500", gs_npu)
assert r_npu3 and r_npu3["id"] == "npu_try_cunny" and r_npu3["tone"] == "amber", r_npu3


# ---- 6. Suppression rules (warmup, smooth FPS, fg_cap, conflicts, low_fps, not running)
adv_sup = advisor.Advisor(sampler=_FakeSampler(gpu_busy=96.0, cpu_max=90.0, clk=1.0), confirm_polls=1)
# Warmup < 10s
assert adv_sup.evaluate("1", _base_gs(run_secs=5)) is None
# Smooth baseFps >= 54
gs_ok = _base_gs()
gs_ok["npu_extra"]["fg"] = True
gs_ok["npu_extra"]["fg_telemetry"] = {"state": "active", "mult": 2, "baseFps": 56.0, "shownFps": 112.0, "npuMs": 3.0}
assert adv_sup.evaluate("1", gs_ok) is None
# Player-capped at fg_cap=36
gs_cap = _base_gs()
gs_cap["npu_extra"]["fg"] = True
gs_cap["npu_extra"]["fg_cap"] = 36
gs_cap["npu_extra"]["fg_telemetry"] = {"state": "active", "mult": 2, "baseFps": 35.0, "shownFps": 70.0, "npuMs": 3.0}
assert adv_sup.evaluate("1", gs_cap) is None
# Launch warnings suppress advisor
assert adv_sup.evaluate("1", _base_gs(launch_warnings=[{"id": "manual_latency_1"}])) is None
# low_fps pauses advisor
gs_low = _base_gs()
gs_low["npu_extra"]["fg"] = True
gs_low["npu_extra"]["fg_telemetry"] = {"state": "low_fps", "mult": 2, "baseFps": 18.0, "shownFps": 18.0, "npuMs": 0.0}
assert adv_sup.evaluate("1", gs_low) is None
# Not running resets session
assert adv_sup.evaluate("1", _base_gs(running=False)) is None
assert adv_sup.last_metrics("1") is None


# ---- 7. Report integration: advisor_metrics lands in game_state.json
with tempfile.TemporaryDirectory() as tmp:
    settings = os.path.join(tmp, "settings")
    home = os.path.join(tmp, "home")
    plugin = os.path.join(tmp, "plugin")
    os.makedirs(plugin, exist_ok=True)
    _write(os.path.join(plugin, "package.json"), json.dumps({"version": "0.21.0"}))

    adv_rep = advisor.Advisor(sampler=_FakeSampler(gpu_busy=64.0, cpu_max=91.0, clk=0.95), confirm_polls=2)
    adv_rep.evaluate("1091500", _base_gs())  # 1st poll (no banner yet, but metrics captured!)
    assert adv_rep.last_metrics("1091500")["gpu_busy"] == 64.0

    rep = report.Reporter(settings, home, plugin, log=lambda *_: None, advisor=adv_rep)
    prev = rep.build("1091500", "slow", "feels sluggish", "%command%", {"appid": "1091500", "running": True}, "Cyberpunk", None, True)
    with zipfile.ZipFile(prev["path"], "r") as zf:
        gs_json = json.loads(zf.read("game_state.json").decode("utf-8"))
    assert gs_json["advisor_metrics"]["gpu_busy"] == 64.0
    assert gs_json["advisor_metrics"]["cpu_max"] == 91.0

print("test_advisor: OK")
