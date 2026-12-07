"""Unit tests for Wave 5A forward-compat shields and safe launch option warnings.

Covers:
  - vela_launch.inject_no_descriptor_heap & vela_launch.plan():
      * injects VKD3D_CONFIG=no_descriptor_heap when unset
      * preserves existing tokens (e.g. no_upload_hvv -> no_upload_hvv,no_descriptor_heap)
      * idempotent (never duplicates no_descriptor_heap)
      * respects explicit player descriptor_heap opt-in
      * merge_env handles multi-token VKD3D_CONFIG cleanly
  - sgsr3.detect_launch_warnings():
      * warns on manual VKD3D_SWAPCHAIN_LATENCY_FRAMES=1 and DXVK_MAX_FRAME_LATENCY=1 across chips
      * 1-click removal via npu_extra.NpuExtra.remove_conflict() strips ONLY those tokens
      * CRITICAL: NEVER warns on or strips tu_enable_ssbo_emulation=true (RP6 Adreno 740 safety rule)
Run: python -I tests/test_launch_warnings.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_modules"))

import npu_extra  # noqa: E402
import sgsr3  # noqa: E402
import vela_launch  # noqa: E402


# ---- 1. no_descriptor_heap shield in vela_launch.py
assert vela_launch.inject_no_descriptor_heap({})["VKD3D_CONFIG"] == "no_descriptor_heap"
assert (
    vela_launch.inject_no_descriptor_heap({"VKD3D_CONFIG": "no_upload_hvv"})["VKD3D_CONFIG"]
    == "no_upload_hvv,no_descriptor_heap"
)
# Idempotent
once = vela_launch.inject_no_descriptor_heap({"VKD3D_CONFIG": "dxr11,no_upload_hvv"})
twice = vela_launch.inject_no_descriptor_heap(once)
assert twice["VKD3D_CONFIG"] == "dxr11,no_upload_hvv,no_descriptor_heap", twice
# Explicit player descriptor_heap opt-in is respected
explicit = vela_launch.inject_no_descriptor_heap({"VKD3D_CONFIG": "descriptor_heap,dxr11"})
assert explicit["VKD3D_CONFIG"] == "descriptor_heap,dxr11", explicit
# Multi-token merge_env preserves order and deduplicates
m = vela_launch.merge_env(
    {"VKD3D_CONFIG": "dxr11,no_upload_hvv"},
    {"VKD3D_CONFIG": "no_upload_hvv,no_descriptor_heap"},
)
assert m["VKD3D_CONFIG"] == "dxr11,no_upload_hvv,no_descriptor_heap", m

# End-to-end vela_launch.plan() attaches no_descriptor_heap for Cyberpunk kit (with no_upload_hvv)
with tempfile.TemporaryDirectory() as tmp:
    kits = os.path.join(tmp, "kits")
    game = os.path.join(tmp, "game")
    layer = os.path.join(tmp, "layer")
    work = os.path.join(tmp, "work")
    os.makedirs(game)
    os.makedirs(layer)
    os.makedirs(os.path.join(kits, "1091500"))
    with open(os.path.join(layer, "dxgi.dll"), "wb") as f:
        f.write(b"opti")
    with open(os.path.join(kits, "1091500", "launch.json"), "w", encoding="utf-8") as f:
        json.dump({
            "on": True,
            "game_dir": game,
            "layer": layer,
            "work_dir": work,
            "files": ["dxgi.dll"],
            "options": 'WINEDLLOVERRIDES="dxgi=n,b" VKD3D_CONFIG=no_upload_hvv %command%',
        }, f)

    class _Ok:
        returncode = 0
        stderr = b""

    _, penv = vela_launch.plan(
        ["/game/Cyberpunk2077.exe"],
        {"SteamAppId": "1091500", "tu_enable_ssbo_emulation": "true"},
        kits=kits,
        run=lambda *a, **kw: _Ok(),
    )
    assert penv["VKD3D_CONFIG"] == "no_upload_hvv,no_descriptor_heap", penv
    # CRITICAL: tu_enable_ssbo_emulation=true is strictly preserved untouched!
    assert penv["tu_enable_ssbo_emulation"] == "true", penv


# ---- 2. Safe launch option warnings (LATENCY_FRAMES=1 / DXVK_MAX_FRAME_LATENCY=1)
w_vkd = sgsr3.detect_launch_warnings(
    "VKD3D_SWAPCHAIN_LATENCY_FRAMES=1 MANGOHUD=1 %command%",
    dev={"soc": "SM8550", "gpu": "Adreno 740"},
    appid="1091500",
)
assert len(w_vkd) == 1 and w_vkd[0]["id"] == "manual_latency_1", w_vkd
assert w_vkd[0]["tokens"] == ["VKD3D_SWAPCHAIN_LATENCY_FRAMES=1"]
assert w_vkd[0]["scope"] == "both"

# Works on SM8750 / SM8850 too (not gated on A740!)
w_both = sgsr3.detect_launch_warnings(
    "VKD3D_SWAPCHAIN_LATENCY_FRAMES=1 DXVK_MAX_FRAME_LATENCY=1 %command%",
    dev={"soc": "SM8750", "gpu": "Adreno 830"},
    appid="1091500",
)
assert len(w_both) == 1 and w_both[0]["id"] == "manual_latency_1", w_both
assert w_both[0]["tokens"] == ["VKD3D_SWAPCHAIN_LATENCY_FRAMES=1", "DXVK_MAX_FRAME_LATENCY=1"]

# Value != 1 is not warned
assert sgsr3.detect_launch_warnings("VKD3D_SWAPCHAIN_LATENCY_FRAMES=2 DXVK_MAX_FRAME_LATENCY=3 %command%") == []
# After %command% is not treated as an env var
assert sgsr3.detect_launch_warnings("%command% VKD3D_SWAPCHAIN_LATENCY_FRAMES=1") == []

# CRITICAL RULE: NEVER warn on tu_enable_ssbo_emulation=true or =1!
for lo in (
    "tu_enable_ssbo_emulation=true %command%",
    "tu_enable_ssbo_emulation=1 %command%",
    "tu_enable_ssbo_emulation=true VKD3D_CONFIG=no_upload_hvv %command%",
):
    for dev in ({"soc": "SM8550", "gpu": "Adreno 740"}, {"soc": "SM8750", "gpu": "Adreno 830"}, None):
        got = sgsr3.detect_launch_warnings(lo, dev=dev, appid="1091500")
        assert got == [], (lo, dev, got)

# 1-click removal via NpuExtra.remove_conflict removes ONLY the latency token and keeps tu_enable_ssbo_emulation=true!
with tempfile.TemporaryDirectory() as tmp:
    nx = npu_extra.NpuExtra(tmp, tmp, tmp, log=lambda *_: None)
    orig = "tu_enable_ssbo_emulation=true VKD3D_SWAPCHAIN_LATENCY_FRAMES=1 MANGOHUD=1 %command% -skipStartScreen"
    cleaned = nx.remove_conflict("1091500", orig, w_vkd[0]["tokens"])
    assert "VKD3D_SWAPCHAIN_LATENCY_FRAMES=1" not in cleaned, cleaned
    assert "tu_enable_ssbo_emulation=true" in cleaned and "MANGOHUD=1" in cleaned and "-skipStartScreen" in cleaned, cleaned

print("test_launch_warnings: OK")
