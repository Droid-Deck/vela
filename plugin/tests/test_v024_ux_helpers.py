"""v0.24 UX, Issue #13, ArmadaOS/Mesa check, RDR2/multi-API helpers, dmesg filter & fastgrid tests.
Run: python -I tests/test_v024_ux_helpers.py"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "py_modules") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "py_modules"))

import advisor  # noqa: E402
import device  # noqa: E402
import npu  # noqa: E402
import npu_updater  # noqa: E402
import presets  # noqa: E402
import profiles  # noqa: E402
import report  # noqa: E402
import sgsr3  # noqa: E402

tmp = tempfile.mkdtemp(prefix="vela_v024_")

# 1. ArmadaOS / Mesa detection & warning
assert device.parse_mesa_version("mesa-vulkan-drivers-26.3.1-1.fc43.aarch64") == ("26.3.1", (26, 3, 1))
assert device.parse_mesa_version("mesa-vulkan-drivers-26.2.6-1.fc43.aarch64") == ("26.2.6", (26, 2, 6))
assert device.os_warning({"is_armada": True, "os_name": "ArmadaOS", "build_date": 20261115, "build_str": "20261115", "mesa": "26.2.6", "mesa_tuple": (26, 2, 6)}) == {
    "id": "outdated_os", "os": "20261115", "mesa": "26.2.6"
}
assert device.os_warning({"is_armada": True, "os_name": "ArmadaOS", "build_date": 20261205, "build_str": "20261205", "mesa": "26.3.1", "mesa_tuple": (26, 3, 1)}) is None
assert device.os_warning({"is_armada": True, "os_name": "ArmadaOS", "build_date": 20261205, "build_str": "20261205", "mesa": "26.2.0", "mesa_tuple": (26, 2, 0)})["mesa"] == "26.2.0"

# 2. Issue #13 self-check exit 4 UX & user updater
home = os.path.join(tmp, "home")
ugraph_dir = npu.user_graph_dir(home)
ulib_dir = npu.user_lib_dir(home)
os.makedirs(ugraph_dir, exist_ok=True)
os.makedirs(ulib_dir, exist_ok=True)
open(os.path.join(ugraph_dir, npu.FULL_GRAPHS[0]), "w", encoding="utf-8").close()
open(os.path.join(ulib_dir, npu.QNN_LIB), "w", encoding="utf-8").close()
diag_dir = os.path.join(tmp, "runtime", "vela-npu", "diag")
os.makedirs(diag_dir, exist_ok=True)
open(os.path.join(diag_dir, "status.json"), "w", encoding="utf-8").write(
    '{"last_error": "self-check exit 4"}\n'
)
cdsp_dummy = os.path.join(tmp, "fastrpc-cdsp")
open(cdsp_dummy, "w", encoding="utf-8").close()
n = npu.Npu(os.path.join(tmp, "assets"), home, os.path.join(tmp, "settings"),
            log=lambda *_: None, cdsp_nodes=(cdsp_dummy,), user_systemctl=lambda *a: "failed")
n._runtime_dir = os.path.join(tmp, "runtime")
assert n._selfcheck_disabled("user") is True
svc = n.service(fresh=True)
assert svc["selfcheck_failed"] is True and svc["reason"] == "selfcheck_failed", svc
assert presets.hint({"kind": "fsr4", "model": "fsr4"}, {"npu": {"layer_found": True, "service": svc}}) == {"id": "npu_selfcheck_off"}

# 3. RDR2 profile VulkanVRAM=8 & observed_api / launch warnings / generic Vulkan hints
assert profiles.PROFILES["1174180"]["ini"][("Spoofing", "VulkanVRAM")] == "8"
assert "rdr2.exe" in profiles.EXES
rdr_txt = "NVSDK_NGX_VULKAN_Init\nSelected GPU: llvmpipe (LLVM 19.1.0)\n"
assert sgsr3.observed_api(rdr_txt) == "vulkan"
assert sgsr3.log_llvmpipe(rdr_txt) is True

w_env = sgsr3.detect_launch_warnings("VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.aarch64.json %command%", {"soc": "SM8550"},
                                     s3_status={"api": "vulkan", "log": {"sgsr3": False}, "adapter_index": 2})
ids = {w["id"] for w in w_env}
assert ids >= {"llvmpipe_env", "adapter_index"}, ids

w_gpu = sgsr3.detect_launch_warnings("%command%", {"soc": "SM8550"},
                                     s3_status={"log": {"llvmpipe": True}, "api": "vulkan"})
assert {w["id"] for w in w_gpu} == {"llvmpipe_gpu"}

assert presets.hint(
    {"kind": "fsr4", "model": "fsr4"},
    {"log": {"sgsr3": False, "api": "vulkan"}, "has_dx12": True, "npu": {"layer_found": True, "service": {"installed": True, "running": True}}},
) == {"id": "vulkan_try_dx12"}
assert presets.hint(
    {"kind": "fsr4", "model": "fsr4"},
    {"vulkan": True, "has_dx12": True, "has_dlss": False, "log": {"sgsr3": True}, "npu": {"layer_found": True, "service": {"installed": True, "running": True}}},
) == {"id": "vulkan_no_dlss_dx12"}

# 4. advisor.py out_h == 1080 fastgrid guard
adv = advisor.Advisor()
adv.sampler.sample = lambda *a, **k: {"gpu_busy": 98.0, "cpu_max_core": 40.0, "gpu_clk_ratio": 1.0}
gs_720 = {
    "running": True,
    "model": "fsr4fast",
    "models": [{"id": "fsr4fast", "ok": True}],
    "device": {"soc": "SM8550"},
    "sgsr3": {"installed": True, "live": {"fastgrid": 0}, "log": {"sgsr3": True, "render": "640x360", "output": "1280x720", "fps": 26.0}},
    "npu_extra": {},
}
adv_720 = None
for _ in range(3):
    adv_720 = adv.evaluate("999", gs_720)
if adv_720:
    assert adv_720["id"] not in ("gpu_try_720p", "gpu_try_648p"), adv_720

# 5. report.py dmesg -T time-window filter (prevents old boot UCHE faults polluting later runs)
rep = report.Reporter(os.path.join(tmp, "settings"), home, ROOT, log=lambda *_: None)
now = time.time()
old_ts = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(now - 1800))
cur_ts = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(now))
fake_dmesg = (
    f"[{old_ts}] adreno 3d00000.gpu: fault addr=0xdead\n"
    f"[{cur_ts}] harmless usb message\n"
)
rep._cmd = lambda argv, timeout=10, user_systemd=False: (
    "" if argv[0] == "journalctl" else fake_dmesg
)
lines = rep.kernel_lines(int(now - 30), int(now + 10))
assert lines == [], f"old GPU fault leaked across time window: {lines}"
assert rep.kernel_empty is False and rep.kernel_total == 1

print("test_v024_ux_helpers OK")
