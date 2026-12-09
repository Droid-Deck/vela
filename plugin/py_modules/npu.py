"""Vela NPU (0.8.0): the FSR 4 network on the Hexagon NPU .

Three parts, two of them outside the plugin:
- the system component: fsr4npud, a host service that holds the HTP and listens on one abstract AF_UNIX socket per
  graph (@fsr4npud_nf4_k1h ...). Installed by the user (sysext + udev + units); a console may not have it. 0.8.21: package
  14 has one daemon for all graphs, unit vela-npu.service; package 13 and older have one unit per graph, and there
  vela-npu.service is the old Lite daemon or nothing, so a graph file of package 14 tells which names apply. "installed" =
  a socket or a graph file of the full network; "running" = a socket of the full network (the Lite socket @fsr4npud counts
  for nothing, and a console without the Lite daemon is complete).
- our native Vulkan layer VK_LAYER_VELA_npu: assets/npu/libVkLayer_VELA_npu.so. Its
  manifest goes to the user's implicit layer dir (~/.local/share/vulkan/implicit_layer.d, which pressure-vessel imports
  into the game's container) with the plugin's .so as an absolute path; it loads only with VELA_NPU=1 in the game's
  launch options. The manifest is there only while a game has the layer's tokens (sync_manifest). 0.8.15: a game Vela
  is set up in keeps the tokens whatever the model (the layer is idle when no model uses the NPU); the live key npu alone
  switches the NPU, so FSR 3 / SGSR 2 -> FSR 4 needs no restart.
- the fork (SGSR 3 / FSR 4 inside the game) reads the live key npu=0|1|2 (off / exact / async, live.py) and
  hands its FSR inputs to the layer; with no layer or no service it stays on its GPU path and says why in
  OptiScaler.log. The log lines both sides print are parsed by parse_fork / parse_layer below.
"""
import json
import os
import re
import subprocess
import time

import launchopts

LAYER_NAME = "VK_LAYER_VELA_npu"
LIB = "libVkLayer_VELA_npu.so"
MANIFEST = "VkLayer_VELA_npu.json"
ENABLE_ENV = ("VELA_NPU", "1")
DISABLE_ENV = ("DISABLE_VELA_NPU", "1")
# Vulkan GPU spoof, every native Vulkan game (owner 2026-11-24: no per-game list; AUDIT/vkreach/NOTES.md): while the player has a
# model on the DLSS path picked (presets.VK_DLSS_MODELS: FSR 4, FSR 4 Fast) the layer answers vendor 0x10de, the game offers DLSS,
# and the DLSS path is what Vela's FSR 4 rides on. Any other model, or Vela off: the tokens are out again.
VK_TOKENS = ("VELA_VK_SPOOF_GPU=nvidia", "VELA_VK_FSR4=1")

# 0.8.21: package 14: one daemon holds the sockets of all graphs
UNIT = "vela-npu.service"
# 0.8.3: the full FSR 4.1.1 network, graph nf4_exact, socket @fsr4npud_nf4_exact (the layer picks it from the provider's PROBE,
# VELA_NPU_F_GRAPH)
FULL_SOCKET = "fsr4npud_nf4_exact"
FULL_UNIT = UNIT
# 0.8.5: the 1080p performance preset runs the network + postpass K1 graph nf4_k1h; the other presets keep nf4_exact. Either
# socket listening = the full model can use the NPU.
K1H_SOCKET = "fsr4npud_nf4_k1h"
K1H_UNIT = UNIT
# 0.8.7 / 0.8.9: 1280x720 output runs graph nf4_k1h_360; the panel's 720p mode asks for this socket by name
K1H360_SOCKET = "fsr4npud_nf4_k1h_360"
K1H360_UNIT = UNIT
# 0.8.9: 1600x900 output runs graph nf4_k1h_450. The graph file tells package v8 from v7
K1H450_SOCKET = "fsr4npud_nf4_k1h_450"
K1H450_UNIT = UNIT
# the same units on package 13 and older (one instance per graph): such a console keeps working until the player updates
OLD_UNITS = {"full_unit": "vela-npu@nf4_exact.service", "k1h_unit": "vela-npu@nf4_k1h.service",
             "k1h360_unit": "vela-npu@nf4_k1h_360.service", "k1h450_unit": "vela-npu@nf4_k1h_450.service"}
GRAPH_DIR = "/usr/lib64/vela-npu"
USER_NPU_REL = os.path.join(".local", "share", "vela", "npu")


def user_graph_dir(home):
    """Rootless user-space NPU graph directory (~/.local/share/vela/npu/graphs)."""
    return os.path.join(home, USER_NPU_REL, "graphs") if home else ""


def user_lib_dir(home):
    """Rootless user-space NPU library directory (~/.local/share/vela/npu/lib)."""
    return os.path.join(home, USER_NPU_REL, "lib") if home else ""


def user_pack_dir(home):
    """Rootless user-space NPU VWP2 packs directory (~/.local/share/vela/npu/packs)."""
    return os.path.join(home, USER_NPU_REL, "packs") if home else ""
# ANF (package 18 candidate): the one daemon also serves the ANF families, sockets fsr4npud_anf<canvas>s32 (canvas = 2 x the render height:
# 360, 480, 540, 648, 720), graph files <family>.bin next to the FSR 4 graphs, 32 phase graphs each; a family loads when the game asks for it
# (--max-loaded-graphs 48). The graph files tell package 18 from 17.
ANF_FAMILIES = ("anf360s32", "anf480s32", "anf540s32", "anf648s32", "anf720s32")
# 0.9.1: the installer's check of the ANF families (install-vela-npu.sh, package 18, SM8550 and SM8650): ~/.local/share/vela/npu_anf_check,
# one line "<family> ok|FAILED <hash>" per family, plus "chip SM8650". Needed to offer ANF on a chip the families were not measured on
ANF_CHECK_FILE = os.path.join(".local", "share", "vela", "npu_anf_check")


def read_anf_check(home):
    """{"chip": str|None, "ok": [families that passed], "bad": [families that failed]} of the installer's file, or None (no file)."""
    try:
        with open(os.path.join(home, ANF_CHECK_FILE), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    out = {"chip": None, "ok": [], "bad": []}
    for ln in lines:
        w = ln.split()
        if len(w) >= 2 and w[0] == "chip":
            out["chip"] = w[1]
        elif len(w) >= 2 and w[0] in ANF_FAMILIES:
            out["ok" if w[1] == "ok" else "bad"].append(w[0])
    return out
K1H450_GRAPH = "nf4_k1h_450.bin"
# 0.8.14: FSR 4 Ultra Performance (render 1/3 of the window) runs its own graphs nf4up_k1h / _450 / _360 (sockets
# fsr4npud_nf4up_k1h*). The graph file tells v9 from v8.
# 0.8.21: package 14 adds 1600x904, 1440x810, 1280x800, 1152x648 and 960x540 (socket and graph named by the real rows)
UP_SOCKETS = {"1920x1080": "fsr4npud_nf4up_k1h", "1600x900": "fsr4npud_nf4up_k1h_450", "1280x720": "fsr4npud_nf4up_k1h_360",
              "1600x904": "fsr4npud_nf4up_k1h_452", "1440x810": "fsr4npud_nf4up_k1h_405", "1280x800": "fsr4npud_nf4up_k1h_400",
              "1152x648": "fsr4npud_nf4up_k1h_324", "960x540": "fsr4npud_nf4up_k1h_270"}
UP_GRAPH = "nf4up_k1h.bin"
# 0.8.21: the Performance graphs of those sizes. A graph file tells package 14 from 13.
SIZE_SOCKETS = {"1600x904": "fsr4npud_nf4_k1h_452", "1440x810": "fsr4npud_nf4_k1h_405", "1280x800": "fsr4npud_nf4_k1h_400",
                "1152x648": "fsr4npud_nf4_k1h_324", "960x540": "fsr4npud_nf4_k1h_270"}
SIZES_GRAPH = "nf4_k1h_452.bin"
# Tablet / external display 1440p & 1600p FSR 4 graphs (optional, v79/v81+)
HIRES_SOCKETS = {"2560x1440": "fsr4npud_nf4_k1h_720_1440p", "2560x1600": "fsr4npud_nf4_k1h_800_1600p"}
HIRES_GRAPHS = ("nf4_k1h_720_1440p.bin", "nf4_k1h_800_1600p.bin")
# 0.8.15: the full FSR 4 graphs, by their sockets (in /proc/net/unix as "@<name>"): the graph of each preset / output / Ultra
# Performance. The list is what "the NPU is there" means; the Lite socket (@fsr4npud) is not in it.
FULL_SOCKETS = (FULL_SOCKET, K1H_SOCKET, K1H360_SOCKET, K1H450_SOCKET) + tuple(UP_SOCKETS.values()) + tuple(SIZE_SOCKETS.values()) + tuple(HIRES_SOCKETS.values())
UP_UNIT = UNIT
# the graph files of the full network (sysext: GRAPH_DIR); any of them = the component is installed
# the Qualcomm QNN runtime; missing = an incomplete install (the public image carries it)
QNN_LIB = "libQnnHtp.so"
FULL_GRAPHS = ("nf4_exact.bin", "nf4_k1h.bin", "nf4_k1h_360.bin", K1H450_GRAPH, UP_GRAPH, SIZES_GRAPH) + HIRES_GRAPHS
# systemctl is asked for these, in this order, when no full daemon listens (the reason for the panel). It prints "inactive" even
# for a unit it does not know, so the first one asked decides: package 14 asks the one daemon; package 13 and older must not
# ask vela-npu.service, or their failed unit reads "inactive" (or the old Lite daemon "active"), and start at the second
STATE_UNITS = (UNIT, OLD_UNITS["k1h_unit"])
UNIT_UNKNOWN = "unknown"       # service()["unit_state"] when systemctl gave no answer at all
MODES = (0, 1, 2)              # live key npu: 0=off, 1=async (+1 frame), 2=exact (same frame, no extra latency)
CACHE_S = 30.0
LOG_TAIL = 256 * 1024

# ---- log lines (parse_fork / parse_layer) ---------------------------------------------------------------------
# fork, in OptiScaler.log; the last of on / fallback / off in the run segment is the state
_RX_STATE = re.compile(r"Vela NPU: (?:(on), (exact|async)|(fallback) (\w+)(?: (\d+x\d+)->(\d+x\d+))?, GPU path|(off))\b")
# 0.8.3: "fallback size 640x360->1920x1080" names the render and output size (older forks: "fallback size")
_RX_STATS = re.compile(r"Vela NPU: (\d+) frames, HTP ([\d.]+) ms, fallbacks (\d+)")
# layer, in its own file VELA_NPU_LOG_FILE
_RX_LOADED = re.compile(r"Vela NPU layer: loaded v(\S+)")
_RX_DAEMON = re.compile(r"Vela NPU layer: daemon (connected|not reachable)(?: \(([^)]*)\))?")
_RX_JOBS = re.compile(r"Vela NPU layer: (\d+) jobs, HTP ([\d.]+) ms, timeouts (\d+), errors (\d+)")
REASONS = ("nolayer", "nodaemon", "badargs", "busy", "timeout", "size", "error")


def parse_fork(text):
    """What the fork's NPU path did in this run segment; None when it printed no NPU line (npu=0, an older fork)."""
    last = None
    for m in _RX_STATE.finditer(text or ""):
        last = m
    stats = _RX_STATS.findall(text or "")
    if not last and not stats:
        return None
    out = {"state": None, "mode": None, "reason": None, "render": None, "output": None, "frames": None, "htp_ms": None,
           "fallbacks": None}
    if last:
        if last.group(1):
            out.update(state="on", mode=last.group(2))
        elif last.group(3):
            r = last.group(4)
            out.update(state="fallback", reason=r if r in REASONS else "error", render=last.group(5), output=last.group(6))
        else:
            out["state"] = "off"
    if stats:
        out.update(frames=int(stats[-1][0]), htp_ms=float(stats[-1][1]), fallbacks=int(stats[-1][2]))
    return out


def parse_layer(text):
    """The layer's own log: loaded, the daemon reached or not (with the error), job statistics."""
    loaded = _RX_LOADED.findall(text or "")
    if not loaded:
        return None
    d = _RX_DAEMON.findall(text)
    jobs = _RX_JOBS.findall(text)
    return {"version": loaded[-1], "daemon": (d[-1][0] == "connected") if d else None,
            "daemon_error": (d[-1][1] or None) if d and d[-1][0] != "connected" else None,
            "jobs": int(jobs[-1][0]) if jobs else None, "htp_ms": float(jobs[-1][1]) if jobs else None,
            "timeouts": int(jobs[-1][2]) if jobs else None, "errors": int(jobs[-1][3]) if jobs else None}


def _tail(path, since=0.0):
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_mtime < since:
        return None
    with open(path, "rb") as f:
        if st.st_size > LOG_TAIL:
            f.seek(st.st_size - LOG_TAIL)
        return f.read().decode("utf-8", "replace")


# ---- the system component ---------------------------------------------------------------------------------------

# Qualcomm FastRPC cDSP device nodes (Issue #10: missing when kernel/firmware lacks cDSP support)
CDSP_NODES = ("/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure")


def cdsp_present(nodes=CDSP_NODES):
    """True when at least one Qualcomm FastRPC cDSP device node exists in /dev."""
    return any(os.path.exists(p) for p in nodes)


UNIX_CACHE_TTL = 5.0
_UNIX_SOCKETS_CACHE = {}  # path -> (key, frozenset[str])


def listening_sockets(proc_net_unix="/proc/net/unix", ttl=UNIX_CACHE_TTL):
    """Cached set of bound abstract AF_UNIX socket names (without leading '@') from /proc/net/unix."""
    now = time.monotonic()
    hit = _UNIX_SOCKETS_CACHE.get(proc_net_unix)
    if proc_net_unix == "/proc/net/unix":
        if hit and (now - hit[0]) < ttl:
            return hit[1]
        key = now
    else:
        try:
            st = os.stat(proc_net_unix)
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            return frozenset()
        if hit and hit[0] == key:
            return hit[1]
    socks = set()
    try:
        with open(proc_net_unix, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 8 and parts[-1].startswith("@"):
                    socks.add(parts[-1][1:])
    except OSError:
        return frozenset()
    res = frozenset(socks)
    _UNIX_SOCKETS_CACHE[proc_net_unix] = (key, res)
    return res


def socket_listening(proc_net_unix="/proc/net/unix", name=K1H_SOCKET):
    """The daemon's abstract socket is bound: read from /proc (cached), nothing connects to the daemon."""
    return name in listening_sockets(proc_net_unix)


# why the last unit_active() gave no state (for the plugin log, Npu._unit_state)
unit_read_error = None


def _user_systemd_env():
    """Clean environment with XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS for `systemctl --user`."""
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}
    if not env.get("XDG_RUNTIME_DIR") and hasattr(os, "getuid"):
        env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"
    if not env.get("DBUS_SESSION_BUS_ADDRESS") and env.get("XDG_RUNTIME_DIR"):
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={env['XDG_RUNTIME_DIR']}/bus"
    return env


def unit_active(unit=UNIT, user=False):
    # 0.8.21: with the unit really failed the panel read no state at all (R821). The same clean environment as report.py.
    # 0.22.0: reduced timeout from 3.0s to 0.6s so a stalled systemd D-Bus never blocks QAM open.
    global unit_read_error
    if user:
        cmd = ["systemctl", "--user", "is-active", unit]
        env = _user_systemd_env()
    else:
        cmd = ["systemctl", "is-active", unit]
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3, env=env)
    except (OSError, subprocess.SubprocessError) as e:
        unit_read_error = f"{type(e).__name__}: {e}"
        return None
    state = r.stdout.strip()  # "active", "inactive", "failed", "activating"
    if not state:
        unit_read_error = f"exit {r.returncode}: {r.stderr.strip()[-200:]}"
    return state or None


def _units_active_batch(units, user=False):
    """Query multiple systemd units in a single subprocess call (0.6s timeout) to cut QAM open latency."""
    global unit_read_error
    if user:
        cmd = ["systemctl", "--user", "is-active", *units]
        env = _user_systemd_env()
    else:
        cmd = ["systemctl", "is-active", *units]
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3, env=env)
    except (OSError, subprocess.SubprocessError) as e:
        unit_read_error = f"{type(e).__name__}: {e}"
        return None
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if not lines:
        unit_read_error = f"exit {r.returncode}: {(r.stderr or '').strip()[-200:]}"
        return None
    return lines[0]


class Npu:
    def __init__(self, assets_dir, home, settings_dir, log=print, proc_net_unix="/proc/net/unix",
                 systemctl=unit_active, graph_dir=GRAPH_DIR, chip=None, cdsp_nodes=CDSP_NODES,
                 user_graph_dir=None, user_lib_dir=None, user_systemctl=None):
        self.assets = assets_dir                  # <plugin>/assets/npu
        # 0.8.16: device.policy() of this console's chip; None = no chip gate (behaves as on SM8550)
        self.chip = chip
        self.home = home
        self.dir = os.path.join(settings_dir, "npu")
        self.layer_dir = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d")
        self.log = log
        self._proc = proc_net_unix
        self._systemctl = systemctl
        self._graph_dir = graph_dir
        if graph_dir == GRAPH_DIR:
            self._user_graph_dir = user_graph_dir if user_graph_dir is not None else globals()["user_graph_dir"](home)
            self._user_lib_dir = user_lib_dir if user_lib_dir is not None else globals()["user_lib_dir"](home)
            self._user_systemctl = user_systemctl if user_systemctl is not None else (lambda u: unit_active(u, user=True))
        else:
            self._user_graph_dir = user_graph_dir
            self._user_lib_dir = user_lib_dir
            self._user_systemctl = user_systemctl
        self._cdsp_nodes = tuple(cdsp_nodes)
        self._svc = None
        self._svc_at = 0.0
        self._unit_err_logged = None
        self._runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 1000}"

    def _selfcheck_disabled(self, install_mode):
        """Return True when fsr4npud intentionally exited 4 after failing hardware accuracy self-check (e.g. QCS8550 HMX defect)."""
        if install_mode == "user":
            diag = os.path.join(self._runtime_dir, "vela-npu", "diag", "status.json")
        else:
            diag = "/run/vela-npu/diag/status.json"
        try:
            with open(diag, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if "self-check exit 4" in str(data.get("last_error") or ""):
                return True
        except (OSError, ValueError, TypeError):
            pass
        return False

    # -- the service: installed / running, cached (the panel asks on every refresh)

    def service(self, fresh=False):
        now = time.monotonic()
        if self._svc is None or fresh or now - self._svc_at > CACHE_S:
            # 0.8.15: the full FSR 4 graphs only. running = a socket of them listens; installed = one does, or a graph file of
            # the full network is on the system (sysext or rootless user-space install).
            socks = listening_sockets(self._proc, ttl=0.0 if fresh else UNIX_CACHE_TTL)
            running = any(s in socks for s in FULL_SOCKETS)
            sysext_wpack = os.path.isfile(os.path.join(self._graph_dir, "packs", "fsr4.wpack"))
            user_pdir = os.path.join(os.path.dirname(self._user_graph_dir), "packs") if self._user_graph_dir else ""
            user_wpack = bool(user_pdir and os.path.isfile(os.path.join(user_pdir, "fsr4.wpack")))
            sysext_graphs = sysext_wpack or any(os.path.isfile(os.path.join(self._graph_dir, g)) for g in FULL_GRAPHS)
            user_graphs = user_wpack or bool(self._user_graph_dir and any(os.path.isfile(os.path.join(self._user_graph_dir, g)) for g in FULL_GRAPHS))
            install_mode = "sysext" if sysext_graphs else ("user" if user_graphs else None)
            gdir = self._user_graph_dir if install_mode == "user" else self._graph_dir
            pdir = os.path.join(self._graph_dir, "packs") if install_mode == "sysext" else (user_pdir if install_mode == "user" else "")
            wpack_active = sysext_wpack if install_mode == "sysext" else (user_wpack if install_mode == "user" else False)
            anf_wpack = bool(pdir and os.path.isfile(os.path.join(pdir, "anf.wpack")))
            graphs = sysext_graphs or user_graphs
            installed = running or graphs
            # 0.8.21: a graph file of package 14 tells whose unit names apply (user-space install always uses single vela-npu.service)
            sizes_graph = wpack_active or os.path.isfile(os.path.join(gdir, SIZES_GRAPH))
            pkg14 = True if install_mode == "user" else sizes_graph
            units = dict.fromkeys(OLD_UNITS, UNIT) if pkg14 else OLD_UNITS
            # systemctl only when the component is there and no daemon listens: the reason for the panel
            state = "active" if running else self._unit_state(pkg14, user=(install_mode == "user")) if installed else None
            chip_supported = self.chip is None or bool(self.chip.get("npu") or self.chip.get("fsr4"))
            cdsp_missing = (not running) and chip_supported and not cdsp_present(self._cdsp_nodes)
            selfcheck_failed = (not running) and (not cdsp_missing) and (state == "failed") and self._selfcheck_disabled(install_mode)
            reason = "no_cdsp" if cdsp_missing else ("selfcheck_failed" if selfcheck_failed else None)
            qnn_ok = (
                running
                or (install_mode == "user" and bool(self._user_lib_dir and os.path.isfile(os.path.join(self._user_lib_dir, QNN_LIB))))
                or os.path.isfile(os.path.join(gdir, QNN_LIB))
            )
            self._svc = {"installed": installed, "running": running, "unit_state": state,
                         "install_mode": install_mode,
                         "cdsp_missing": cdsp_missing, "selfcheck_failed": selfcheck_failed, "reason": reason,
                         "qnn": qnn_ok,
                         "full_running": (FULL_SOCKET in socks) or (K1H_SOCKET in socks),
                         "k1h_running": K1H_SOCKET in socks,
                         "k1h360_running": K1H360_SOCKET in socks,
                         "k1h450_running": K1H450_SOCKET in socks,
                         "k1h450_graph": wpack_active or os.path.isfile(os.path.join(gdir, K1H450_GRAPH)),
                         "up_graph": wpack_active or os.path.isfile(os.path.join(gdir, UP_GRAPH)),
                         "up_running": {o: (s in socks) for o, s in UP_SOCKETS.items()},
                         "anf_graphs": list(ANF_FAMILIES) if anf_wpack else [f for f in ANF_FAMILIES if os.path.isfile(os.path.join(gdir, f + ".bin"))],
                         "anf_running": [f for f in ANF_FAMILIES if ("fsr4npud_" + f) in socks],
                         "anf_check": read_anf_check(self.home),
                         **units, "sizes_graph": sizes_graph,
                         "size_running": {o: (s in socks) for o, s in SIZE_SOCKETS.items()},
                         "hires_graph": wpack_active or any(os.path.isfile(os.path.join(gdir, g)) for g in HIRES_GRAPHS),
                         "hires_running": {o: (s in socks) for o, s in HIRES_SOCKETS.items()}}
            self._svc_at = now
        return dict(self._svc)

    def _unit_state(self, pkg14=True, user=False):
        """What systemctl says about the first of the installed package's STATE_UNITS it answers for; UNIT_UNKNOWN: no answer,
        which says nothing about the unit (it may have failed), and the panel must not claim it is just not running."""
        fn = self._user_systemctl if (user and self._user_systemctl is not None) else self._systemctl
        targets = (UNIT,) if user else (STATE_UNITS if pkg14 else STATE_UNITS[1:])
        if not user and fn is unit_active and len(targets) > 1:
            state = _units_active_batch(targets, user=False)
            if state:
                return state
        else:
            for u in targets:
                state = fn(u)
                if state:
                    return state
        if unit_read_error != self._unit_err_logged:
            self._unit_err_logged = unit_read_error
            self.log(f"npu: systemctl gave no unit state: {unit_read_error}")
        return UNIT_UNKNOWN

    def layer_found(self):
        return os.path.isfile(os.path.join(self.assets, LIB)) and os.path.isfile(os.path.join(self.assets, MANIFEST))

    def ready(self):
        """Whether the panel may offer the NPU toggle: layer present, system component installed, and unit not failed."""
        if self.chip is not None and not self.chip.get("npu"):
            return False  # 0.8.16: no NPU graphs for this chip (device.policy)
        if not self.layer_found():
            return False
        svc = self.service()
        return bool(svc.get("installed") and svc.get("unit_state") != "failed")

    # -- the layer's manifest in the user's layer dir

    def manifest_text(self):
        with open(os.path.join(self.assets, MANIFEST), encoding="utf-8") as f:
            m = json.load(f)
        layer = m.setdefault("layer", {})
        layer["name"] = LAYER_NAME
        layer["library_path"] = os.path.join(os.path.abspath(self.assets), LIB)
        layer["enable_environment"] = {ENABLE_ENV[0]: ENABLE_ENV[1]}
        layer["disable_environment"] = {DISABLE_ENV[0]: DISABLE_ENV[1]}
        return json.dumps(m, indent=2) + "\n"

    def _installed_path(self):
        return os.path.join(self.layer_dir, MANIFEST)

    def sync_manifest(self):
        """The manifest is in the user's layer dir while some game has the NPU on, and only then."""
        path = self._installed_path()
        want = self.layer_found() and bool(self.games_on())
        if want:
            text = self.manifest_text()
            try:
                with open(path, encoding="utf-8") as f:
                    if f.read() == text:
                        return True
            except OSError:
                pass
            os.makedirs(self.layer_dir, exist_ok=True)
            tmp = path + ".upscale-tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)
            self.log(f"npu: layer manifest -> {path}")
            return True
        if os.path.exists(path):
            os.remove(path)
            self.log(f"npu: layer manifest removed ({path})")
        return False

    def manifest_out(self):
        """V08 (audit 2026-11-09): plugin uninstall: our manifest leaves the user's layer dir (it names a library inside the
        plugin folder that is about to go). The next plugin start writes it again (sync_manifest). True: it was there."""
        path = self._installed_path()
        if not os.path.exists(path):
            return False
        os.remove(path)
        self.log(f"npu: layer manifest removed at uninstall ({path})")
        return True

    # -- per game state and launch options (exact restore like anygame)

    def _state_path(self, appid):
        return os.path.join(self.dir, f"{appid}.json")

    def read(self, appid):
        try:
            with open(self._state_path(appid), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _write(self, appid, st):
        os.makedirs(self.dir, exist_ok=True)
        tmp = self._state_path(appid) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2)
        os.replace(tmp, self._state_path(appid))

    def games_on(self):
        try:
            names = [f[:-5] for f in os.listdir(self.dir) if f.endswith(".json")]
        except OSError:
            return []
        return [a for a in names if (self.read(a) or {}).get("on")]

    def _canonical_layer_log(self, appid):
        return os.path.join(self.dir, f"layer-{appid}.log")

    def layer_log(self, appid):
        """Path to the game's NPU layer log, falling back to legacy settings/upscale/npu paths if needed."""
        primary = self._canonical_layer_log(appid)
        if os.path.isfile(primary):
            return primary
        settings_dir = os.path.dirname(self.dir)
        parent_dir = os.path.dirname(settings_dir)
        candidates = [os.path.join(self.dir, f"{appid}.log")]
        for old in ("upscale", "Upscale"):
            old_dir = os.path.join(parent_dir, old, "npu")
            if os.path.normcase(os.path.abspath(old_dir)) != os.path.normcase(os.path.abspath(self.dir)):
                candidates.append(os.path.join(old_dir, f"layer-{appid}.log"))
                candidates.append(os.path.join(old_dir, f"{appid}.log"))
        for cand in candidates:
            if os.path.isfile(cand):
                return cand
        return primary

    def tokens(self, appid, vk=False):
        """The layer's tokens; vk (a native Vulkan game with a DLSS-path model picked) adds the GPU-spoof pair."""
        out = [f"{ENABLE_ENV[0]}={ENABLE_ENV[1]}", f"VELA_NPU_LOG_FILE={self._canonical_layer_log(appid)}"]
        return out + list(VK_TOKENS) if vk else out

    @staticmethod
    def strip(options, tokens):
        out = options or ""
        for tok in tokens or []:
            out = re.sub(rf"(?<!\S){re.escape(tok)}(?!\S)", " ", out)
        return re.sub(r"\s+", " ", out).strip()

    def enable(self, appid, launch_options, vk=None):
        """Launch options with the layer on (it loads at the next start of the game). vk: the Vulkan GPU-spoof tokens (True: in,
        False: out, None: as the state has them; the caller passes True only for a native Vulkan game)."""
        if not self.layer_found():
            raise RuntimeError(f"plugin files assets/npu ({LIB}, {MANIFEST}) are missing")
        st = self.read(appid) or {}
        vk = bool(st.get("vk")) if vk is None else bool(vk)
        tokens = self.tokens(appid, vk)
        if st.get("on") and launch_options is not None and launch_options == st.get("launch_set") and                 list(st.get("tokens") or []) == tokens:
            return launch_options
        # 0.8.17: the layer's own tokens in front, exactly those out again (launchopts); the player's stay as they are
        if st.get("on"):
            if launch_options is not None:  # V01 (audit 2026-11-09): the player's edit since is the new "before the layer"
                st["launch_prev"] = launchopts.remove(launch_options, self.record(st))
            new, rec = launchopts.replace(launch_options or "", self.record(st), tokens)  # changed since: ours again
        else:
            st = {"on": True, "launch_prev": launch_options, "installed_at": time.time()}
            new, rec = launchopts.add(launch_options or "", tokens)
        st.update({"tokens": tokens, "vk": vk, "launch_set": new, "added": rec, "updated_at": time.time()})
        self._write(appid, st)
        self.sync_manifest()
        self.log(f"npu: {appid} on, launch: {new}")
        return new

    @staticmethod
    def record(st):
        """What the layer added to the launch options (0.8.17 states keep it; older ones: its tokens it put in)."""
        st = st or {}
        if isinstance(st.get("added"), dict):
            return {**launchopts.empty_record(), **st["added"]}
        mine = set(st.get("tokens") or ())
        return launchopts.derive(st.get("launch_prev"), st.get("launch_set"), lambda t: t in mine)

    def rewrite_state(self, appid, fn):
        """0.8.15: the options the state remembers (launch_prev, launch_set) through fn, so the exact restore and the
        "unchanged since we set them" check still match after a token left the options. True: changed."""
        st = self.read(appid)
        if not st or not st.get("on"):
            return False
        changed = False
        for key in ("launch_prev", "launch_set"):
            if isinstance(st.get(key), str) and fn(st[key]) != st[key]:
                st[key] = fn(st[key])
                changed = True
        if changed:
            self._write(appid, st)
        return changed

    def disable(self, appid, launch_options, dry=False):
        """Launch options without the layer: exactly the previous ones if nobody touched them since.
        dry (V09, audit 2026-11-09): only the answer; the state stays (the caller commits with a second call once the
        steps after it, which may raise, are through)."""
        st = self.read(appid)
        if not st or not st.get("on"):
            return launch_options
        if launch_options is None or launch_options == st.get("launch_set"):
            restored = st.get("launch_prev") or ""
        else:
            restored = launchopts.remove(launch_options, self.record(st))  # 0.8.17: only the layer's own tokens
        if dry:
            return restored
        try:
            os.remove(self._state_path(appid))
        except OSError:
            pass
        self.sync_manifest()
        self.log(f"npu: {appid} off, launch: {restored}")
        return restored

    # -- status for the panel

    def status(self, appid):
        st = self.read(appid) or {}
        on = bool(st.get("on"))
        text = _tail(self.layer_log(appid), st.get("installed_at", 0)) if on else None
        return {"service": self.service(), "layer_found": self.layer_found(), "ready": self.ready(), "on": on,
                "layer": parse_layer(text) if text else None}
