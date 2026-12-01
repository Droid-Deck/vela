"""Universal Any-Game NPU Upscaler (VK_LAYER_VELA_npusr) and Live 2x AMD FSR 4 ML FrameGen (VK_LAYER_VELA_npufg).

Both layers are 100% opt-in per game and work independently of OptiScaler / in-game upscalers:
- Universal NPU Upscaler (QuickSRNet QAT INT8 on Hexagon HTP):
    * "off"         : disabled
    * "quality"     : 1.5x (1280x720 -> 1920x1080, VELA_NPUSR=1 VELA_NPUSR_15X=1)
    * "performance" : 2x   (960x540 -> 1920x1080 or 640x360 -> 1280x720, VELA_NPUSR=1)
- AMD FSR 4 ML FrameGen (mlfi_s1 + mlfi_s3 W8A16 on Hexagon HTP + async Adreno warp):
    * False / True  : 2x frame generation (VELA_NPUFG=1 VELA_NPUFG_ASYNC=1 VELA_NPUFG_LIVE_FILE=...)
    * Supports live ON/OFF mid-game via /tmp/vela-live/npufg-<appid>.ini (0ms standby passthrough when fg=0).

Each layer's manifest is synced into ~/.local/share/vulkan/implicit_layer.d and removed cleanly on plugin uninstall.
Steam launch options are edited with launchopts (exact restore on Off).
"""
import json
import os
import re
import time

import launchopts
import npu

SR_LAYER = "VK_LAYER_VELA_npusr"
SR_LIB = "libVkLayer_VELA_npusr.so"
SR_MANIFEST = "VkLayer_VELA_npusr.json"
SR_INSTALLED_MANIFEST = "VkLayer_VELA_npu_20_sr.json"
SR_GRAPHS = ("qsr_m2x_540_d2s2.bin", "qsr_m2x_360_d2s2.bin", "qsr_m2x_540_qat.bin", "qsr_m2x_360_qat.bin", "qsr_m15x_720_v2.bin", "qsr_m15x_720.bin")
SR_SOCKETS = ("fsr4npud_qsr_m2x_540_d2s2", "fsr4npud_qsr_m2x_360_d2s2", "fsr4npud_qsr_m2x_540_qat", "fsr4npud_qsr_m2x_360_qat", "fsr4npud_qsr_m15x_720_v2", "fsr4npud_qsr_m15x_720")
SR_ULTRA_GRAPHS = ("sesr_m11_540_d2s2_fast.bin", "sesr_xl_540_aimet_c64.bin", "sesr_xl_540.bin", "qsr_l2x_360_qat.bin")
SR_ULTRA_SOCKETS = ("fsr4npud_sesr_m11_540_d2s2_fast", "fsr4npud_sesr_xl_540_aimet_c64", "fsr4npud_sesr_xl_540", "fsr4npud_qsr_l2x_360_qat")
SR_MODES = ("off", "quality", "ultra", "performance")

FG_LAYER = "VK_LAYER_VELA_npufg"
FG_LIB = "libVkLayer_VELA_npufg.so"
FG_MANIFEST = "VkLayer_VELA_npufg.json"
FG_INSTALLED_MANIFEST = "VkLayer_VELA_npu_30_fg.json"
FG_GRAPHS = ("mlfi_s1.bin", "mlfi_s3.bin")
FG_FUSED_GRAPHS = ("mlfi_fused_320_w8a8.bin", "mlfi_fused.bin")
FG_FAST_GRAPHS = ("mlfi_fused.bin", "mlfi_s3_320.bin")
FG_SOCKETS = ("fsr4npud_mlfi_s1", "fsr4npud_mlfi_s3")
FG_FUSED_SOCKETS = ("fsr4npud_mlfi_fused_320_w8a8", "fsr4npud_mlfi_fused")
FG_FAST_SOCKETS = ("fsr4npud_mlfi_fused", "fsr4npud_mlfi_s3_320")
FG_MULTS = (2, 3)
LIVE_DIR = "/tmp/vela-live"
TELEMETRY_TTL = 5.0


def _env_matches_appid(env, appid):
    aid = str(appid)
    for k in ("STEAM_COMPAT_APP_ID", "SteamAppId", "SteamGameId"):
        v = env.get(k, "").strip()
        if v == aid:
            return True
        if k == "SteamGameId" and v.isdigit() and int(v) >= 2 ** 32 and str(int(v) >> 32) == aid:
            return True
    compat = env.get("STEAM_COMPAT_DATA_PATH", "").strip().rstrip("/")
    return bool(compat and os.path.basename(compat) == aid)


def running_layer_state(appid, proc="/proc"):
    """Inspect /proc/<pid>/environ of running processes for `appid` to see whether the FG / SR Vulkan layers are attached."""
    out = {"fg_loaded": False, "fg_live": False, "sr_mode": "off", "sr_live": False}
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open(os.path.join(proc, pid, "environ"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        if not raw:
            continue
        env = {}
        for item in raw.split(b"\0"):
            if b"=" in item:
                k, _, v = item.partition(b"=")
                ks = k.decode("utf-8", "ignore")
                if ks in ("STEAM_COMPAT_APP_ID", "SteamAppId", "SteamGameId", "STEAM_COMPAT_DATA_PATH",
                          "VELA_NPUFG", "DISABLE_VELA_NPUFG", "VELA_NPUFG_LIVE_FILE",
                          "VELA_NPUSR", "DISABLE_VELA_NPUSR", "VELA_NPUSR_15X", "VELA_NPUSR_ULTRA",
                          "VELA_NPUSR_LIVE_FILE"):
                    env[ks] = v.decode("utf-8", "ignore")
        if not _env_matches_appid(env, appid):
            continue
        if env.get("VELA_NPUFG") == "1" and env.get("DISABLE_VELA_NPUFG") != "1":
            out["fg_loaded"] = True
            if env.get("VELA_NPUFG_LIVE_FILE"):
                out["fg_live"] = True
        if env.get("VELA_NPUSR") == "1" and env.get("DISABLE_VELA_NPUSR") != "1":
            if env.get("VELA_NPUSR_15X") == "1":
                out["sr_mode"] = "quality"
            elif env.get("VELA_NPUSR_ULTRA") == "1":
                out["sr_mode"] = "ultra"
            else:
                out["sr_mode"] = "performance"
            if env.get("VELA_NPUSR_LIVE_FILE"):
                out["sr_live"] = True
    return out


_LSFG_ENVS = {"ENABLE_LSFG", "LSFG_PROCESS", "LSFG_MULTIPLIER", "LSFG_FLOW_SCALE"}
_LSFG_BINS = {"lsfg", "lsfg-vk", ".lsfg-arm64", "lsfg-arm64"}
_RX_MH_FPS = re.compile(r"(?:^|[,\s])fps_limit\s*=\s*([0-9]+)")


def _before_cmd_words(launch_options):
    words = launchopts.words(launch_options or "")
    for i, w in enumerate(words):
        if w == launchopts.CMD or launchopts.CMD in w:
            return words[:i]
    return words


def _env_val(tok):
    name = launchopts.env_name(tok)
    if not name:
        return None, None
    val = tok.split("=", 1)[1].strip().strip('"').strip("'")
    return name, val


def _read_mangohud_fps_limit(before_words, home=None):
    """Return external MangoHud fps_limit (1..59) if configured inline or via MANGOHUD_CONFIGFILE, else 0."""
    for tok in before_words:
        name, val = _env_val(tok)
        if name == "MANGOHUD_CONFIG" and val:
            m = _RX_MH_FPS.search(val)
            if m:
                cap = int(m.group(1))
                if 0 < cap < 60:
                    return cap
        elif name == "MANGOHUD_CONFIGFILE" and val:
            path = val
            if path.startswith("~/") and home:
                path = os.path.join(home, path[2:])
            elif path.startswith("~"):
                path = os.path.expanduser(path)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    raw = f.read(16384)
            except OSError:
                continue
            for line in raw.splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                m = _RX_MH_FPS.search(s)
                if m:
                    cap = int(m.group(1))
                    if 0 < cap < 60:
                        return cap
    return 0


def detect_conflicts(launch_options, sr="off", fg=False, home=None):
    """Detect known conflicting launch options / external FPS limiters for Universal NPU Upscale (sr) and FrameGen (fg)."""
    if not launch_options or (sr == "off" and not fg):
        return []
    before = _before_cmd_words(launch_options)
    out = []

    if fg:
        rp6 = []
        for tok in before:
            name, val = _env_val(tok)
            if name == "RP6FG" and val not in ("", "0", "false", "False"):
                rp6.append(tok)
        if rp6:
            out.append({
                "id": "rp6fg",
                "scope": "fg",
                "title": "RP6FG=1",
                "detail": "Armada FrameGen (RP6FG=1) is in launch options — stacking two frame generators halves base FPS (e.g. 15 FPS on 60 Hz).",
                "tokens": rp6,
            })

    lsfg_toks = []
    for tok in before:
        name, val = _env_val(tok)
        if name in _LSFG_ENVS:
            if val not in ("", "0", "false", "False"):
                lsfg_toks.append(tok)
        elif name is None:
            base = os.path.basename(tok.strip('"').strip("'"))
            if base in _LSFG_BINS:
                lsfg_toks.append(tok)
    if lsfg_toks:
        if fg and sr != "off":
            scope = "both"
            detail = "Lossless Scaling (lsfg) is in launch options — it conflicts with Vela FrameGen and causes Universal Upscale Surface cap."
        elif fg:
            scope = "fg"
            detail = "Lossless Scaling (lsfg) is in launch options — stacking two frame generators breaks pacing and cuts base FPS."
        else:
            scope = "sr"
            detail = "Lossless Scaling (lsfg) is in launch options — it blocks Gamescope WSI and causes Universal Upscale Surface cap."
        out.append({
            "id": "lsfg",
            "scope": scope,
            "title": "Lossless Scaling (lsfg)",
            "detail": detail,
            "tokens": lsfg_toks,
        })

    if sr != "off":
        wsi_toks = []
        for tok in before:
            name, val = _env_val(tok)
            if name == "DISABLE_GAMESCOPE_WSI" and val not in ("", "0", "false", "False"):
                wsi_toks.append(tok)
            elif name in ("ENABLE_GAMESCOPE_WSI", "GAMESCOPE_WSI_FORCE_BYPASS") and val in ("0", "false", "False"):
                wsi_toks.append(tok)
        if wsi_toks:
            out.append({
                "id": "wsi_disabled",
                "scope": "sr",
                "title": "Gamescope WSI disabled",
                "detail": "Launch options disable Gamescope WSI — Universal NPU Upscale needs Gamescope WSI to open a 1080p surface.",
                "tokens": wsi_toks,
            })

    if fg:
        mh_cap = _read_mangohud_fps_limit(before, home=home)
        if mh_cap > 0:
            out.append({
                "id": "mangohud_fps_cap",
                "scope": "fg",
                "title": f"MangoHud {mh_cap} FPS cap",
                "detail": f"External MangoHud / Aparejo limit ({mh_cap} FPS) caps output after FrameGen (cutting base FPS to ~{mh_cap // 2}). Disable it and use Vela's Base FPS Cap.",
                "tokens": [],
            })

    return out


class NpuExtra:
    def __init__(self, assets_dir, home, settings_dir, log=print, proc_net_unix="/proc/net/unix",
                 graph_dir=npu.GRAPH_DIR, chip=None, live_dir=LIVE_DIR, proc_root="/proc"):
        self.assets = assets_dir
        self.home = home
        self.dir = os.path.join(settings_dir, "npu_extra")
        self.layer_dir = os.path.join(home, ".local", "share", "vulkan", "implicit_layer.d")
        self.log = log
        self._proc = proc_net_unix
        self._graph_dir = graph_dir
        self.chip = chip
        self._live_dir = live_dir
        self._proc_root = proc_root

    def _graph_dirs(self):
        dirs = [self._graph_dir]
        gd = self.chip.get("graph_dir") if isinstance(self.chip, dict) else None
        if gd and gd not in dirs:
            dirs.append(gd)
        return dirs

    # -- availability (layer files in plugin + graphs / sockets in NPU package 21+)

    def sr_layer_found(self):
        return os.path.isfile(os.path.join(self.assets, SR_LIB)) and os.path.isfile(os.path.join(self.assets, SR_MANIFEST))

    def fg_layer_found(self):
        return os.path.isfile(os.path.join(self.assets, FG_LIB)) and os.path.isfile(os.path.join(self.assets, FG_MANIFEST))

    def _chip_ok(self):
        return self.chip is None or bool(self.chip.get("npu"))

    def sr_installed(self):
        if any(npu.socket_listening(self._proc, s) for s in SR_SOCKETS):
            return True
        return any(os.path.isfile(os.path.join(d, g)) for d in self._graph_dirs() for g in SR_GRAPHS)

    def fg_installed(self):
        if any(npu.socket_listening(self._proc, s) for s in FG_FUSED_SOCKETS):
            return True
        if all(npu.socket_listening(self._proc, s) for s in FG_SOCKETS):
            return True
        if all(npu.socket_listening(self._proc, s) for s in FG_FAST_SOCKETS):
            return True
        if any(os.path.isfile(os.path.join(d, g)) for d in self._graph_dirs() for g in FG_FUSED_GRAPHS):
            return True
        if any(all(os.path.isfile(os.path.join(d, g)) for g in FG_GRAPHS) for d in self._graph_dirs()):
            return True
        return any(all(os.path.isfile(os.path.join(d, g)) for g in FG_FAST_GRAPHS) for d in self._graph_dirs())

    def sr_ultra_installed(self):
        if any(npu.socket_listening(self._proc, s) for s in SR_ULTRA_SOCKETS):
            return True
        return any(os.path.isfile(os.path.join(d, g)) for d in self._graph_dirs() for g in SR_ULTRA_GRAPHS)

    def sr_ready(self):
        return self._chip_ok() and self.sr_layer_found() and self.sr_installed()

    def sr_ultra_ready(self):
        return self._chip_ok() and self.sr_layer_found() and self.sr_ultra_installed()

    def fg_ready(self):
        return self._chip_ok() and self.fg_layer_found() and self.fg_installed()

    # -- live ON/OFF control files & 1Hz telemetry (/tmp/vela-live/npufg-<appid>.ini, npusr-<appid>.ini)

    def live_fg_path(self, appid):
        return os.path.join(self._live_dir, f"npufg-{appid}.ini")

    def live_sr_path(self, appid):
        return os.path.join(self._live_dir, f"npusr-{appid}.ini")

    def fg_status_path(self, appid):
        return os.path.join(self._live_dir, f"npufg-{appid}.status.json")

    def sr_status_path(self, appid):
        return os.path.join(self._live_dir, f"npusr-{appid}.status.json")

    def _read_telemetry(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return None
            ts = float(data.get("ts") or 0)
            if ts > 0 and (time.time() - ts) > TELEMETRY_TTL:
                return None
            return data
        except (OSError, ValueError, TypeError):
            return None

    def write_live_fg(self, appid, on, mult=2, cap=0):
        path = self.live_fg_path(appid)
        m = 3 if int(mult or 2) >= 3 else 2
        c = int(cap or 0)
        if c not in (0, 30, 40, 45, 60):
            c = 0
        try:
            os.makedirs(self._live_dir, exist_ok=True)
            tmp = path + ".new"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(f"fg={1 if on else 0}\n")
                if on:
                    f.write(f"mult={m}\n")
                    f.write(f"cap={c}\n")
            os.replace(tmp, path)
            return True
        except OSError as e:
            self.log(f"npu_extra: live file {path}: {e}")
            return False

    def write_live_sr(self, appid, mode):
        path = self.live_sr_path(appid)
        m = str(mode) if str(mode) in SR_MODES else "off"
        try:
            os.makedirs(self._live_dir, exist_ok=True)
            tmp = path + ".new"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(f"sr={m}\n")
            os.replace(tmp, path)
            return True
        except OSError as e:
            self.log(f"npu_extra: live file {path}: {e}")
            return False

    def ensure_live(self):
        """Ensure every game with FrameGen or SR enabled has its /tmp/vela-live/*.ini (e.g. after boot or /tmp cleanup)."""
        written = []
        for appid, st in self._all_states().items():
            did = False
            if st.get("fg"):
                path = self.live_fg_path(appid)
                if not os.path.exists(path):
                    if self.write_live_fg(appid, True, st.get("fg_mult", 2), st.get("fg_cap", 0)):
                        did = True
            sr_m = st.get("sr", "off")
            if sr_m in SR_MODES and sr_m != "off":
                sr_path = self.live_sr_path(appid)
                if not os.path.exists(sr_path):
                    if self.write_live_sr(appid, sr_m):
                        did = True
            if did:
                written.append(appid)
        return written

    # -- manifests in ~/.local/share/vulkan/implicit_layer.d

    def _manifest_text(self, manifest_name, layer_name, lib_name, enable_env, disable_env):
        with open(os.path.join(self.assets, manifest_name), encoding="utf-8") as f:
            m = json.load(f)
        layer = m.setdefault("layer", {})
        layer["name"] = layer_name
        layer["library_path"] = os.path.join(os.path.abspath(self.assets), lib_name)
        layer["enable_environment"] = {enable_env[0]: enable_env[1]}
        layer["disable_environment"] = {disable_env[0]: disable_env[1]}
        return json.dumps(m, indent=2) + "\n"

    def _sync_one(self, want, asset_manifest, installed_manifest, layer_name, lib_name, enable_env, disable_env):
        # Clean up legacy unprefixed manifest so Vulkan always chains npu -> npu_20_sr -> npu_30_fg
        legacy = os.path.join(self.layer_dir, asset_manifest)
        if asset_manifest != installed_manifest and os.path.exists(legacy):
            try:
                os.remove(legacy)
                self.log(f"npu_extra: removed legacy manifest ({legacy})")
            except OSError:
                pass
        path = os.path.join(self.layer_dir, installed_manifest)
        if want:
            text = self._manifest_text(asset_manifest, layer_name, lib_name, enable_env, disable_env)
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
            self.log(f"npu_extra: manifest -> {path}")
            return True
        if os.path.exists(path):
            os.remove(path)
            self.log(f"npu_extra: manifest removed ({path})")
        return False

    def sync_manifests(self):
        games = self._all_states()
        want_sr = self.sr_layer_found() and any(st.get("sr", "off") != "off" for st in games.values())
        # Keep FG implicit manifest installed whenever FG is ready so vela-launch can attach 0ms standby live FG to any game.
        want_fg = self.fg_layer_found() and (self.fg_ready() or any(bool(st.get("fg")) for st in games.values()))
        sr_ok = self._sync_one(want_sr, SR_MANIFEST, SR_INSTALLED_MANIFEST, SR_LAYER, SR_LIB, ("VELA_NPUSR", "1"), ("DISABLE_VELA_NPUSR", "1"))
        fg_ok = self._sync_one(want_fg, FG_MANIFEST, FG_INSTALLED_MANIFEST, FG_LAYER, FG_LIB, ("VELA_NPUFG", "1"), ("DISABLE_VELA_NPUFG", "1"))
        return {"sr": sr_ok, "fg": fg_ok}

    def manifest_out(self):
        removed = False
        for name in (SR_MANIFEST, FG_MANIFEST, SR_INSTALLED_MANIFEST, FG_INSTALLED_MANIFEST):
            path = os.path.join(self.layer_dir, name)
            if os.path.exists(path):
                os.remove(path)
                self.log(f"npu_extra: manifest removed at uninstall ({path})")
                removed = True
        return removed

    # -- per-game state & launch options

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

    def _all_states(self):
        out = {}
        try:
            names = [f[:-5] for f in os.listdir(self.dir) if f.endswith(".json")]
        except OSError:
            return out
        for a in names:
            st = self.read(a)
            if isinstance(st, dict):
                out[a] = st
        return out

    def tokens_for(self, sr, fg, appid=None, fg_mult=2):
        out = []
        if sr != "off":
            out.extend(["ENABLE_GAMESCOPE_WSI=1", "GAMESCOPE_WSI_FORCE_BYPASS=1", "VELA_NPUSR=1"])
            if appid is not None:
                out.append(f"VELA_NPUSR_LIVE_FILE={self.live_sr_path(appid)}")
                out.append(f"VELA_NPUSR_LOG_FILE={os.path.join(self._live_dir, f'npusr-{appid}.log')}")
        if fg:
            out.extend(["VELA_NPUFG=1", "VELA_NPUFG_ASYNC=1", "VKD3D_SWAPCHAIN_LATENCY_FRAMES=2", "DXVK_MAX_FRAME_LATENCY=1"])
            if int(fg_mult or 2) >= 3:
                out.append("VELA_NPUFG_MULT=3")
            if appid is not None:
                out.append(f"VELA_NPUFG_LIVE_FILE={self.live_fg_path(appid)}")
                out.append(f"VELA_NPUFG_LOG_FILE={os.path.join(self._live_dir, f'npufg-{appid}.log')}")
        return out

    @staticmethod
    def record(st):
        st = st or {}
        if isinstance(st.get("added"), dict):
            return {**launchopts.empty_record(), **st["added"]}
        return launchopts.empty_record()

    def apply(self, appid, launch_options, sr=None, fg=None, fg_mult=None, fg_cap=None):
        """Update per-game Universal NPU Upscaler (sr) and/or NPU FrameGen (fg, fg_mult=2|3, fg_cap=0|30|40|45|60)."""
        appid = str(appid)
        st = self.read(appid) or {}
        new_sr = st.get("sr", "off") if sr is None else str(sr)
        new_fg = bool(st.get("fg")) if fg is None else bool(fg)
        cur_mult = 3 if int(st.get("fg_mult") or 2) >= 3 else 2
        new_mult = cur_mult if fg_mult is None else (3 if int(fg_mult) >= 3 else 2)
        cur_cap = int(st.get("fg_cap") or 0)
        new_cap = cur_cap if fg_cap is None else int(fg_cap or 0)
        if new_cap not in (0, 30, 40, 45, 60):
            new_cap = 0
        if new_sr not in SR_MODES:
            raise ValueError(f"unknown npu_sr mode {new_sr}")
        if new_sr != "off" and not self.sr_layer_found():
            raise RuntimeError(f"plugin files assets/npu ({SR_LIB}, {SR_MANIFEST}) are missing")
        if new_fg and not self.fg_layer_found():
            raise RuntimeError(f"plugin files assets/npu ({FG_LIB}, {FG_MANIFEST}) are missing")

        # Always update the live control files so a running game reacts immediately
        if fg is not None or fg_mult is not None or fg_cap is not None:
            self.write_live_fg(appid, new_fg, new_mult, new_cap)
        if sr is not None:
            self.write_live_sr(appid, new_sr)

        tokens = self.tokens_for(new_sr, new_fg, appid=appid, fg_mult=new_mult)
        had = bool(st.get("tokens"))
        if not tokens:
            if not had:
                return launch_options
            if launch_options is None or launch_options == st.get("launch_set"):
                restored = st.get("launch_prev") or ""
            else:
                restored = launchopts.remove(launch_options, self.record(st))
            try:
                os.remove(self._state_path(appid))
            except OSError:
                pass
            self.sync_manifests()
            self.log(f"npu_extra: {appid} off, launch: {restored}")
            return restored

        if had:
            if launch_options is not None:
                st["launch_prev"] = launchopts.remove(launch_options, self.record(st))
            new, rec = launchopts.replace(launch_options or "", self.record(st), tokens)
        else:
            st = {"launch_prev": launch_options, "installed_at": time.time()}
            new, rec = launchopts.add(launch_options or "", tokens)

        st.update({"sr": new_sr, "fg": new_fg, "fg_mult": new_mult, "fg_cap": new_cap, "tokens": tokens, "added": rec, "launch_set": new, "updated_at": time.time()})
        self._write(appid, st)
        self.sync_manifests()
        self.log(f"npu_extra: {appid} sr={new_sr} fg={int(new_fg)} mult={new_mult}x cap={new_cap}, launch: {new}")
        return new

    def remove_conflict(self, appid, launch_options, tokens):
        """Remove player-confirmed conflicting launch tokens cleanly without touching any other option."""
        appid = str(appid)
        toks = [str(t) for t in (tokens or ()) if isinstance(t, str) and t.strip()]
        if not toks or launch_options is None:
            return launch_options
        rec = {"env": toks, "args": [], "cmd": False}
        cleaned = launchopts.remove(launch_options, rec)
        st = self.read(appid)
        if isinstance(st, dict):
            changed = False
            if isinstance(st.get("launch_prev"), str):
                prev_clean = launchopts.remove(st["launch_prev"], rec)
                if prev_clean != st["launch_prev"]:
                    st["launch_prev"] = prev_clean
                    changed = True
            if isinstance(st.get("launch_set"), str):
                set_clean = launchopts.remove(st["launch_set"], rec)
                if set_clean != st["launch_set"]:
                    st["launch_set"] = set_clean
                    changed = True
            if changed:
                st["updated_at"] = time.time()
                self._write(appid, st)
        self.log(f"npu_extra: {appid} removed conflict tokens {toks}, launch: {cleaned}")
        return cleaned

    def status(self, appid, running=False, launch_options=None):
        appid = str(appid)
        st = self.read(appid) or {}
        sr = st.get("sr", "off") if st.get("sr") in SR_MODES else "off"
        fg = bool(st.get("fg"))
        fg_mult = 3 if int(st.get("fg_mult") or 2) >= 3 else 2
        fg_cap = int(st.get("fg_cap") or 0)
        if fg_cap not in (0, 30, 40, 45, 60):
            fg_cap = 0
        rt = running_layer_state(appid, self._proc_root) if running else {"fg_loaded": False, "fg_live": False, "sr_mode": "off", "sr_live": False}
        fg_live = bool(rt["fg_live"])
        fg_loaded = bool(rt["fg_loaded"])
        fg_running = bool(running and ((fg_live and fg) or (fg_loaded and not fg_live)))
        fg_needs_restart = bool(running and ((fg and not fg_loaded) or (not fg and fg_loaded and not fg_live)))
        sr_live = bool(rt.get("sr_live"))
        sr_loaded = rt["sr_mode"] if running else "off"
        if not running:
            sr_running = "off"
            sr_needs_restart = False
        elif sr_live and sr_loaded != "off":
            # Live SR auto-detects 1.5x (720p) vs 2x (540p/360p) by actual swapchain size on resize,
            # so Off / Performance / Ultra / Quality all switch without forcing a game restart.
            sr_needs_restart = False
            sr_running = sr
        else:
            sr_running = sr_loaded
            sr_needs_restart = bool(sr != sr_running)
        sr_tel = self._read_telemetry(self.sr_status_path(appid)) if running else None
        fg_tel = self._read_telemetry(self.fg_status_path(appid)) if running else None
        sr_tokens_stale = bool(sr != "off" and "GAMESCOPE_WSI_FORCE_BYPASS=1" not in (st.get("tokens") or []))
        lo_check = launch_options if isinstance(launch_options, str) else st.get("launch_set")
        conflicts = detect_conflicts(lo_check, sr=sr, fg=fg, home=self.home)
        return {
            "sr": sr,
            "fg": fg,
            "fg_mult": fg_mult,
            "fg_cap": fg_cap,
            "sr_layer": self.sr_layer_found(),
            "fg_layer": self.fg_layer_found(),
            "sr_installed": self.sr_installed(),
            "fg_installed": self.fg_installed(),
            "sr_ready": self.sr_ready(),
            "sr_ultra_ready": self.sr_ultra_ready(),
            "fg_ready": self.fg_ready(),
            "active": sr != "off" or fg,
            "fg_live": fg_live,
            "fg_loaded": fg_loaded,
            "fg_running": fg_running,
            "fg_needs_restart": fg_needs_restart,
            "sr_live": sr_live,
            "sr_running": sr_running,
            "sr_needs_restart": sr_needs_restart,
            "sr_tokens_stale": sr_tokens_stale,
            "conflicts": conflicts,
            "sr_telemetry": sr_tel,
            "fg_telemetry": fg_tel,
        }
