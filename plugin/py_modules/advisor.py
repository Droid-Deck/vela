"""Live Bottleneck Advisor for Vela QAM (zero overhead when QAM is closed).

Samples hardware telemetry only during QAM-open polls of a running game:
  - Tier 1 (KGSL kernels): /sys/class/kgsl/kgsl-3d0/gpubusy (1 sysfs read)
  - Tier 2 (mainline msm DRM, e.g. armadaOS on RP6 / SM8550): cached /proc/<pid>/fdinfo/<fd>
    reading drm-engine-gpu delta (1 file read per poll, zero repeated /proc scans)
  - CPU single-core saturation: /proc/stat per-core busy delta (1 file read)
  - FrameGen 2.3 live status EMAs: emaFrameMs, emaCpuMs, emaGpuQMs from npufg-<appid>.status.json

Applies strict suppression rules and 2-poll hysteresis so menus, loading screens, and already-smooth
or FPS-capped games never show noisy tips. Also exposes the latest sampled telemetry snapshot so
report.py embeds ground-truth bottleneck metrics into game_state.json.
"""
import glob
import os
import re
import time

CONFIRM_POLLS = 2
WARMUP_SECS = 10
FD_RESCAN_COOLDOWN_S = 10.0

VALID_IDS = (
    "npu_try_fg_fast",
    "npu_try_fsr4fast",
    "npu_try_cunny",
    "low_render_res_360p",
    "gpu_try_fsr4fast",
    "gpu_try_720p",
    "gpu_try_648p",
    "gpu_generic",
    "cpu_try_fg",
    "cpu_fg_on",
)
ACTION_COOLDOWN_S = 6.0

_RX_DRM_DRIVER = re.compile(r"^drm-driver:\s*(\S+)", re.M)
_RX_DRM_GPU_ENGINE = re.compile(r"^drm-engine-gpu:\s*(\d+)\s*(ns|us|ms)?", re.M)
_RX_OUT_HEIGHT = re.compile(r"x(\d+)$")


def _clamp(val, lo, hi):
    return lo if val < lo else (hi if val > hi else val)


def _float_or_none(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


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


def parse_drm_gpu_ns(text):
    """Parse drm-engine-gpu counter from a /proc/<pid>/fdinfo/<fd> file, returning nanoseconds or None."""
    if not text:
        return None
    m = _RX_DRM_GPU_ENGINE.search(text)
    if not m:
        return None
    val = int(m.group(1))
    unit = (m.group(2) or "ns").lower()
    if unit == "us":
        return val * 1000
    if unit == "ms":
        return val * 1_000_000
    return val


def parse_kgsl_busy(text):
    """Parse /sys/class/kgsl/kgsl-3d0/gpubusy ('<busy> <total>') into 0..100 float or None."""
    if not text:
        return None
    parts = text.split()
    if len(parts) < 2:
        return None
    try:
        busy = int(parts[0])
        total = int(parts[1])
    except ValueError:
        return None
    if total <= 0 or busy < 0:
        return None
    return _clamp(100.0 * busy / total, 0.0, 100.0)


def parse_proc_stat_cores(text):
    """Parse per-core (busy, total) tick counters from /proc/stat."""
    out = {}
    if not text:
        return out
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        if not parts or parts[0] == "cpu" or not parts[0][3:].isdigit():
            continue
        if len(parts) < 5:
            continue
        try:
            vals = [int(x) for x in parts[1:9]]
        except ValueError:
            continue
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        busy = max(0, total - idle)
        out[parts[0]] = (busy, total)
    return out


class TelemetrySampler:
    """Low-overhead per-session GPU busy, GPU clock ratio, and CPU max-core sampler."""

    def __init__(self, proc_root="/proc", kgsl_path="/sys/class/kgsl/kgsl-3d0/gpubusy",
                 devfreq_glob="/sys/class/devfreq/*.gpu", clock=time.monotonic):
        self._proc = proc_root
        self._kgsl = kgsl_path
        self._devfreq_glob = devfreq_glob
        self._clock = clock
        self._sessions = {}  # appid -> dict
        self._devfreq_node = None
        self._devfreq_checked = False

    def reset(self, appid):
        self._sessions.pop(str(appid), None)

    def _read_text(self, path, max_bytes=16384):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read(max_bytes)
        except OSError:
            return None

    def _best_fdinfo_for_pid(self, pid):
        """Return (fdinfo_path, gpu_ns) with the highest drm-engine-gpu counter for pid, preferring msm."""
        fdinfo_dir = os.path.join(self._proc, str(pid), "fdinfo")
        try:
            names = os.listdir(fdinfo_dir)
        except OSError:
            return None, -1
        best_msm = (None, -1)
        best_any = (None, -1)
        for name in names:
            if not name.isdigit():
                continue
            path = os.path.join(fdinfo_dir, name)
            txt = self._read_text(path, 4096)
            if not txt or "drm-engine-gpu:" not in txt:
                continue
            ns = parse_drm_gpu_ns(txt)
            if ns is None:
                continue
            m_drv = _RX_DRM_DRIVER.search(txt)
            is_msm = bool(m_drv and m_drv.group(1).lower() == "msm")
            if is_msm and ns >= best_msm[1]:
                best_msm = (path, ns)
            elif ns >= best_any[1]:
                best_any = (path, ns)
        return best_msm if best_msm[0] is not None else best_any

    def _find_msm_fdinfo(self, appid, pid=None):
        """Locate one DRM fdinfo path for appid (checks cached pid first, then single fallback scan)."""
        if pid is not None:
            path, ns = self._best_fdinfo_for_pid(pid)
            if path is not None:
                return path, ns
        try:
            pids = [p for p in os.listdir(self._proc) if p.isdigit()]
        except OSError:
            return None, -1
        best = (None, -1)
        for p in pids:
            if pid is not None and str(p) == str(pid):
                continue
            try:
                with open(os.path.join(self._proc, p, "environ"), "rb") as f:
                    raw = f.read(65536)
            except OSError:
                continue
            if not raw:
                continue
            env = {}
            for item in raw.split(b"\0"):
                if b"=" in item:
                    k, _, v = item.partition(b"=")
                    ks = k.decode("utf-8", "ignore")
                    if ks in ("STEAM_COMPAT_APP_ID", "SteamAppId", "SteamGameId", "STEAM_COMPAT_DATA_PATH"):
                        env[ks] = v.decode("utf-8", "ignore")
            if not _env_matches_appid(env, appid):
                continue
            path, ns = self._best_fdinfo_for_pid(p)
            if path is not None and ns >= best[1]:
                best = (path, ns)
        return best

    def _read_devfreq_ratio(self):
        if not self._devfreq_checked:
            self._devfreq_checked = True
            nodes = sorted(glob.glob(self._devfreq_glob)) if self._devfreq_glob else []
            self._devfreq_node = nodes[0] if nodes else None
        if not self._devfreq_node:
            return None
        cur_s = (self._read_text(os.path.join(self._devfreq_node, "cur_freq"), 64) or "").strip()
        max_s = (self._read_text(os.path.join(self._devfreq_node, "max_freq"), 64) or "").strip()
        if cur_s.isdigit() and max_s.isdigit() and int(max_s) > 0:
            return _clamp(int(cur_s) / int(max_s), 0.0, 1.0)
        return None

    def sample(self, appid, pid=None, gpu_cur_mhz=None, gpu_max_mhz=None):
        """Sample GPU busy %, CPU max single-core %, and GPU clock ratio for a running game."""
        aid = str(appid)
        now = float(self._clock())
        sess = self._sessions.setdefault(aid, {})

        gpu_busy = None
        gpu_source = None

        # Tier 1: KGSL kernels (1 sysfs read)
        kgsl_txt = self._read_text(self._kgsl, 128) if self._kgsl else None
        if kgsl_txt:
            gb = parse_kgsl_busy(kgsl_txt)
            if gb is not None:
                gpu_busy = gb
                gpu_source = "kgsl"

        # Tier 2: Mainline Linux msm DRM fdinfo (cached path -> 1 file read per QAM poll)
        if gpu_busy is None:
            fd_path = sess.get("fdinfo_path")
            cur_ns = None
            if fd_path:
                txt = self._read_text(fd_path, 4096)
                cur_ns = parse_drm_gpu_ns(txt) if txt else None
                if cur_ns is None:
                    sess.pop("fdinfo_path", None)
                    sess.pop("prev_gpu_ns", None)
                    sess.pop("prev_gpu_ts", None)
                    fd_path = None
            if fd_path is None:
                last_scan = sess.get("last_fd_scan", -1e9)
                if (now - last_scan) >= FD_RESCAN_COOLDOWN_S:
                    sess["last_fd_scan"] = now
                    found_path, found_ns = self._find_msm_fdinfo(aid, pid=pid)
                    if found_path is not None:
                        sess["fdinfo_path"] = found_path
                        sess["prev_gpu_ns"] = found_ns
                        sess["prev_gpu_ts"] = now
                        cur_ns = None  # first observation establishes baseline for delta
            if cur_ns is not None:
                prev_ns = sess.get("prev_gpu_ns")
                prev_ts = sess.get("prev_gpu_ts")
                dt = (now - prev_ts) if prev_ts is not None else 0.0
                if prev_ns is not None and dt >= 0.05 and cur_ns >= prev_ns:
                    gpu_busy = _clamp(((cur_ns - prev_ns) / (dt * 1e9)) * 100.0, 0.0, 100.0)
                    gpu_source = "msm"
                sess["prev_gpu_ns"] = cur_ns
                sess["prev_gpu_ts"] = now

        # CPU single-core saturation (/proc/stat -> 1 small file read)
        cpu_max_core = None
        stat_txt = self._read_text(os.path.join(self._proc, "stat"), 32768)
        cores = parse_proc_stat_cores(stat_txt) if stat_txt else {}
        if cores:
            prev_cores = sess.get("prev_cores")
            if prev_cores:
                max_pct = None
                for cpu, (busy, total) in cores.items():
                    pb, pt = prev_cores.get(cpu, (None, None))
                    if pt is not None and total > pt and busy >= pb:
                        pct = _clamp(100.0 * (busy - pb) / (total - pt), 0.0, 100.0)
                        max_pct = pct if max_pct is None else max(max_pct, pct)
                cpu_max_core = max_pct
            sess["prev_cores"] = cores

        # GPU clock ratio (prefer already-fetched gpufloor values; fallback to devfreq)
        gpu_clk_ratio = None
        cur_m = _float_or_none(gpu_cur_mhz)
        max_m = _float_or_none(gpu_max_mhz)
        if cur_m is not None and max_m is not None and max_m > 0:
            gpu_clk_ratio = _clamp(cur_m / max_m, 0.0, 1.0)
        else:
            gpu_clk_ratio = self._read_devfreq_ratio()

        return {
            "gpu_busy": round(gpu_busy, 1) if gpu_busy is not None else None,
            "cpu_max_core": round(cpu_max_core, 1) if cpu_max_core is not None else None,
            "gpu_clk_ratio": round(gpu_clk_ratio, 3) if gpu_clk_ratio is not None else None,
            "gpu_source": gpu_source,
        }


def _output_height(s3_log):
    out_str = (s3_log or {}).get("output") or ""
    m = _RX_OUT_HEIGHT.search(str(out_str))
    return int(m.group(1)) if m else 1080


def _render_height(s3_log):
    ren_str = (s3_log or {}).get("render") or ""
    m = _RX_OUT_HEIGHT.search(str(ren_str))
    return int(m.group(1)) if m else 0


def _model_offered(gs, model_id):
    models = (gs or {}).get("models")
    if isinstance(models, list) and models:
        for item in models:
            if isinstance(item, dict) and item.get("id") == model_id:
                return bool(item.get("ok"))
        return False
    dev = (gs or {}).get("device") or {}
    if model_id == "fsr4fast" and "fsr4fast" in dev:
        return bool(dev.get("fsr4fast"))
    return True


def _fg_mult_numeric(fg_mult, fg_tel):
    tel_m = (fg_tel or {}).get("mult")
    if isinstance(tel_m, (int, float)) and tel_m >= 2:
        return int(tel_m)
    if isinstance(fg_mult, (int, float)) and fg_mult >= 2:
        return int(fg_mult)
    return 2


class Advisor:
    """Stateful bottleneck classifier with 2-poll hysteresis and strict suppression rules."""

    def __init__(self, sampler=None, confirm_polls=CONFIRM_POLLS, clock=time.monotonic):
        self.sampler = sampler if sampler is not None else TelemetrySampler()
        self.confirm_polls = max(1, int(confirm_polls))
        self._clock = clock
        self._state = {}        # appid -> {"pending": id|None, "streak": int, "prev_fb": int|None, "cooldown_until": float}
        self._last_metrics = {} # appid -> snapshot dict for report.py

    def reset(self, appid):
        aid = str(appid)
        self._state.pop(aid, None)
        self._last_metrics.pop(aid, None)
        self.sampler.reset(aid)

    def clear_streak(self, appid, cooldown_s=ACTION_COOLDOWN_S):
        """Clear pending hysteresis streak and apply a short cooldown without dropping last_metrics (used after 1-click fixes)."""
        aid = str(appid)
        st = self._state.setdefault(aid, {"pending": None, "streak": 0, "prev_fb": None, "cooldown_until": 0.0})
        st["pending"] = None
        st["streak"] = 0
        if cooldown_s and cooldown_s > 0:
            st["cooldown_until"] = float(self._clock()) + float(cooldown_s)

    def last_metrics(self, appid):
        m = self._last_metrics.get(str(appid))
        return dict(m) if isinstance(m, dict) else None

    def _clear_streak(self, st):
        st["pending"] = None
        st["streak"] = 0

    def evaluate(self, appid, gs, pid=None, gpu_cur_mhz=None, gpu_max_mhz=None):
        """Return {'id': str, 'tone': 'blue'|'amber', 'action': dict|None, 'params': dict, 'metrics': {...}} or None."""
        aid = str(appid)
        if not isinstance(gs, dict) or not gs.get("running"):
            self.reset(aid)
            return None

        st = self._state.setdefault(aid, {"pending": None, "streak": 0, "prev_fb": None, "cooldown_until": 0.0})
        s3 = gs.get("sgsr3") or {}
        s3_log = s3.get("log") or {}
        s3_live = s3.get("live") or {}
        s3_npu = s3.get("npu") or {}
        s3_npu_layer = s3_npu.get("layer") or {}
        s3_log_npu = s3_log.get("npu") or {}
        nx = gs.get("npu_extra") or {}
        fg_tel = nx.get("fg_telemetry") or {}
        sr_tel = nx.get("sr_telemetry") or {}
        dev = gs.get("device") or {}
        soc = str(dev.get("soc") or "").upper()
        check_reason = str((gs.get("check") or {}).get("reason") or "")

        # Derive GPU cur/max MHz from already-fetched gpufloor status when not passed explicitly
        if gpu_cur_mhz is None or gpu_max_mhz is None:
            gf = s3.get("gpu_floor") or {}
            if gpu_cur_mhz is None:
                gpu_cur_mhz = gf.get("cur_mhz")
            if gpu_max_mhz is None:
                steps = gf.get("steps_mhz") or []
                if steps:
                    gpu_max_mhz = max(steps)

        hw = self.sampler.sample(aid, pid=pid, gpu_cur_mhz=gpu_cur_mhz, gpu_max_mhz=gpu_max_mhz)
        gpu_busy = hw["gpu_busy"]
        cpu_max = hw["cpu_max_core"]
        gpu_clk_ratio = hw["gpu_clk_ratio"]

        # Extract FrameGen & NPU telemetry
        fg_state = str(fg_tel.get("state") or "")
        fg_active = bool(nx.get("fg") and fg_state == "active")
        fg_ready = bool(nx.get("fg_ready"))
        fg_quality = str(nx.get("fg_quality") or "quality").lower()
        fg_mult_num = _fg_mult_numeric(nx.get("fg_mult"), fg_tel)
        fg_cap = int(nx.get("fg_cap") or 0)
        gs_fps_limit = int(nx.get("gs_fps_limit") or 0)

        base_fps = _float_or_none(fg_tel.get("baseFps")) if fg_tel else None
        shown_fps = _float_or_none(fg_tel.get("shownFps")) if fg_tel else None
        s3_fps = _float_or_none(s3_log.get("fps"))
        fg_npu_ms = _float_or_none(fg_tel.get("npuMs")) or 0.0
        ema_frame_ms = _float_or_none(fg_tel.get("emaFrameMs")) or 0.0
        ema_cpu_ms = _float_or_none(fg_tel.get("emaCpuMs")) or 0.0
        ema_gpu_q_ms = _float_or_none(fg_tel.get("emaGpuQMs")) or 0.0

        sr_model = str(nx.get("sr") or "off").lower()
        sr_tel_active = bool(sr_model != "off" and sr_tel.get("state") == "active")
        sr_npu_ms = (
            _float_or_none(sr_tel.get("npuMs"))
            or _float_or_none(s3_npu_layer.get("htp_ms"))
            or _float_or_none(s3_log_npu.get("htp_ms"))
            or 0.0
        )
        total_npu_ms = round(sr_npu_ms + (fg_npu_ms if fg_active else 0.0), 2)

        # Track s3 NPU fallback delta
        cur_fb = s3_log_npu.get("fallbacks")
        fb_delta = 0
        if isinstance(cur_fb, int):
            if st["prev_fb"] is not None and cur_fb > st["prev_fb"]:
                fb_delta = cur_fb - st["prev_fb"]
            st["prev_fb"] = cur_fb

        metrics = {}
        if gpu_busy is not None:
            metrics["gpu_busy"] = gpu_busy
        if cpu_max is not None:
            metrics["cpu_max"] = cpu_max
        if gpu_clk_ratio is not None:
            metrics["gpu_clk_ratio"] = gpu_clk_ratio
        if total_npu_ms > 0:
            metrics["npu_ms"] = total_npu_ms
        if ema_frame_ms > 0:
            metrics["ema_frame_ms"] = round(ema_frame_ms, 2)
        if ema_cpu_ms > 0:
            metrics["ema_cpu_ms"] = round(ema_cpu_ms, 2)
        if ema_gpu_q_ms > 0:
            metrics["ema_gpu_q_ms"] = round(ema_gpu_q_ms, 2)
        if base_fps is not None and base_fps > 0:
            metrics["base_fps"] = round(base_fps, 1)
        if shown_fps is not None and shown_fps > 0:
            metrics["shown_fps"] = round(shown_fps, 1)
        if s3_fps is not None and s3_fps > 0:
            metrics["s3_fps"] = round(s3_fps, 1)
        if hw.get("gpu_source"):
            metrics["gpu_source"] = hw["gpu_source"]
        self._last_metrics[aid] = metrics

        # ---- Post-action cooldown ----
        now_mono = float(self._clock())
        if now_mono < float(st.get("cooldown_until") or 0.0):
            self._clear_streak(st)
            return None

        # ---- Hard suppression rules (apply to all hints incl. low_render_res_360p) ----
        run_secs = gs.get("run_secs")
        if run_secs is not None and run_secs < WARMUP_SECS:
            self._clear_streak(st)
            return None

        # Restart needed, conflicts, or launch warnings
        kit_needs_restart = bool(s3.get("installed") and not s3.get("log"))
        if kit_needs_restart or nx.get("sr_needs_restart") or nx.get("fg_needs_restart"):
            self._clear_streak(st)
            return None
        if (nx.get("conflicts") or []) or (gs.get("launch_warnings") or []):
            self._clear_streak(st)
            return None

        # FG paused or Steam-capped
        if fg_state == "low_fps":
            self._clear_streak(st)
            return None
        fg_steam_cap = bool(
            nx.get("fg")
            and 0 < gs_fps_limit <= 60
            and not ((shown_fps or 0.0) > gs_fps_limit + 5.0)
            and not ((base_fps or 0.0) > (gs_fps_limit / max(2, fg_mult_num)) + 5.0)
        )
        if fg_steam_cap:
            self._clear_streak(st)
            return None

        # Broken/warning status (mirrors statusOf YELLOW/RED states)
        if (
            gs.get("layer_on")
            or s3.get("intact") is False
            or gs.get("not_in_launch")
            or s3_log.get("fsr4_fallback")
            or s3_log.get("sgsr2_fallback")
            or s3_log.get("fsr3_fallback")
            or s3_log.get("dittosr_fallback")
            or s3_log.get("not_offered")
            or s3_log_npu.get("state") == "fallback"
            or sr_tel.get("state") in ("surf_cap", "npu_err")
        ):
            self._clear_streak(st)
            return None

        # Smooth / player-capped flags (low_render_res_360p is exempt from base_fps >= 54)
        smooth_or_capped = (
            (base_fps is not None and base_fps >= 54.0)
            or (shown_fps is not None and shown_fps >= 110.0)
            or (fg_cap > 0 and base_fps is not None and base_fps >= (fg_cap - 2.0))
            or (gs_fps_limit > 0 and max(base_fps or 0.0, shown_fps or 0.0) >= (gs_fps_limit - 2.0) and max(base_fps or 0.0, shown_fps or 0.0) > 0)
        )

        # ---- Priority decision tree ----
        model = str(gs.get("model") or "off").lower()
        fastgrid = int(s3_live.get("fastgrid") or 0)
        out_h = _output_height(s3_log)
        render_h = _render_height(s3_log)
        is_elite = soc in ("SM8750", "SM8850")
        s3_npu_active = bool(
            s3.get("installed")
            and model in ("fsr4", "fsr4fast", "anf")
            and (s3_log_npu.get("state") == "on" or bool(s3_live.get("npu")))
        )
        npu_sr_active = s3_npu_active or sr_tel_active

        cand_id = None
        tone = "blue"
        action = None
        params = {}

        # 1. NPU busy (highest priority, skipped if smooth/capped)
        if not smooth_or_capped:
            npu_busy = (
                npu_sr_active
                and fg_active
                and ((sr_npu_ms + fg_npu_ms >= 9.5) or (fg_mult_num >= 3 and fg_npu_ms >= 3.5))
            ) or (fb_delta > 0)
            if npu_busy:
                if fg_active and fg_quality in ("quality", "ultra"):
                    cand_id = "npu_try_fg_fast"
                    tone = "amber"
                    action = {"type": "fg_quality", "value": "fast"}
                elif model == "fsr4" and _model_offered(gs, "fsr4fast"):
                    cand_id = "npu_try_fsr4fast"
                    tone = "amber"
                    action = {"type": "model", "value": "fsr4fast"}
                elif sr_model == "cunny_hq" and nx.get("sr_cunny_ready", True):
                    cand_id = "npu_try_cunny"
                    tone = "amber"
                    action = {"type": "sr_model", "value": "cunny"}

        # 2. Low render resolution guardrail on SM8750/SM8850 (exempt from base_fps >= 54 suppression!)
        if (
            cand_id is None
            and s3.get("installed")
            and s3_log.get("sgsr3")
            and model in ("fsr4", "fsr4fast")
            and 0 < render_h <= 400
            and out_h >= 1080
            and is_elite
        ):
            cand_id = "low_render_res_360p"
            tone = "amber"
            params = {"h": render_h}
            if model == "fsr4fast" and fastgrid == 648:
                action = {"type": "fastgrid", "value": 0}

        if cand_id is None and smooth_or_capped:
            self._clear_streak(st)
            return None

        # 3. GPU limited
        if cand_id is None:
            gpu_lim = (
                gpu_busy is not None
                and gpu_busy >= 88.0
                and (gpu_clk_ratio is None or gpu_clk_ratio >= 0.85)
            ) or (
                gpu_busy is None
                and ema_frame_ms > 0.0
                and ema_gpu_q_ms >= 0.68 * ema_frame_ms
                and base_fps is not None
                and 0.0 < base_fps < 48.0
            )
            if gpu_lim:
                if model == "fsr4" and _model_offered(gs, "fsr4fast"):
                    cand_id = "gpu_try_fsr4fast"
                    action = {"type": "model", "value": "fsr4fast"}
                elif model == "fsr4fast" and fastgrid in (0, 810) and out_h == 1080 and not (0 < render_h <= 400):
                    if is_elite:
                        cand_id = "gpu_try_720p"
                        action = {"type": "fastgrid", "value": 720}
                    else:
                        cand_id = "gpu_try_648p"
                        action = {"type": "fastgrid", "value": 648}
                else:
                    cand_id = "gpu_generic"
                tone = "blue"

        # 4. CPU limited
        if cand_id is None:
            low_fps_ok = (
                (base_fps is not None and 0.0 < base_fps < 48.0)
                or (base_fps is None and gpu_busy is not None and gpu_busy >= 15.0)
            )
            cpu_sat = (
                (cpu_max is not None and cpu_max >= 85.0)
                or (ema_frame_ms > 20.0 and (ema_cpu_ms / ema_frame_ms) >= 0.68)
            )
            if gpu_busy is not None and gpu_busy <= 72.0 and cpu_sat and low_fps_ok:
                blocked = check_reason in ("anticheat", "not_installed")
                if not fg_active and fg_ready and not blocked:
                    cand_id = "cpu_try_fg"
                    action = {"type": "fg_enable", "value": True}
                else:
                    cand_id = "cpu_fg_on"
                tone = "blue"

        # ---- 2-poll hysteresis ----
        if cand_id is None:
            self._clear_streak(st)
            return None

        if st["pending"] == cand_id:
            st["streak"] += 1
        else:
            st["pending"] = cand_id
            st["streak"] = 1

        if st["streak"] < self.confirm_polls:
            return None

        return {"id": cand_id, "tone": tone, "action": action, "params": params, "metrics": dict(metrics)}
