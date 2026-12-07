"""Plugin UI & global system preferences (language, NPU power mode, global pause) persisted under Decky settings."""
import glob
import json
import os
import threading

VALID_LANGS = (
    "auto",
    "en",
    "zh-CN",
    "zh-TW",
    "ru",
    "uk",
    "ja",
    "ko",
    "es",
    "pt-BR",
    "de",
    "fr",
)
DEFAULT_LANG = "auto"

VALID_NPU_POWER_MODES = ("auto", "eco", "perf")
DEFAULT_NPU_POWER_MODE = "auto"
AUTO_ECO_BATTERY_PCT = 25


def normalize_lang(code):
    raw = str(code or "").strip()
    return raw if raw in VALID_LANGS else DEFAULT_LANG


def normalize_npu_power_mode(mode):
    raw = str(mode or "").strip().lower()
    if raw == "performance":
        raw = "perf"
    return raw if raw in VALID_NPU_POWER_MODES else DEFAULT_NPU_POWER_MODE


def read_battery_state(power_supply_root="/sys/class/power_supply"):
    """Return (capacity_pct: int|None, discharging: bool) from Linux power_supply sysfs. Never raises."""
    try:
        entries = sorted(glob.glob(os.path.join(power_supply_root, "*")))
    except OSError:
        return None, False
    for entry in entries:
        try:
            cap_p = os.path.join(entry, "capacity")
            if not os.path.isfile(cap_p):
                continue
            t_p = os.path.join(entry, "type")
            if os.path.isfile(t_p):
                if open(t_p, encoding="utf-8", errors="ignore").read().strip().lower() != "battery":
                    continue
            cap_s = open(cap_p, encoding="utf-8", errors="ignore").read().strip()
            if not cap_s.isdigit():
                continue
            cap = int(cap_s)
            st_p = os.path.join(entry, "status")
            st = open(st_p, encoding="utf-8", errors="ignore").read().strip().lower() if os.path.isfile(st_p) else ""
            return cap, (st == "discharging")
        except OSError:
            continue
    return None, False


def _power_mode_paths():
    paths = []
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if not xdg and hasattr(os, "getuid"):
        xdg = f"/run/user/{os.getuid()}"
    if xdg:
        paths.append(os.path.join(xdg, "vela-npu", "diag", "power_mode"))
        paths.append(os.path.join(xdg, "vela-npu", "power_mode"))
    paths.append("/run/vela-npu/diag/power_mode")
    return paths


def write_power_mode_file(effective_mode, paths=None):
    """Write effective NPU power mode ('auto'|'eco'|'perf') for live fsr4npud reload. Returns list of written paths."""
    mode = normalize_npu_power_mode(effective_mode)
    written = []
    for path in (paths if paths is not None else _power_mode_paths()):
        try:
            parent = os.path.dirname(path)
            if parent and not os.path.isdir(parent):
                if path.startswith("/run/vela-npu/"):
                    continue  # created by vela-npu-setup.service; never mkdir /run root dirs as UID 1000
                os.makedirs(parent, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(mode + "\n")
            os.replace(tmp, path)
            written.append(path)
        except OSError:
            continue
    return written


class Settings:
    def __init__(self, settings_dir, log=print, power_mode_paths=None, power_supply_root="/sys/class/power_supply"):
        self.path = os.path.join(settings_dir, "ui_settings.json")
        self.log = log
        self._power_mode_paths = power_mode_paths
        self._power_supply_root = power_supply_root
        self.lock = threading.Lock()
        self.data = {
            "lang": DEFAULT_LANG,
            "npu_power_mode": DEFAULT_NPU_POWER_MODE,
            "auto_eco_battery": True,
            "paused_all": False,
        }
        try:
            with open(self.path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data["lang"] = normalize_lang(loaded.get("lang"))
                self.data["npu_power_mode"] = normalize_npu_power_mode(loaded.get("npu_power_mode"))
                if "auto_eco_battery" in loaded:
                    self.data["auto_eco_battery"] = bool(loaded["auto_eco_battery"])
                if "paused_all" in loaded:
                    self.data["paused_all"] = bool(loaded["paused_all"])
        except (OSError, ValueError):
            pass

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)

    def get_lang(self):
        with self.lock:
            return normalize_lang(self.data.get("lang"))

    def set_lang(self, code):
        raw = str(code or "").strip()
        if raw not in VALID_LANGS:
            raise ValueError(f"unsupported language {code!r}")
        with self.lock:
            self.data["lang"] = raw
            self._save()
        self.log(f"settings: lang -> {raw}")
        return raw

    def get_npu_power_mode(self):
        with self.lock:
            return normalize_npu_power_mode(self.data.get("npu_power_mode"))

    def get_auto_eco_battery(self):
        with self.lock:
            return bool(self.data.get("auto_eco_battery", True))

    def effective_npu_power_mode(self, battery_pct=None, discharging=None):
        mode = self.get_npu_power_mode()
        auto_eco = self.get_auto_eco_battery()
        if mode == "auto" and auto_eco:
            if battery_pct is None or discharging is None:
                cap, dis = read_battery_state(self._power_supply_root)
                battery_pct = cap if battery_pct is None else battery_pct
                discharging = dis if discharging is None else discharging
            if discharging and battery_pct is not None and battery_pct < AUTO_ECO_BATTERY_PCT:
                return "eco"
        return mode

    def apply_npu_power_mode(self, battery_pct=None, discharging=None):
        eff = self.effective_npu_power_mode(battery_pct=battery_pct, discharging=discharging)
        write_power_mode_file(eff, paths=self._power_mode_paths)
        return eff

    def set_npu_power_mode(self, mode, auto_eco_battery=None):
        raw = str(mode or "").strip().lower()
        if raw == "performance":
            raw = "perf"
        if raw not in VALID_NPU_POWER_MODES:
            raise ValueError(f"unsupported npu_power_mode {mode!r}")
        with self.lock:
            self.data["npu_power_mode"] = raw
            if auto_eco_battery is not None:
                self.data["auto_eco_battery"] = bool(auto_eco_battery)
            self._save()
        eff = self.apply_npu_power_mode()
        self.log(f"settings: npu_power_mode -> {raw} (effective={eff}, auto_eco_battery={self.get_auto_eco_battery()})")
        return {"npu_power_mode": raw, "effective_npu_power_mode": eff, "auto_eco_battery": self.get_auto_eco_battery()}

    def get_paused_all(self):
        with self.lock:
            return bool(self.data.get("paused_all", False))

    def set_paused_all(self, paused):
        val = bool(paused)
        with self.lock:
            self.data["paused_all"] = val
            self._save()
        self.log(f"settings: paused_all -> {val}")
        return val

    def get_all(self):
        with self.lock:
            return {
                "lang": normalize_lang(self.data.get("lang")),
                "npu_power_mode": normalize_npu_power_mode(self.data.get("npu_power_mode")),
                "auto_eco_battery": bool(self.data.get("auto_eco_battery", True)),
                "paused_all": bool(self.data.get("paused_all", False)),
            }
