"""In-plugin 1-click NPU system package installer/updater for Gaming Mode (zero Desktop Mode, no root plugin flag).

Two paths:
  1. Passwordless (all updates after Package 31): runs locked-down root-owned
     `sudo -n /var/lib/vela-npu/vela-npu-update.sh` (hardcoded GitHub URL, zero args).
  2. First-time / upgrade from Package <=30: prompts once for the sudo password in Gaming Mode,
     downloads install-vela-npu.sh over HTTPS from github.com/zrprod9-cmyk/vela, verifies its header,
     and runs it via `sudo -S` (password passed only over stdin, never logged or saved). That install
     creates the passwordless helper so every future NPU package update is 1 click with no password.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO = "zrprod9-cmyk/vela"
RELEASES_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
INSTALLER_URL = f"https://github.com/{REPO}/releases/latest/download/install-vela-npu.sh"
UNINSTALLER_URL = f"https://github.com/{REPO}/releases/latest/download/uninstall-vela-npu.sh"
EXPECTED_DOWNLOAD_ORIGIN = f"https://github.com/{REPO}/releases/download/"
PW_CHECK_TTL = 30.0

HELPER_PATH = "/var/lib/vela-npu/vela-npu-update.sh"
STAGE_DIR = "/var/lib/vela-npu/.stage"
INSTALL_LOG_FILE = "npu-install.log"
EXT_RELEASE_PATH = "/var/lib/extensions/armada-vela-npu-qnn/usr/lib/extension-release.d/extension-release.armada-vela-npu-qnn"
EXT_RAW_PATH = "/var/lib/extensions/armada-vela-npu.raw"
USER_NPU_REL = os.path.join(".local", "share", "vela", "npu")
USER_SERVICE_REL = os.path.join(".config", "systemd", "user", "vela-npu.service")
USER_RELEASE_NAME = "release.env"
CDSP_DEV_PATH = "/dev/fastrpc-cdsp"
OS_DROPIN_PATHS = (
    "/usr/lib/systemd/system/cdsprpcd.service.d/10-armada.conf",
    "/usr/lib/udev/rules.d/61-armada-fastrpc.rules",
    "/usr/lib/udev/rules.d/60-fastrpc.rules",
    "/usr/lib/systemd/system/cdsprpcd.service.d/armada-fastrpc.conf",
    "/etc/systemd/system/cdsprpcd.service.d/armada-fastrpc.conf",
    "/usr/lib/udev/rules.d/60-armada-fastrpc.rules",
)
OS_HEXAGON_DSP_DIR = "/usr/share/hexagon-dsp"
OS_HEXAGON_YAML = "/usr/share/hexagon-dsp/conf.d/armada.yaml"
OS_DSP_SHELL_PATHS = (
    OS_HEXAGON_YAML,
    "/usr/lib/rfsa/adsp/fastrpc_shell_unsigned_3",
    "/usr/share/qcom/fastrpc_shell_unsigned_3",
    "/usr/lib/firmware/qcom/fastrpc_shell_unsigned_3",
    "/usr/share/vela-npu/fastrpc_shell_unsigned_3",
)
CACHE_FILE = "npu_update.json"
CHECK_EVERY = 24 * 3600

_PKG_RE = re.compile(r"^(?:X_VELA_NPU_PACKAGE|VELA_NPU_PACKAGE)=(\d+)\s*$", re.MULTILINE)
_ASSET_RE = re.compile(r"^vela-npu-sysext-(\d+)\.raw$")
_USER_ASSET_RE = re.compile(r"^vela-npu-user-(\d+)\.tar\.zst$")
_USER_SHA_RE = re.compile(r"^vela-npu-user-(\d+)\.tar\.zst\.sha256$")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def _clean_subproc_env(stage_dir=None, user_systemd=False):
    """Subprocess env with LC_ALL=C (fixes broken en_US.UTF-8 locales & sudo prompts) and no Decky frozen Python overrides."""
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    if stage_dir:
        env["TMPDIR"] = stage_dir
        env["VELA_NPU_STAGE_DIR"] = stage_dir
    if user_systemd:
        if not env.get("XDG_RUNTIME_DIR") and hasattr(os, "getuid"):
            env["XDG_RUNTIME_DIR"] = f"/run/user/{os.getuid()}"
        if not env.get("DBUS_SESSION_BUS_ADDRESS") and env.get("XDG_RUNTIME_DIR"):
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={env['XDG_RUNTIME_DIR']}/bus"
    return env


def user_npu_dir(home):
    return os.path.join(home, USER_NPU_REL) if home else ""


def user_service_path(home):
    return os.path.join(home, USER_SERVICE_REL) if home else ""


def _resolve_os_dsp_dirs(yaml_path=OS_HEXAGON_YAML, base_dir=OS_HEXAGON_DSP_DIR):
    """Resolve Armada per-board DSP library directories from /usr/share/hexagon-dsp/conf.d/armada.yaml."""
    dirs = []
    model = ""
    for p in ("/proc/device-tree/model", "/sys/class/dmi/id/product_name"):
        try:
            raw = open(p, "rb").read().split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()
            if raw:
                model = raw
                break
        except OSError:
            pass
    if model and yaml_path and os.path.isfile(yaml_path):
        try:
            cur_machine = None
            for raw_ln in open(yaml_path, encoding="utf-8", errors="ignore"):
                ln = raw_ln.rstrip("\r\n")
                s = ln.strip()
                if not s or s.startswith("#") or s == "machines:":
                    continue
                indent = len(ln) - len(ln.lstrip(" "))
                if indent <= 2 and s.endswith(":"):
                    cur_machine = s[:-1].strip().strip("\"'")
                elif cur_machine == model and "DSP_LIBRARY_PATH:" in s:
                    rel = s.split("DSP_LIBRARY_PATH:", 1)[1].strip().strip("\"'")
                    if rel and not os.path.isabs(rel) and ".." not in rel.split("/"):
                        cdsp_d = os.path.join(base_dir, rel, "cdsp")
                        base_d = os.path.join(base_dir, rel)
                        if os.path.isdir(cdsp_d):
                            dirs.append(cdsp_d)
                        if os.path.isdir(base_d) and base_d not in dirs:
                            dirs.append(base_d)
                    break
        except OSError:
            pass
    return dirs


def rootless_os_ready(cdsp_dev=CDSP_DEV_PATH, dropin_paths=OS_DROPIN_PATHS,
                      shell_paths=OS_DSP_SHELL_PATHS, check_rw=None, dma_heap_dev="/dev/dma_heap/system"):
    """True when the OS provides rootless FastRPC (Armada 20261206+ / PR #1035): drop-in/udev rule, accessible /dev/fastrpc-cdsp + dma_heap, and OS DSP shell."""
    if not cdsp_dev or not os.path.exists(cdsp_dev):
        return False
    if check_rw is not None:
        rw_ok = bool(check_rw(cdsp_dev))
    else:
        # Armada's 60-fastrpc.rules sets /dev/fastrpc-cdsp to 0640 root:fastrpc (kernel fastrpc uses O_RDONLY + ioctl),
        # and grants group fastrpc rw ACL on /dev/dma_heap/system.
        rw_ok = os.access(cdsp_dev, os.R_OK)
        if rw_ok and dma_heap_dev and os.path.exists(dma_heap_dev):
            rw_ok = os.access(dma_heap_dev, os.R_OK | os.W_OK)
    if not rw_ok:
        return False
    if not any(os.path.exists(p) for p in (dropin_paths or ())):
        return False
    if not any(os.path.isfile(p) for p in (shell_paths or ())):
        return False
    return True


def can_migrate_from_sysext(ext_raw_path=EXT_RAW_PATH, ext_release_path=EXT_RELEASE_PATH, rootless=None):
    """True when the OS supports rootless NPU mode and a legacy sysext installation is still present."""
    is_rootless = rootless_os_ready() if rootless is None else bool(rootless)
    if not is_rootless:
        return False
    return bool(
        (ext_raw_path and os.path.exists(ext_raw_path))
        or (ext_release_path and os.path.exists(ext_release_path))
    )


def installed_npu_info(home=None, ext_release_path=EXT_RELEASE_PATH, user_release_path=None):
    """Return {'pkg': int|None, 'mode': 'sysext'|'user'|None} for the active installed NPU package."""
    sys_pkg = installed_npu_package(ext_release_path)
    if sys_pkg is not None:
        return {"pkg": sys_pkg, "mode": "sysext"}
    u_rel = user_release_path or (os.path.join(user_npu_dir(home), USER_RELEASE_NAME) if home else None)
    if u_rel:
        u_pkg = installed_npu_package(u_rel)
        if u_pkg is not None:
            return {"pkg": u_pkg, "mode": "user"}
    return {"pkg": None, "mode": None}


def _validate_tar_members(names):
    """Ensure every archive entry is a safe relative path with no '..' traversal or absolute prefix."""
    checked = 0
    for raw in names:
        name = (raw or "").strip()
        if not name:
            continue
        if "\x00" in name or name.startswith(("/", "\\")):
            raise ValueError(f"unsafe_tar_path:{name}")
        norm = name.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if any(p == ".." for p in parts):
            raise ValueError(f"unsafe_tar_path:{name}")
        if parts and ":" in parts[0]:
            raise ValueError(f"unsafe_tar_path:{name}")
        checked += 1
    if checked == 0:
        raise ValueError("empty_tar_archive")
    return True


def _verify_extracted_tree(root):
    """Ensure no extracted symlink escapes the staging root."""
    real_root = os.path.realpath(root)
    prefix = real_root + os.sep
    for cur, dirs, files in os.walk(root, followlinks=False):
        for entry in list(dirs) + list(files):
            full = os.path.join(cur, entry)
            if os.path.islink(full):
                target = os.path.realpath(os.path.join(os.path.dirname(full), os.readlink(full)))
                if target != real_root and not target.startswith(prefix):
                    raise ValueError(f"unsafe_tar_symlink:{entry}")
    return True


def verify_download(source, expected_size=None, expected_sha256=None):
    """Verify downloaded bytes or file path against Content-Length (expected_size) and optional SHA256 before extraction/execution."""
    if isinstance(source, (bytes, bytearray)):
        size = len(source)
        if expected_size is not None and size != int(expected_size):
            raise ValueError(f"truncated_download:{size}/{int(expected_size)}")
        if expected_sha256:
            got = hashlib.sha256(source).hexdigest().lower()
            want = str(expected_sha256).strip().lower()
            if got != want:
                raise ValueError(f"sha256_mismatch:{got[:12]}!={want[:12]}")
        return True
    size = os.path.getsize(source)
    if expected_size is not None and size != int(expected_size):
        raise ValueError(f"truncated_download:{size}/{int(expected_size)}")
    if expected_sha256:
        h = hashlib.sha256()
        with open(source, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest().lower()
        want = str(expected_sha256).strip().lower()
        if got != want:
            raise ValueError(f"sha256_mismatch:{got[:12]}!={want[:12]}")
    return True


def parse_sha256_manifest(text, filename=None):
    """Extract a 64-hex SHA256 digest from a checksum file (optionally matching `filename`)."""
    lines = (text or "").splitlines()
    if filename:
        for line in lines:
            if filename in line:
                m = _SHA256_RE.search(line)
                if m:
                    return m.group(1).lower()
    for line in lines:
        m = _SHA256_RE.search(line)
        if m:
            return m.group(1).lower()
    return None


def installed_npu_package(ext_release_path=EXT_RELEASE_PATH):
    """Return installed NPU package integer (e.g. 30, 31) or None if not installed."""
    try:
        with open(ext_release_path, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read(8192)
        m = _PKG_RE.search(txt)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return None


def parse_release_npu(answer):
    """Extract latest NPU package number, size, tag, sysext/user archive URLs and SHA256 URLs from GitHub release JSON."""
    if not isinstance(answer, dict) or answer.get("draft") or answer.get("prerelease"):
        return None
    tag = str(answer.get("tag_name") or "")
    pkg = None
    raw_size = None
    has_installer = False
    installer_sha256_url = None
    user_pkg = None
    user_url = None
    user_size = None
    user_asset_name = None
    user_sha256_url = None
    sha256sums_url = None
    for a in answer.get("assets") or []:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "")
        url = str(a.get("browser_download_url") or "")
        m = _ASSET_RE.match(name)
        mu = _USER_ASSET_RE.match(name)
        mus = _USER_SHA_RE.match(name)
        if m:
            pkg = int(m.group(1))
            raw_size = a.get("size")
        elif mu:
            user_pkg = int(mu.group(1))
            user_size = a.get("size")
            user_asset_name = name
            if url.startswith(EXPECTED_DOWNLOAD_ORIGIN):
                user_url = url
        elif mus and url.startswith(EXPECTED_DOWNLOAD_ORIGIN):
            user_sha256_url = url
        elif name == "install-vela-npu.sh":
            has_installer = True
        elif name == "install-vela-npu.sh.sha256" and url:
            installer_sha256_url = url
        elif name == "SHA256SUMS" and url:
            sha256sums_url = url
            if installer_sha256_url is None:
                installer_sha256_url = url
    if user_sha256_url is None and user_url and sha256sums_url and sha256sums_url.startswith(EXPECTED_DOWNLOAD_ORIGIN):
        user_sha256_url = sha256sums_url
    effective_pkg = pkg if pkg is not None else user_pkg
    if effective_pkg is None or (not has_installer and not user_url):
        return None
    out = {
        "pkg": effective_pkg,
        "tag": tag,
        "raw_size": raw_size,
    }
    if installer_sha256_url:
        out["installer_sha256_url"] = installer_sha256_url
    if user_pkg is not None:
        out["user_pkg"] = user_pkg
    if user_url:
        out["user_url"] = user_url
    if user_size is not None:
        out["user_size"] = user_size
    if user_asset_name:
        out["user_asset_name"] = user_asset_name
    if user_sha256_url:
        out["user_sha256_url"] = user_sha256_url
    return out


def _classify_stage(line):
    lo = line.lower()
    if "rolling back" in lo or "vela_npu_rolled_back" in lo:
        return "rolling_back"
    if "== 0." in lo or "downloading latest" in lo:
        return "downloading"
    if "== 1." in lo or "our image" in lo or "downloading user npu" in lo:
        return "downloading"
    if "sha256 ok" in lo or "verifying" in lo:
        return "verifying"
    if "== 2." in lo or "dsp shell" in lo:
        return "dsp"
    if "== 3." in lo or "install the two extensions" in lo or "extracting user npu" in lo:
        return "installing"
    if "== 4." in lo or "== 5." in lo or "starting user vela-npu" in lo:
        return "starting"
    if "== 6." in lo or "check every graph" in lo or "checking user npu" in lo:
        return "checking"
    return None


def classify_error(error_str, lines=()):
    """Map raw updater errors and installer output lines to structured plain-language error codes."""
    blob = " ".join([str(error_str or "")] + [str(x) for x in (lines or ())]).lower()
    if "bad_password" in blob or "incorrect password" in blob or "authentication failure" in blob:
        return "bad_password"
    if "sha256_mismatch" in blob or "sha256 does not match" in blob or "invalid_sha256" in blob or "checksum" in blob:
        return "sha256_mismatch"
    if "no space left" in blob or "enospc" in blob or "disk full" in blob:
        return "no_space"
    if "no dsp partition" in blob or "cannot read the /cdsp/" in blob:
        return "no_dsp_part"
    if "still running" in blob or "pgrep fsr4npud" in blob or "eitembusy" in blob or "daemon_busy" in blob:
        return "daemon_busy"
    if "selfcheck_failed" in blob or "graphs checked do not work" in blob or "graph_check_failed" in blob:
        return "graph_check_failed"
    if "service_start_failed" in blob or "did not start" in blob or "daemon_reload_failed" in blob or "systemd-sysext" in blob:
        return "service_failed"
    if any(k in blob for k in ("download:", "download failed", "urlopen", "timed out", "temporary failure", "name or service", "could not resolve", "network", "no_user_package")):
        return "network"
    return "other"


class NpuUpdater:
    def __init__(self, settings_dir, log=print, urlopen=urllib.request.urlopen, now=time.time,
                 ssl_context=None, ext_release_path=EXT_RELEASE_PATH, helper_path=HELPER_PATH,
                 stage_dir=STAGE_DIR, home=None, ext_raw_path=EXT_RAW_PATH,
                 rootless_check=None, user_dir=None, user_service_file=None,
                 run_cmd=subprocess.run, on_complete=None):
        self.settings_dir = settings_dir
        self.home = home
        self.cache_path = os.path.join(settings_dir, CACHE_FILE)
        self.install_log_path = os.path.join(settings_dir, INSTALL_LOG_FILE)
        self._preferred_stage_dir = stage_dir
        self.log = log
        self._urlopen = urlopen
        self.now = now
        self._ssl_factory = ssl_context
        self._ssl = None
        self._ext_release_path = ext_release_path
        self._ext_raw_path = ext_raw_path
        self._helper_path = helper_path
        self._rootless_check = rootless_check
        self._user_dir = user_dir if user_dir is not None else (user_npu_dir(home) if home else None)
        self._user_service_file = user_service_file if user_service_file is not None else (user_service_path(home) if home else None)
        self._run_cmd = run_cmd
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._bg_checking = False
        self._pwless_cache = None  # (ts_mono, bool)
        self._job = {
            "state": "idle",   # idle | running | ok | ok_npu_off | error
            "stage": "",
            "error": None,
            "error_code": None,
            "rolled_back": False,
            "exit_code": None,
            "lines": [],
            "started_at": 0.0,
            "finished_at": 0.0,
        }

    def _ctx(self):
        if self._ssl is None and self._ssl_factory is not None:
            self._ssl = self._ssl_factory()
        return self._ssl

    def _stage_dir(self):
        """Disk-backed staging dir (/var/lib/vela-npu/.stage, falling back to <settings_dir>/.stage) instead of RAM /tmp."""
        for candidate in (self._preferred_stage_dir, os.path.join(self.settings_dir, ".stage")):
            if not candidate:
                continue
            try:
                os.makedirs(candidate, exist_ok=True)
                probe_path = os.path.join(candidate, f".probe-{os.getpid()}")
                with open(probe_path, "wb") as f:
                    f.write(b"ok")
                os.unlink(probe_path)
                return candidate
            except OSError:
                continue
        fallback = os.path.join(self.settings_dir, ".stage")
        os.makedirs(fallback, exist_ok=True)
        return fallback

    def _fetch_text(self, url, timeout=20, max_bytes=1 << 20, expected_sha256=None):
        req = urllib.request.Request(url, headers={"User-Agent": "Vela-NPU-Updater"})
        kw = {"timeout": timeout}
        ctx = self._ctx()
        if ctx is not None:
            kw["context"] = ctx
        with self._urlopen(req, **kw) as r:
            headers = getattr(r, "headers", None)
            cl_raw = headers.get("Content-Length") if headers is not None else None
            expected_size = int(str(cl_raw).strip()) if (cl_raw is not None and str(cl_raw).strip().isdigit()) else None
            data = r.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"download_too_large:{len(data)}")
        verify_download(data, expected_size=expected_size, expected_sha256=expected_sha256)
        return data

    def _download_verified(self, url, dst_path, timeout=60, max_bytes=512 << 20, expected_sha256=None):
        """Stream a tarball/binary to dst_path and verify exact Content-Length + optional SHA256 before tar/install."""
        req = urllib.request.Request(url, headers={"User-Agent": "Vela-NPU-Updater"})
        kw = {"timeout": timeout}
        ctx = self._ctx()
        if ctx is not None:
            kw["context"] = ctx
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        part = dst_path + ".part"
        total = 0
        expected_size = None
        try:
            with self._urlopen(req, **kw) as r, open(part, "wb") as f:
                headers = getattr(r, "headers", None)
                cl_raw = headers.get("Content-Length") if headers is not None else None
                if cl_raw is not None and str(cl_raw).strip().isdigit():
                    expected_size = int(str(cl_raw).strip())
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"download_too_large:{total}")
                    f.write(chunk)
            verify_download(part, expected_size=expected_size, expected_sha256=expected_sha256)
            os.replace(part, dst_path)
            return dst_path
        except Exception:
            try:
                if os.path.exists(part):
                    os.unlink(part)
            except OSError:
                pass
            raise

    def _load_cache(self):
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_cache(self, data):
        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.cache_path)
        except OSError:
            pass

    def check_latest(self, force=False):
        """Check GitHub releases/latest for the newest NPU package number (cached 24h unless force=True)."""
        c = self._load_cache()
        now = float(self.now())
        if not force and c.get("checked_at") and (now - float(c["checked_at"])) < CHECK_EVERY and c.get("pkg"):
            return c
        try:
            raw = self._fetch_text(RELEASES_LATEST, timeout=12, max_bytes=1 << 20)
            info = parse_release_npu(json.loads(raw.decode("utf-8", "replace")))
            if info:
                info["checked_at"] = now
                self._save_cache(info)
                return info
        except Exception as e:
            self.log(f"npu_updater: check_latest failed: {e}")
        return c

    def _installed_info(self):
        u_rel = os.path.join(self._user_dir, USER_RELEASE_NAME) if self._user_dir else None
        return installed_npu_info(home=self.home, ext_release_path=self._ext_release_path, user_release_path=u_rel)

    def is_rootless_ready(self):
        if self._rootless_check is not None:
            return bool(self._rootless_check())
        if not self.home and not self._user_dir:
            return False
        return rootless_os_ready()

    def check_npu_update(self, ttl=CHECK_EVERY):
        """Lightweight non-blocking cached NPU package update check; refreshes in background when cache exceeds `ttl`."""
        info = self._installed_info()
        installed = info["pkg"]
        c = self._load_cache()
        now = float(self.now())
        checked_at = float(c.get("checked_at") or 0.0)
        stale = (not checked_at) or ((now - checked_at) >= ttl) or (not c.get("pkg"))
        checking = False
        if stale:
            with self._lock:
                if not self._bg_checking:
                    self._bg_checking = True
                    checking = True

                    def _bg():
                        try:
                            self.check_latest(force=True)
                        finally:
                            with self._lock:
                                self._bg_checking = False

                    threading.Thread(target=_bg, daemon=True).start()
                else:
                    checking = True
        latest_pkg = c.get("pkg") if isinstance(c, dict) else None
        return {
            "installed_pkg": installed,
            "install_mode": info["mode"],
            "latest_pkg": latest_pkg,
            "latest_tag": c.get("tag") if isinstance(c, dict) else None,
            "has_update": bool(latest_pkg and (installed is None or latest_pkg > installed)),
            "checked_at": checked_at or None,
            "checking": checking,
        }

    def cached_has_update(self):
        """Zero-network cached check used for the System tab amber dot badge."""
        info = self._installed_info()
        installed = info["pkg"]
        c = self._load_cache()
        latest_pkg = c.get("pkg") if isinstance(c, dict) else None
        return bool(latest_pkg and (installed is None or latest_pkg > installed))

    def passwordless_ready(self, fresh=False):
        """True iff locked-down sudo -n helper is installed and executable without password (30s cache)."""
        if not os.path.isfile(self._helper_path):
            self._pwless_cache = None
            return False
        now_m = time.monotonic()
        if not fresh and self._pwless_cache is not None and (now_m - self._pwless_cache[0]) < PW_CHECK_TTL:
            return self._pwless_cache[1]
        try:
            r = subprocess.run(
                ["sudo", "-n", self._helper_path, "--check"],
                capture_output=True, text=True, timeout=4,
                env=_clean_subproc_env(),
            )
            ok = r.returncode == 0 and "VELA_NPU_UPDATER_READY" in (r.stdout or "")
        except (OSError, subprocess.SubprocessError):
            ok = False
        self._pwless_cache = (now_m, ok)
        return ok

    def status(self, refresh_remote=False):
        info = self._installed_info()
        installed = info["pkg"]
        mode = info["mode"]
        rootless = self.is_rootless_ready()
        can_mig = can_migrate_from_sysext(
            ext_raw_path=self._ext_raw_path,
            ext_release_path=self._ext_release_path,
            rootless=rootless,
        )
        latest = self.check_latest(force=refresh_remote) if refresh_remote else self._load_cache()
        latest_pkg = latest.get("pkg") if isinstance(latest, dict) else None
        has_update = bool(latest_pkg and (installed is None or latest_pkg > installed))
        pwless = True if (rootless and mode != "sysext") else self.passwordless_ready()
        with self._lock:
            job = dict(self._job)
            job["lines"] = list(self._job["lines"][-12:])
        return {
            "installed_pkg": installed,
            "install_mode": mode,
            "rootless_ready": rootless,
            "can_migrate": can_mig,
            "latest_pkg": latest_pkg,
            "latest_tag": (latest.get("tag") if isinstance(latest, dict) else None),
            "raw_size": (latest.get("raw_size") if isinstance(latest, dict) else None),
            "has_update": has_update,
            "passwordless": pwless,
            "job": job,
        }

    def start(self, password=None, game_running=False):
        if game_running:
            return {"ok": False, "error": "game_running"}
        with self._lock:
            if self._job["state"] == "running":
                return {"ok": True, "already_running": True}
        self._pwless_cache = None
        info = self._installed_info()
        rootless = self.is_rootless_ready()
        if rootless and info["mode"] != "sysext":
            with self._lock:
                self._job = {
                    "state": "running",
                    "stage": "downloading",
                    "error": None,
                    "error_code": None,
                    "rolled_back": False,
                    "exit_code": None,
                    "lines": [],
                    "started_at": float(self.now()),
                    "finished_at": 0.0,
                }
            t = threading.Thread(target=self._run_user_worker, daemon=True)
            t.start()
            return {"ok": True, "passwordless": True, "mode": "user"}

        pwless = self.passwordless_ready(fresh=True)
        if not pwless and not password:
            return {"ok": False, "need_password": True}

        with self._lock:
            self._job = {
                "state": "running",
                "stage": "downloading",
                "error": None,
                "error_code": None,
                "rolled_back": False,
                "exit_code": None,
                "lines": [],
                "started_at": float(self.now()),
                "finished_at": 0.0,
            }

        t = threading.Thread(
            target=self._run_worker,
            args=(pwless, password if not pwless else None),
            daemon=True,
        )
        t.start()
        return {"ok": True, "passwordless": pwless, "mode": "sysext"}

    def migrate_to_user(self, password=None, game_running=False):
        """Migrate a legacy sysext install to password-free rootless user mode (1-time sudo uninstall + user install)."""
        if game_running:
            return {"ok": False, "error": "game_running"}
        if not self.is_rootless_ready():
            return {"ok": False, "error": "rootless_unavailable"}
        if not password:
            return {"ok": False, "need_password": True}
        with self._lock:
            if self._job["state"] == "running":
                return {"ok": True, "already_running": True}
            self._pwless_cache = None
            self._job = {
                "state": "running",
                "stage": "downloading",
                "error": None,
                "error_code": None,
                "rolled_back": False,
                "exit_code": None,
                "lines": [],
                "started_at": float(self.now()),
                "finished_at": 0.0,
            }
        t = threading.Thread(target=self._run_migrate_worker, args=(password,), daemon=True)
        t.start()
        return {"ok": True, "mode": "migrate"}

    def _run_migrate_worker(self, password):
        stage_dir = self._stage_dir()
        env = _clean_subproc_env(stage_dir=stage_dir)
        tmp_script = None
        try:
            self._append_line("== 0. downloading Vela NPU uninstaller from GitHub")
            raw = self._fetch_text(UNINSTALLER_URL, timeout=45, max_bytes=256 * 1024)
            txt = raw.decode("utf-8", "replace")
            if not txt.startswith("#!/bin/sh\n") or "vela-npu" not in txt:
                self._finish("error", "invalid_uninstaller", 1, error_code="other")
                return
            fd, tmp_script = tempfile.mkstemp(prefix="vela-npu-uninst-", suffix=".sh", dir=stage_dir)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(txt)
            os.chmod(tmp_script, 0o700)
            self._append_line("== 3. removing legacy system extension")
            proc = subprocess.Popen(
                ["sudo", "-S", "-k", "-p", "", "/bin/sh", tmp_script],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env,
            )
            try:
                proc.stdin.write(str(password) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
            bad_pw = False
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                lo = line.lower()
                if "incorrect password" in lo or "sorry, try again" in lo or "authentication failure" in lo:
                    bad_pw = True
                    continue
                self._append_line(line)
            rc = proc.wait()
            if bad_pw and rc != 0:
                self._finish("error", "bad_password", rc, error_code="bad_password")
                return
            if rc != 0:
                self._finish("error", f"uninstall_exit:{rc}", rc)
                return
        except Exception as e:
            self._finish("error", f"migrate:{e}", 1)
            return
        finally:
            if tmp_script:
                try:
                    os.unlink(tmp_script)
                except OSError:
                    pass
        # Legacy sysext removed and OS cdsprpcd restored -> immediately install rootless user package
        self._run_user_worker()

    def _append_line(self, line):
        st = _classify_stage(line)
        with self._lock:
            if st:
                self._job["stage"] = st
            self._job["lines"].append(line[:240])
            if len(self._job["lines"]) > 40:
                self._job["lines"] = self._job["lines"][-40:]

    def _finish(self, state, error=None, exit_code=None, error_code=None, rolled_back=False):
        with self._lock:
            lines = list(self._job["lines"])
            ec = error_code if error_code is not None else (classify_error(error, lines) if state == "error" else None)
            self._job["state"] = state
            self._job["error"] = error
            self._job["error_code"] = ec
            self._job["rolled_back"] = bool(rolled_back)
            self._job["exit_code"] = exit_code
            self._job["finished_at"] = float(self.now())
        self._pwless_cache = None
        cb = getattr(self, "_on_complete", None)
        if cb is not None:
            try:
                cb(state)
            except Exception:
                pass

    def _open_install_log(self, header):
        """Open <settings_dir>/npu-install.log to preserve full stdout+stderr of the last install attempt (never wiped on failure)."""
        try:
            os.makedirs(self.settings_dir, exist_ok=True)
            f = open(self.install_log_path, "w", encoding="utf-8", newline="\n")
            f.write(f"=== Vela NPU install {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(float(self.now())))} ({header}) ===\n")
            f.flush()
            return f
        except OSError as e:
            self.log(f"npu_updater: cannot open install log {self.install_log_path}: {e}")
            return None

    def _run_worker(self, pwless, password):
        tmp_script = None
        stage_dir = self._stage_dir()
        env = _clean_subproc_env(stage_dir=stage_dir)
        logf = self._open_install_log(f"mode={'passwordless' if pwless else 'sudo'} stage={stage_dir}")

        def _log_line(line):
            if logf is not None:
                try:
                    logf.write(line + "\n")
                    logf.flush()
                except OSError:
                    pass

        def _finish_logged(state, error=None, exit_code=None, error_code=None, rolled_back=False):
            _log_line(f"=== finished: state={state} error={error} error_code={error_code} rolled_back={rolled_back} exit_code={exit_code} ===")
            self._finish(state, error, exit_code, error_code=error_code, rolled_back=rolled_back)

        try:
            if pwless:
                cmd = ["sudo", "-n", self._helper_path]
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
            else:
                msg0 = "== 0. downloading latest Vela NPU installer from GitHub"
                self._append_line(msg0)
                _log_line(msg0)
                expected_sha = None
                cache = self._load_cache()
                sha_url = cache.get("installer_sha256_url") if isinstance(cache, dict) else None
                if sha_url:
                    try:
                        sha_raw = self._fetch_text(sha_url, timeout=15, max_bytes=64 * 1024)
                        expected_sha = parse_sha256_manifest(sha_raw.decode("utf-8", "replace"), "install-vela-npu.sh")
                    except Exception as e:
                        _log_line(f"npu_updater: optional checksum fetch skipped: {e}")
                try:
                    raw = self._fetch_text(INSTALLER_URL, timeout=45, max_bytes=256 * 1024, expected_sha256=expected_sha)
                except Exception as e:
                    _log_line(f"ERROR download failed: {e}")
                    _finish_logged("error", f"download:{e}", 1)
                    return
                txt = raw.decode("utf-8", "replace")
                if not txt.startswith("#!/bin/sh\n") or EXPECTED_DOWNLOAD_ORIGIN not in txt or not txt.endswith("\n"):
                    _log_line("ERROR invalid or truncated installer script")
                    _finish_logged("error", "invalid_installer", 1)
                    return
                fd, tmp_script = tempfile.mkstemp(prefix="vela-npu-dl-", suffix=".sh", dir=stage_dir)
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                    f.write(txt)
                os.chmod(tmp_script, 0o700)
                cmd = ["sudo", "-S", "-k", "-p", "", "/bin/sh", tmp_script]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                try:
                    proc.stdin.write(str(password) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass

            bad_pw = False
            rolled_back = False
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                lo = line.lower()
                if "incorrect password" in lo or "sorry, try again" in lo or "authentication failure" in lo:
                    bad_pw = True
                    _log_line("[sudo authentication failed]")
                    continue
                if "vela_npu_rolled_back" in lo:
                    rolled_back = True
                _log_line(line)
                self._append_line(line)

            rc = proc.wait()
            if bad_pw and rc != 0:
                _finish_logged("error", "bad_password", rc, error_code="bad_password", rolled_back=rolled_back)
            elif rc == 0:
                _finish_logged("ok", None, 0)
            elif rc == 3:
                _finish_logged("ok_npu_off", "npu_selfcheck_off", 3)
            else:
                _finish_logged("error", f"exit:{rc}", rc, rolled_back=rolled_back)
        except Exception as e:
            self.log(f"npu_updater: worker failed: {e}")
            _log_line(f"EXCEPTION: {e}")
            _finish_logged("error", f"exception:{e}", 1)
        finally:
            if logf is not None:
                try:
                    logf.close()
                except OSError:
                    pass
            if tmp_script:
                try:
                    os.unlink(tmp_script)
                except OSError:
                    pass

    def _discover_user_graphs(self, npu_dir):
        list_file = os.path.join(npu_dir, "graphs.list")
        if os.path.isfile(list_file):
            try:
                raw = open(list_file, encoding="utf-8").read().strip()
                names = [x.strip() for x in re.split(r"[\s,]+", raw) if x.strip()]
                if names:
                    return names
            except OSError:
                pass
        gdir = os.path.join(npu_dir, "graphs")
        names = []
        try:
            for entry in sorted(os.listdir(gdir)):
                if entry.endswith(".bin") and os.path.isfile(os.path.join(gdir, entry)):
                    names.append(entry[:-4])
        except OSError:
            pass
        return names

    def _render_user_service(self, npu_dir):
        bin_path = os.path.join(npu_dir, "bin", "fsr4npud")
        compiler_bin = os.path.join(npu_dir, "bin", "vela-npu-compile")
        lib_dir = os.path.join(npu_dir, "lib")
        adsp_dir = os.path.join(npu_dir, "adsp")
        graphs_dir = os.path.join(npu_dir, "graphs")
        packs_dir = os.path.join(npu_dir, "packs")
        has_wpack = False
        try:
            has_wpack = os.path.isdir(packs_dir) and any(
                e.endswith(".wpack") and os.path.isfile(os.path.join(packs_dir, e))
                for e in os.listdir(packs_dir)
            )
        except OSError:
            pass
        graphs = self._discover_user_graphs(npu_dir)
        graphs_arg = f" --graphs {','.join(graphs)}" if graphs else ""
        wpack_arg = (
            f" --wpack-dir {packs_dir} --cache-dir %C/vela-npu"
            f" --compiler-bin {compiler_bin} --compile-timeout-ms 90000"
            if has_wpack else ""
        )
        cache_pre = "ExecStartPre=/usr/bin/mkdir -p %C/vela-npu\n" if has_wpack else ""
        adsp_paths = [adsp_dir]
        for d in _resolve_os_dsp_dirs():
            if d not in adsp_paths:
                adsp_paths.append(d)
        for d in ("/usr/lib/rfsa/adsp", "/usr/share/qcom", "/usr/lib/firmware/qcom"):
            if d not in adsp_paths:
                adsp_paths.append(d)
        adsp_env = ";".join(adsp_paths)
        return (
            "[Unit]\n"
            "Description=Vela NPU inference daemon (user-space)\n"
            "After=graphical-session.target\n"
            f"ConditionPathExists=!{self._ext_raw_path}\n"
            "StartLimitIntervalSec=120\n"
            "StartLimitBurst=6\n"
            "\n"
            "[Service]\n"
            "Type=notify\n"
            "NotifyAccess=main\n"
            "RuntimeDirectory=vela-npu\n"
            "ExecStartPre=/usr/bin/mkdir -p %t/vela-npu/diag\n"
            f"{cache_pre}"
            "CPUAffinity=4 5\n"
            f"ExecStart={bin_path}{graphs_arg} --graph-dir {graphs_dir}{wpack_arg} --auto-chip-dir "
            "--max-loaded 6 --max-loaded-graphs 48 --graph-idle-ms 120000 --backend qnn "
            "--max-clients 4 --alloc vk --exec-timeout-ms 2000 --exec-hard-timeout-ms 10000 "
            "--power-grace-ms 2000 --power-preset auto --power-live %t/vela-npu/npu-power.ini "
            "--diag-dir %t/vela-npu/diag\n"
            "Environment=MESA_SHADER_CACHE_DISABLE=true\n"
            "Environment=VELA_NPU_POWER_MODE=auto\n"
            f"Environment=LD_LIBRARY_PATH={lib_dir}\n"
            f"Environment=ADSP_LIBRARY_PATH={adsp_env}\n"
            "Restart=on-failure\n"
            "RestartSec=3\n"
            "RestartPreventExitStatus=2 4\n"
            "TimeoutStartSec=40\n"
            "TimeoutStopSec=10\n"
            "KillMode=mixed\n"
            "\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )

    def _safe_extract_tar_zst(self, archive_path, dst_dir, env):
        r_list = self._run_cmd(
            ["tar", "--zstd", "-tf", archive_path],
            capture_output=True, text=True, timeout=60, env=env,
        )
        if r_list.returncode != 0:
            raise RuntimeError(f"tar_list_failed:{(r_list.stderr or '').strip()[:160]}")
        _validate_tar_members((r_list.stdout or "").splitlines())
        os.makedirs(dst_dir, exist_ok=True)
        r_ext = self._run_cmd(
            ["tar", "--zstd", "--no-same-owner", "--no-same-permissions", "-xf", archive_path, "-C", dst_dir],
            capture_output=True, text=True, timeout=180, env=env,
        )
        if r_ext.returncode != 0:
            raise RuntimeError(f"tar_extract_failed:{(r_ext.stderr or '').strip()[:160]}")
        _verify_extracted_tree(dst_dir)

    def _run_user_worker(self):
        """Zero-sudo rootless NPU package install/update into ~/.local/share/vela/npu + user systemd service."""
        stage_dir = self._stage_dir()
        env = _clean_subproc_env(stage_dir=stage_dir, user_systemd=True)
        logf = self._open_install_log(f"mode=user stage={stage_dir}")
        archive_path = None
        extract_dir = None

        def _emit(line):
            self._append_line(line)
            if logf is not None:
                try:
                    logf.write(line + "\n")
                    logf.flush()
                except OSError:
                    pass

        def _finish_logged(state, error=None, exit_code=None, error_code=None, rolled_back=False):
            if logf is not None:
                try:
                    logf.write(f"=== finished: state={state} error={error} error_code={error_code} rolled_back={rolled_back} exit_code={exit_code} ===\n")
                    logf.flush()
                except OSError:
                    pass
            self._finish(state, error, exit_code, error_code=error_code, rolled_back=rolled_back)

        swapped = False
        had_old = False
        backup_dir = None
        unit_backup = None
        had_old_unit = False

        def _capture_failure_diag():
            for label, cmd in (
                ("journalctl --user vela-npu", ["journalctl", "--user", "-b", "-u", "vela-npu.service", "--no-pager", "-n", "25"]),
                ("cdsprpcd.service", ["systemctl", "is-active", "cdsprpcd.service"]),
                ("dev/fastrpc-cdsp", ["ls", "-la", CDSP_DEV_PATH]),
            ):
                try:
                    r = self._run_cmd(cmd, capture_output=True, text=True, timeout=8, env=env)
                    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
                    if out:
                        _emit(f"--- {label} ---")
                        for ln in out.splitlines()[-15:]:
                            _emit("  " + ln)
                except Exception:
                    pass

        def _rollback_user():
            if not swapped or not had_old or not backup_dir or not os.path.exists(backup_dir):
                return False
            _emit("== rolling back to previous NPU package")
            try:
                self._run_cmd(["systemctl", "--user", "stop", "vela-npu.service"], capture_output=True, text=True, timeout=20, env=env)
            except Exception:
                pass
            try:
                failed_dir = self._user_dir + ".failed"
                if os.path.exists(failed_dir):
                    shutil.rmtree(failed_dir, ignore_errors=True)
                if os.path.exists(self._user_dir):
                    os.replace(self._user_dir, failed_dir)
                os.replace(backup_dir, self._user_dir)
                if os.path.exists(failed_dir):
                    shutil.rmtree(failed_dir, ignore_errors=True)
                if had_old_unit and unit_backup and os.path.isfile(unit_backup):
                    os.replace(unit_backup, self._user_service_file)
                self._run_cmd(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True, timeout=20, env=env)
                self._run_cmd(["systemctl", "--user", "restart", "vela-npu.service"], capture_output=True, text=True, timeout=30, env=env)
                _emit("VELA_NPU_ROLLED_BACK")
                return True
            except Exception as re_err:
                _emit(f"WARNING rollback error: {re_err}")
                return False

        try:
            if not self._user_dir or not self._user_service_file:
                _emit("ERROR user install paths are not configured")
                _finish_logged("error", "no_user_dir", 1)
                return
            info = self._load_cache()
            if not isinstance(info, dict) or not info.get("user_url") or not info.get("user_sha256_url"):
                refreshed = self.check_latest(force=True)
                if isinstance(refreshed, dict) and refreshed.get("user_url"):
                    info = refreshed
            user_url = info.get("user_url") if isinstance(info, dict) else None
            if not user_url or not str(user_url).startswith(EXPECTED_DOWNLOAD_ORIGIN):
                _emit("ERROR no rootless user NPU package in latest release")
                _finish_logged("error", "no_user_package", 1)
                return

            asset_name = info.get("user_asset_name") or os.path.basename(user_url)
            _emit(f"== 1. downloading user NPU package ({asset_name})")
            expected_sha = None
            sha_url = info.get("user_sha256_url")
            if sha_url:
                sha_raw = self._fetch_text(sha_url, timeout=20, max_bytes=64 * 1024)
                expected_sha = parse_sha256_manifest(sha_raw.decode("utf-8", "replace"), asset_name)
                if not expected_sha:
                    raise ValueError("invalid_sha256_manifest")
            archive_path = os.path.join(stage_dir, asset_name)
            self._download_verified(user_url, archive_path, timeout=180, expected_sha256=expected_sha)
            if expected_sha:
                _emit("  sha256 ok")

            _emit("== 3. extracting user NPU package")
            self._run_cmd(["systemctl", "--user", "stop", "vela-npu.service"], capture_output=True, text=True, timeout=20, env=env)
            parent = os.path.dirname(os.path.normpath(self._user_dir))
            os.makedirs(parent, exist_ok=True)
            extract_dir = self._user_dir + ".new"
            backup_dir = self._user_dir + ".old"
            unit_backup = self._user_service_file + ".old"
            if os.path.exists(extract_dir):
                shutil.rmtree(extract_dir, ignore_errors=True)
            self._safe_extract_tar_zst(archive_path, extract_dir, env)

            # Unwrap single top-level directory if the tarball wraps its payload (e.g. vela-npu/...)
            entries = [e for e in os.listdir(extract_dir) if not e.startswith(".")]
            payload_dir = extract_dir
            if len(entries) == 1 and os.path.isdir(os.path.join(extract_dir, entries[0])):
                inner = os.path.join(extract_dir, entries[0])
                if os.path.isdir(os.path.join(inner, "graphs")) or os.path.isdir(os.path.join(inner, "packs")) or os.path.isfile(os.path.join(inner, USER_RELEASE_NAME)):
                    payload_dir = inner

            # Ensure release.env records the installed package number if the archive omitted it
            rel_path = os.path.join(payload_dir, USER_RELEASE_NAME)
            if not os.path.isfile(rel_path) and info.get("user_pkg"):
                with open(rel_path, "w", encoding="utf-8", newline="\n") as rf:
                    rf.write(f"X_VELA_NPU_PACKAGE={int(info['user_pkg'])}\n")

            if payload_dir != extract_dir:
                flat_dir = self._user_dir + ".swap"
                if os.path.exists(flat_dir):
                    shutil.rmtree(flat_dir, ignore_errors=True)
                os.replace(payload_dir, flat_dir)
                shutil.rmtree(extract_dir, ignore_errors=True)
                extract_dir = flat_dir

            if os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)
            had_old = os.path.exists(self._user_dir)
            if had_old:
                os.replace(self._user_dir, backup_dir)
            had_old_unit = os.path.isfile(self._user_service_file)
            if had_old_unit:
                shutil.copy2(self._user_service_file, unit_backup)
            try:
                os.replace(extract_dir, self._user_dir)
                extract_dir = None
                swapped = True
            except Exception:
                if had_old and os.path.exists(backup_dir) and not os.path.exists(self._user_dir):
                    os.replace(backup_dir, self._user_dir)
                raise

            _emit("== 4. starting user vela-npu.service")
            os.makedirs(os.path.dirname(self._user_service_file), exist_ok=True)
            unit_tmp = self._user_service_file + ".tmp"
            with open(unit_tmp, "w", encoding="utf-8", newline="\n") as uf:
                uf.write(self._render_user_service(self._user_dir))
            os.replace(unit_tmp, self._user_service_file)

            r_rel = self._run_cmd(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True, timeout=20, env=env)
            if r_rel.returncode != 0:
                raise RuntimeError(f"daemon_reload_failed:{(r_rel.stderr or '').strip()[:160]}")
            r_en = self._run_cmd(["systemctl", "--user", "enable", "--now", "vela-npu.service"], capture_output=True, text=True, timeout=45, env=env)
            npu_off = False
            if r_en.returncode != 0:
                r_st = self._run_cmd(
                    ["systemctl", "--user", "show", "-p", "ExecMainStatus", "--value", "vela-npu.service"],
                    capture_output=True, text=True, timeout=10, env=env,
                )
                exec_st = (r_st.stdout or "").strip() if r_st.returncode == 0 else ""
                if exec_st == "4":
                    npu_off = True
                else:
                    raise RuntimeError(f"service_start_failed:{(r_en.stderr or '').strip()[:160]}")

            checker = os.path.join(self._user_dir, "bin", "fsr4npu-check")
            if not npu_off and os.path.isfile(checker):
                _emit("== 6. checking user NPU graphs")
                chk_env = {**env, "LD_LIBRARY_PATH": os.path.join(self._user_dir, "lib")}
                r_chk = self._run_cmd(
                    [checker, "--name", "fsr4npud_nf4_k1h", "--runs", "5"],
                    capture_output=True, text=True, timeout=60, env=chk_env,
                )
                for ln in (r_chk.stdout or "").splitlines():
                    if ln.strip():
                        _emit(ln.strip())
                if r_chk.returncode == 4:
                    npu_off = True
                elif r_chk.returncode != 0:
                    raise RuntimeError(f"selfcheck_failed:{r_chk.returncode}")

            # Only remove backups AFTER service start + self-check have both passed!
            if backup_dir and os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)
            if unit_backup and os.path.isfile(unit_backup):
                try:
                    os.unlink(unit_backup)
                except OSError:
                    pass

            if npu_off:
                _finish_logged("ok_npu_off", "npu_selfcheck_off", 3)
            else:
                _finish_logged("ok", None, 0)
        except Exception as e:
            self.log(f"npu_updater: user worker failed: {e}")
            _emit(f"ERROR: {e}")
            if swapped:
                _capture_failure_diag()
            rb = _rollback_user()
            _finish_logged("error", str(e), 1, rolled_back=rb)
        finally:
            if logf is not None:
                try:
                    logf.close()
                except OSError:
                    pass
            if archive_path and os.path.exists(archive_path):
                try:
                    os.unlink(archive_path)
                except OSError:
                    pass
            if extract_dir and os.path.exists(extract_dir):
                shutil.rmtree(extract_dir, ignore_errors=True)

    def uninstall_user(self, game_running=False):
        """Cleanly stop and remove the rootless user-space NPU package and user systemd unit."""
        if game_running:
            return {"ok": False, "error": "game_running"}
        env = _clean_subproc_env(user_systemd=True)
        try:
            self._run_cmd(["systemctl", "--user", "disable", "--now", "vela-npu.service"], capture_output=True, text=True, timeout=20, env=env)
        except (OSError, subprocess.SubprocessError):
            pass
        if self._user_service_file and os.path.exists(self._user_service_file):
            try:
                os.unlink(self._user_service_file)
            except OSError:
                pass
        try:
            self._run_cmd(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True, timeout=20, env=env)
        except (OSError, subprocess.SubprocessError):
            pass
        if self._user_dir and os.path.exists(self._user_dir):
            shutil.rmtree(self._user_dir, ignore_errors=True)
        with self._lock:
            self._job = {
                "state": "idle",
                "stage": "",
                "error": None,
                "exit_code": None,
                "lines": [],
                "started_at": 0.0,
                "finished_at": 0.0,
            }
        return {"ok": True, "uninstalled": True}
