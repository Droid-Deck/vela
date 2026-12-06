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
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO = "zrprod9-cmyk/vela"
RELEASES_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
INSTALLER_URL = f"https://github.com/{REPO}/releases/latest/download/install-vela-npu.sh"
EXPECTED_DOWNLOAD_ORIGIN = f"https://github.com/{REPO}/releases/download/"

HELPER_PATH = "/var/lib/vela-npu/vela-npu-update.sh"
STAGE_DIR = "/var/lib/vela-npu/.stage"
INSTALL_LOG_FILE = "npu-install.log"
EXT_RELEASE_PATH = "/var/lib/extensions/armada-vela-npu-qnn/usr/lib/extension-release.d/extension-release.armada-vela-npu-qnn"
EXT_RAW_PATH = "/var/lib/extensions/armada-vela-npu.raw"
CACHE_FILE = "npu_update.json"
CHECK_EVERY = 24 * 3600

_PKG_RE = re.compile(r"^X_VELA_NPU_PACKAGE=(\d+)\s*$", re.MULTILINE)
_ASSET_RE = re.compile(r"^vela-npu-sysext-(\d+)\.raw$")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


def _clean_subproc_env(stage_dir=None):
    """Subprocess env with LC_ALL=C (fixes broken en_US.UTF-8 locales & sudo prompts) and no Decky frozen Python overrides."""
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    if stage_dir:
        env["TMPDIR"] = stage_dir
        env["VELA_NPU_STAGE_DIR"] = stage_dir
    return env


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
    """Extract latest NPU package number, size, tag and installer URL from GitHub release JSON."""
    if not isinstance(answer, dict) or answer.get("draft") or answer.get("prerelease"):
        return None
    tag = str(answer.get("tag_name") or "")
    pkg = None
    raw_size = None
    has_installer = False
    installer_sha256_url = None
    for a in answer.get("assets") or []:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "")
        m = _ASSET_RE.match(name)
        if m:
            pkg = int(m.group(1))
            raw_size = a.get("size")
        elif name == "install-vela-npu.sh":
            has_installer = True
        elif name in ("install-vela-npu.sh.sha256", "SHA256SUMS") and a.get("browser_download_url"):
            if name == "install-vela-npu.sh.sha256" or installer_sha256_url is None:
                installer_sha256_url = str(a.get("browser_download_url"))
    if pkg is None or not has_installer:
        return None
    out = {
        "pkg": pkg,
        "tag": tag,
        "raw_size": raw_size,
    }
    if installer_sha256_url:
        out["installer_sha256_url"] = installer_sha256_url
    return out


def _classify_stage(line):
    lo = line.lower()
    if "== 0." in lo or "downloading latest" in lo:
        return "downloading"
    if "== 1." in lo or "our image" in lo:
        return "downloading"
    if "sha256 ok" in lo:
        return "verifying"
    if "== 2." in lo or "dsp shell" in lo:
        return "dsp"
    if "== 3." in lo or "install the two extensions" in lo:
        return "installing"
    if "== 4." in lo or "== 5." in lo:
        return "starting"
    if "== 6." in lo or "check every graph" in lo:
        return "checking"
    return None


class NpuUpdater:
    def __init__(self, settings_dir, log=print, urlopen=urllib.request.urlopen, now=time.time,
                 ssl_context=None, ext_release_path=EXT_RELEASE_PATH, helper_path=HELPER_PATH,
                 stage_dir=STAGE_DIR):
        self.settings_dir = settings_dir
        self.cache_path = os.path.join(settings_dir, CACHE_FILE)
        self.install_log_path = os.path.join(settings_dir, INSTALL_LOG_FILE)
        self._preferred_stage_dir = stage_dir
        self.log = log
        self._urlopen = urlopen
        self.now = now
        self._ssl_factory = ssl_context
        self._ssl = None
        self._ext_release_path = ext_release_path
        self._helper_path = helper_path
        self._lock = threading.Lock()
        self._bg_checking = False
        self._job = {
            "state": "idle",   # idle | running | ok | ok_npu_off | error
            "stage": "",
            "error": None,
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

    def check_npu_update(self, ttl=CHECK_EVERY):
        """Lightweight non-blocking cached NPU package update check; refreshes in background when cache exceeds `ttl`."""
        installed = installed_npu_package(self._ext_release_path)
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
            "latest_pkg": latest_pkg,
            "latest_tag": c.get("tag") if isinstance(c, dict) else None,
            "has_update": bool(latest_pkg and (installed is None or latest_pkg > installed)),
            "checked_at": checked_at or None,
            "checking": checking,
        }

    def passwordless_ready(self):
        """True iff locked-down sudo -n helper is installed and executable without password."""
        if not os.path.isfile(self._helper_path):
            return False
        try:
            r = subprocess.run(
                ["sudo", "-n", self._helper_path, "--check"],
                capture_output=True, text=True, timeout=4,
                env=_clean_subproc_env(),
            )
            return r.returncode == 0 and "VELA_NPU_UPDATER_READY" in (r.stdout or "")
        except (OSError, subprocess.SubprocessError):
            return False

    def status(self, refresh_remote=False):
        installed = installed_npu_package(self._ext_release_path)
        latest = self.check_latest(force=refresh_remote) if refresh_remote else self._load_cache()
        latest_pkg = latest.get("pkg") if isinstance(latest, dict) else None
        has_update = bool(latest_pkg and (installed is None or latest_pkg > installed))
        with self._lock:
            job = dict(self._job)
            job["lines"] = list(self._job["lines"][-12:])
        return {
            "installed_pkg": installed,
            "latest_pkg": latest_pkg,
            "latest_tag": (latest.get("tag") if isinstance(latest, dict) else None),
            "raw_size": (latest.get("raw_size") if isinstance(latest, dict) else None),
            "has_update": has_update,
            "passwordless": self.passwordless_ready(),
            "job": job,
        }

    def start(self, password=None, game_running=False):
        if game_running:
            return {"ok": False, "error": "game_running"}
        with self._lock:
            if self._job["state"] == "running":
                return {"ok": True, "already_running": True}
        pwless = self.passwordless_ready()
        if not pwless and not password:
            return {"ok": False, "need_password": True}

        with self._lock:
            self._job = {
                "state": "running",
                "stage": "downloading",
                "error": None,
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
        return {"ok": True, "passwordless": pwless}

    def _append_line(self, line):
        st = _classify_stage(line)
        with self._lock:
            if st:
                self._job["stage"] = st
            self._job["lines"].append(line[:240])
            if len(self._job["lines"]) > 40:
                self._job["lines"] = self._job["lines"][-40:]

    def _finish(self, state, error=None, exit_code=None):
        with self._lock:
            self._job["state"] = state
            self._job["error"] = error
            self._job["exit_code"] = exit_code
            self._job["finished_at"] = float(self.now())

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

        def _finish_logged(state, error=None, exit_code=None):
            _log_line(f"=== finished: state={state} error={error} exit_code={exit_code} ===")
            self._finish(state, error, exit_code)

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
                _log_line(line)
                self._append_line(line)

            rc = proc.wait()
            if bad_pw and rc != 0:
                _finish_logged("error", "bad_password", rc)
            elif rc == 0:
                _finish_logged("ok", None, 0)
            elif rc == 3:
                _finish_logged("ok_npu_off", "npu_selfcheck_off", 3)
            else:
                _finish_logged("error", f"exit:{rc}", rc)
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
