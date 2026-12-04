"""In-plugin 1-click NPU system package installer/updater for Gaming Mode (zero Desktop Mode, no root plugin flag).

Two paths:
  1. Passwordless (all updates after Package 31): runs locked-down root-owned
     `sudo -n /var/lib/vela-npu/vela-npu-update.sh` (hardcoded GitHub URL, zero args).
  2. First-time / upgrade from Package <=30: prompts once for the sudo password in Gaming Mode,
     downloads install-vela-npu.sh over HTTPS from github.com/zrprod9-cmyk/vela, verifies its header,
     and runs it via `sudo -S` (password passed only over stdin, never logged or saved). That install
     creates the passwordless helper so every future NPU package update is 1 click with no password.
"""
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
EXT_RELEASE_PATH = "/var/lib/extensions/armada-vela-npu-qnn/usr/lib/extension-release.d/extension-release.armada-vela-npu-qnn"
EXT_RAW_PATH = "/var/lib/extensions/armada-vela-npu.raw"
CACHE_FILE = "npu_update.json"
CHECK_EVERY = 24 * 3600

_PKG_RE = re.compile(r"^X_VELA_NPU_PACKAGE=(\d+)\s*$", re.MULTILINE)
_ASSET_RE = re.compile(r"^vela-npu-sysext-(\d+)\.raw$")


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
    if pkg is None or not has_installer:
        return None
    return {
        "pkg": pkg,
        "tag": tag,
        "raw_size": raw_size,
    }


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
                 ssl_context=None, ext_release_path=EXT_RELEASE_PATH, helper_path=HELPER_PATH):
        self.cache_path = os.path.join(settings_dir, CACHE_FILE)
        self.log = log
        self._urlopen = urlopen
        self.now = now
        self._ssl_factory = ssl_context
        self._ssl = None
        self._ext_release_path = ext_release_path
        self._helper_path = helper_path
        self._lock = threading.Lock()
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

    def _fetch_text(self, url, timeout=20, max_bytes=1 << 20):
        req = urllib.request.Request(url, headers={"User-Agent": "Vela-NPU-Updater"})
        kw = {"timeout": timeout}
        ctx = self._ctx()
        if ctx is not None:
            kw["context"] = ctx
        with self._urlopen(req, **kw) as r:
            return r.read(max_bytes + 1)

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

    def passwordless_ready(self):
        """True iff locked-down sudo -n helper is installed and executable without password."""
        if not os.path.isfile(self._helper_path):
            return False
        try:
            r = subprocess.run(
                ["sudo", "-n", self._helper_path, "--check"],
                capture_output=True, text=True, timeout=4,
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

    def _run_worker(self, pwless, password):
        tmp_script = None
        try:
            if pwless:
                cmd = ["sudo", "-n", self._helper_path]
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            else:
                self._append_line("== 0. downloading latest Vela NPU installer from GitHub")
                try:
                    raw = self._fetch_text(INSTALLER_URL, timeout=45, max_bytes=256 * 1024)
                except Exception as e:
                    self._finish("error", f"download:{e}", 1)
                    return
                txt = raw.decode("utf-8", "replace")
                if not txt.startswith("#!/bin/sh\n") or EXPECTED_DOWNLOAD_ORIGIN not in txt:
                    self._finish("error", "invalid_installer", 1)
                    return
                fd, tmp_script = tempfile.mkstemp(prefix="vela-npu-dl-", suffix=".sh", dir="/tmp")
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
                self._finish("error", "bad_password", rc)
            elif rc == 0:
                self._finish("ok", None, 0)
            elif rc == 3:
                self._finish("ok_npu_off", "npu_selfcheck_off", 3)
            else:
                self._finish("error", f"exit:{rc}", rc)
        except Exception as e:
            self.log(f"npu_updater: worker failed: {e}")
            self._finish("error", f"exception:{e}", 1)
        finally:
            if tmp_script:
                try:
                    os.unlink(tmp_script)
                except OSError:
                    pass
