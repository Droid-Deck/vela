"""CPU for the game (0.8.3): a higher cap on the prime core (cpu7, Cortex-X3) while a chosen game runs, inside the
Balanced profile. The Performance profile is avoided on purpose ("heats a lot without a big gain").

Why (console probes): Balanced caps policy7 at 2092.8 MHz
(cpu_underclock=medium; hw max 2956.8) and MangoHud shows the CPU sitting AT that cap in Into the Dead: the cap, not
the governor, limits CPU-bound frames. Levers kept here (no root):
- mild = policy7 scaling_max_freq 2476.8 MHz (the "small" underclock cap), max = 2956.8 MHz (hw max). Only policy7's
  scaling_max_freq changes; governor, policy0/3, GPU, fan, IRQs are never touched; powerd's write methods are never
  called. scaling_max_freq is root:wheel 0664 (udev 60-armada-perf-acls.rules); Decky runs the plugin as uid 1000
  without supplementary groups, so a refused write goes through `sg wheel` (the same helper as gpufloor).
- thread placement: Xwayland + gamescope-wl to cpu3-6 and mangoapp to cpu0-2 (sched_setaffinity on every thread),
  processes whose real/effective uid is 1000 only, so the game's main thread keeps cpu7 for itself. Undone on exit.

Safety:
- the original cap is saved in <settings>/cpuboost.json BEFORE the first write; restore writes it back only while the
  file still holds Vela's value (powerd applied a profile / resumed meanwhile: its value stays). The same file restores
  after a crash at the next start (the reconcile loop's first pass: no boosted game runs -> restore).
- guard every 2 s on max(cpu7-top/middle/bottom, cpuss0..3) by zone type (zone numbers are not fixed):
  >= 85 C one frequency step down, >= 88 C the original cap; one step up after 20 s below 78 C (CPU passive trips are
  90/95 C, so Vela backs off before the kernel throttles).
- battery < 20 % and discharging -> original cap until charging or >= 20 %.
- powerd re-writes the cap on a profile change, Reload or resume: seen as "the file no longer holds Vela's value";
  Vela applies again only if the game still runs and /var/lib/armada/powerd.state says profile=balanced.
- scaling_max_freq reads back the policy's effective max (the kernel's thermal cooling device cpufreq-cpu7 lowers it at
  the 90 C trip): while that device is active a lower read is the kernel, not powerd, and Vela's value still counts.
"""
import json
import os
import shlex
import shutil
import subprocess
import time


def _clean_env():
    """V11 (audit 2026-11-09): the environment for a helper program (bash, sg): without the library and Python paths Decky's
    frozen Python exports to the plugin process (a system program could load Decky's bundled libraries and fail to start).
    Kept in this file: the module imports nothing else of the plugin."""
    return {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH")}


try:
    import grp
    import pwd
except ImportError:  # not Linux (tests on Windows): no sg route
    grp = pwd = None

CPUFREQ_DIR = "/sys/devices/system/cpu/cpufreq"
POLICY = "/sys/devices/system/cpu/cpufreq/policy7"
THERMAL = "/sys/class/thermal"
BATTERY = "/sys/class/power_supply/battery"
POWERD_STATE = "/var/lib/armada/powerd.state"
FILE = "cpuboost.json"
MODES = {"off": 0, "mild": 2476800, "max": 2956800}   # fallback kHz (SM8550 policy7); derived dynamically per chip from scaling_available_frequencies
MILD_RATIO = 0.84   # ~84% of Prime hw max (2476.8 / 2956.8 MHz on SM8550, ~3.6 GHz on SM8750, ~3.85 GHz on SM8850)
ZONE_PREFIXES = ("cpu7-", "cpuss")
HOT_C, CRIT_C, COOL_C, COOL_S = 85.0, 88.0, 78.0, 20.0
BATT_LOW = 20
OWNER_UID = 1000
HELPERS = {"Xwayland": {3, 4, 5, 6}, "gamescope-wl": {3, 4, 5, 6}, "mangoapp": {0, 1, 2}}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _int(text):
    return int(text) if text.isdigit() else 0


def _parse_cpu_list(text):
    cpus = set()
    for tok in text.replace(",", " ").split():
        if "-" in tok:
            a, _, b = tok.partition("-")
            if a.isdigit() and b.isdigit():
                cpus.update(range(int(a), int(b) + 1))
        elif tok.isdigit():
            cpus.add(int(tok))
    return cpus


def detect_prime_policies(cpufreq_dir=CPUFREQ_DIR):
    """Find all highest-frequency cpufreq policy* directories (e.g. [policy7] on SM8550/8650, [policy6] on shared-cluster
    Oryon, or [policy6, policy7] on per-core Oryon 2+6 sharing the same max clock)."""
    found = []   # (max_khz, policy_num, full_path)
    try:
        names = os.listdir(cpufreq_dir)
    except OSError:
        return [os.path.join(cpufreq_dir, "policy7")]
    for name in names:
        if not (name.startswith("policy") and name[6:].isdigit()):
            continue
        p = os.path.join(cpufreq_dir, name)
        mx = _int(_read(os.path.join(p, "cpuinfo_max_freq")))
        if not mx:
            fs = [int(x) for x in _read(os.path.join(p, "scaling_available_frequencies")).split() if x.isdigit()]
            mx = max(fs) if fs else _int(_read(os.path.join(p, "scaling_max_freq")))
        found.append((mx, int(name[6:]), p))
    if not found:
        return [os.path.join(cpufreq_dir, "policy7")]
    top_mx = max(item[0] for item in found)
    floor_mx = int(top_mx * 0.99) if top_mx > 0 else 0
    matched = sorted(((num, p) for mx, num, p in found if mx >= floor_mx), key=lambda item: item[0])
    return [p for _, p in matched] if matched else [os.path.join(cpufreq_dir, "policy7")]


def detect_prime_policy(cpufreq_dir=CPUFREQ_DIR):
    """Find the primary highest-frequency cpufreq policy* directory (policy7 on SM8550/8650, policy6 on Oryon 2+6 SM8750/8850)."""
    return detect_prime_policies(cpufreq_dir)[0]


class CpuBoost:
    def __init__(self, settings_dir, log=print, policy=None, thermal=THERMAL, battery=BATTERY,
                 powerd_state=POWERD_STATE, proc="/proc", runner=subprocess.run, sg=None, sg_group=None,
                 clock=time.monotonic, getaff=None, setaff=None, cpufreq_dir=CPUFREQ_DIR):
        self.path = os.path.join(settings_dir, FILE)
        self.log = log
        if policy is not None:
            self.policies = [policy] if isinstance(policy, str) else list(policy)
        else:
            self.policies = detect_prime_policies(cpufreq_dir)
        self.policy = self.policies[0]
        self._policy_name = "/".join(os.path.basename(p.rstrip("/\\")) or "policy7" for p in self.policies)
        self.thermal, self.battery, self.powerd_state, self.proc = thermal, battery, powerd_state, proc
        self._run = runner
        self._sg = sg if sg is not None else (shutil.which("sg") or "")
        self._sg_group = sg_group or self._file_group
        self._clock = clock
        self._getaff = getaff or getattr(os, "sched_getaffinity", None)
        self._setaff = setaff or getattr(os, "sched_setaffinity", None)
        self._last_err = None
        self._zones = None
        self._cdevs = None
        self._cool_since = None
        self.data = self._load()

    # -- storage: {"games": {appid: mode}, "applied": {"appid", "orig", "hz", "target"} | null,
    #              "threads": {pid: {"comm", "orig": [cpus], "set": [cpus]}}}

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        games = d.get("games") if isinstance(d.get("games"), dict) else {}
        games = {str(a): m for a, m in games.items() if str(a).isdigit() and m in MODES and m != "off"}
        applied = d.get("applied") if isinstance(d.get("applied"), dict) else None
        threads = d.get("threads") if isinstance(d.get("threads"), dict) else {}
        return {"games": games, "applied": applied, "threads": threads}

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)

    # -- sysfs

    def freqs(self):
        return sorted(int(x) for x in _read(os.path.join(self.policy, "scaling_available_frequencies")).split()
                      if x.isdigit())

    def prime_cpus(self):
        """CPU indices belonging to all Prime policies ({7} on SM8550/8650, {6, 7} on Oryon 2+6 SM8750/8850)."""
        cpus = set()
        for pol in self.policies:
            found = set()
            for fn in ("related_cpus", "affected_cpus"):
                found = _parse_cpu_list(_read(os.path.join(pol, fn)))
                if found:
                    break
            if found:
                cpus.update(found)
            else:
                pname = os.path.basename(pol.rstrip("/\\"))
                if pname.startswith("policy") and pname[6:].isdigit():
                    n = int(pname[6:])
                    if n == 6 and len(self.policies) == 1:
                        cpus.update({6, 7})
                    else:
                        cpus.add(n)
        return cpus or {7}

    def helpers(self):
        """Per-helper CPU affinity masks, always excluding Prime cores so Oryon cpu6/cpu7 stay free for the game."""
        prime = self.prime_cpus()
        comp = {3, 4, 5, 6} - prime
        if not comp:
            comp = ({0, 1, 2} - prime) or {0}
        mango = ({0, 1, 2} - prime) or {0}
        return {"Xwayland": comp, "gamescope-wl": comp, "mangoapp": mango}

    def mode_hz(self, mode):
        """Target Prime cap in kHz derived dynamically from scaling_available_frequencies."""
        if mode == "off" or mode not in MODES:
            return 0
        fs = self.freqs()
        if not fs:
            return MODES[mode]
        if mode == "max":
            return fs[-1]
        # mild: highest available frequency <= MILD_RATIO * hw_max
        limit = int(fs[-1] * MILD_RATIO)
        below = [f for f in fs if f <= limit]
        return below[-1] if below else fs[0]

    def cap(self):
        caps = [_int(_read(os.path.join(p, "scaling_max_freq"))) for p in self.policies]
        valid = [c for c in caps if c > 0]
        return min(valid) if valid else 0

    def temp_c(self):
        """max of the prime cpu* and cpuss* zones (by type), in C; None when none is readable."""
        if self._zones is None:
            self._zones = []
            prime = sorted(self.prime_cpus())
            prefixes = tuple(f"cpu{c}-" for c in prime) + tuple(f"cpu-{c}-" for c in prime)
            if 6 in prime:
                prefixes += ("cpu-1-",)   # Oryon Prime cluster zones on SM8750/SM8850 (cpu-1-0-thermal, cpu-1-1-thermal)
            prefixes += ("cpuss",)
            try:
                for z in sorted(os.listdir(self.thermal)):
                    if z.startswith("thermal_zone") and _read(os.path.join(self.thermal, z, "type")).startswith(prefixes):
                        self._zones.append(os.path.join(self.thermal, z, "temp"))
            except OSError:
                pass
        ts = [int(v) for v in (_read(p) for p in self._zones) if v.lstrip("-").isdigit()]
        return max(ts) / 1000.0 if ts else None

    def throttled(self):
        """Any kernel cpufreq-cpu<prime> cooling device is active (cur_state > 0)."""
        if self._cdevs is None:
            self._cdevs = []
            want = {f"cpufreq-cpu{c}" for c in self.prime_cpus()}
            try:
                for c in sorted(os.listdir(self.thermal)):
                    if c.startswith("cooling_device") and _read(os.path.join(self.thermal, c, "type")) in want:
                        self._cdevs.append(os.path.join(self.thermal, c, "cur_state"))
            except OSError:
                pass
        return any(_int(_read(p)) > 0 for p in self._cdevs)

    def profile(self):
        for line in _read(self.powerd_state).splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "profile":
                return v.strip().lower()
        return ""

    def battery_low(self):
        cap = _read(os.path.join(self.battery, "capacity"))
        return cap.isdigit() and int(cap) < BATT_LOW and _read(os.path.join(self.battery, "status")) == "Discharging"

    def _file_group(self, path):
        """The file's group when it is group-writable and this user is listed in it (sg needs no password then), else ''."""
        if not self._sg or grp is None:
            return ""
        try:
            st = os.stat(path)
            if not st.st_mode & 0o020:
                return ""
            g = grp.getgrgid(st.st_gid)
            me = pwd.getpwuid(os.getuid())
            return g.gr_name if (me.pw_name in g.gr_mem or me.pw_gid == st.st_gid) else ""
        except (OSError, KeyError):
            return ""

    def writable(self):
        for pol in self.policies:
            p = os.path.join(pol, "scaling_max_freq")
            if not (os.path.exists(p) and (os.access(p, os.W_OK) or bool(self._sg and self._sg_group(p)))):
                return False
        return bool(self.policies)

    def _write_one(self, path, khz):
        """Write khz to one policy's scaling_max_freq; through `sg <group>` when the plain write is refused."""
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{int(khz)}\n")
            self._last_err = None
            return True
        except PermissionError as e:
            group = self._sg_group(path) if self._sg else ""
            if group:
                cmd = [self._sg, group, "-c", f"printf '%s\\n' {int(khz)} > {shlex.quote(path)}"]
                try:
                    r = self._run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=5, env=_clean_env())  # V11
                    if r.returncode == 0:
                        self._last_err = None
                        return True
                    err = f"sg {group}: exit {r.returncode} {(r.stderr or b'').decode('utf-8', 'replace').strip()[:200]}"
                except (OSError, subprocess.SubprocessError) as e2:
                    err = f"sg {group}: {e2}"
            else:
                err = f"{e} (no group-write for a group this user is in, or no sg)"
        except OSError as e:
            err = str(e)
        if err != self._last_err:
            self.log(f"cpuboost: cannot write {path}: {err}")
            self._last_err = err
        return False

    def _write(self, khz):
        """Write khz to all Prime policies' scaling_max_freq."""
        ok = True
        for pol in self.policies:
            if not self._write_one(os.path.join(pol, "scaling_max_freq"), khz):
                ok = False
        return ok

    def _step(self, khz, up):
        fs = self.freqs()
        if up:
            above = [f for f in fs if f > khz]
            return above[0] if above else khz
        below = [f for f in fs if f < khz]
        return below[-1] if below else khz

    def _at_most(self, khz):
        fs = [f for f in self.freqs() if f <= khz]
        return fs[-1] if fs else 0

    # -- per game

    def mode(self, appid):
        return self.data["games"].get(str(appid), "off")

    def set_mode(self, appid, mode, running):
        if mode not in MODES:
            raise ValueError(f"cpu boost mode {mode!r}")
        if mode == "off":
            self.data["games"].pop(str(appid), None)
        else:
            self.data["games"][str(appid)] = mode
        self._save()
        self.reconcile(running)
        return self.status(appid)

    def _want(self, running):
        """(appid, target kHz) of the running game with the highest mode, or (None, 0)."""
        best = (None, 0)
        for a in running or ():
            hz = self.mode_hz(self.mode(a))
            if hz > best[1]:
                best = (str(a), hz)
        return best

    # -- the 10 s loop: apply / restore, helpers' placement

    def reconcile(self, running):
        appid, target = self._want(running)
        if not appid:
            self.release()
            return
        self._place_helpers()
        a = self.data["applied"]
        if a and a.get("appid") == appid and a.get("target") == target:
            return
        if a:
            self._restore_cap()
        self._apply(appid, target)

    def _apply(self, appid, target):
        if self.profile() != "balanced" or self.battery_low():
            return
        orig = self.cap()
        hz = self._at_most(target)
        if not orig or hz <= orig:
            return   # the cap is already as high (another profile or underclock level): nothing to raise
        self.data["applied"] = {"appid": appid, "orig": orig, "hz": orig, "target": hz}
        self._save()   # original value on disk before the first write
        self._cool_since = None
        t = self.temp_c()
        start = hz if t is None or t < HOT_C else orig
        if start > orig and self._write(start):
            self.data["applied"]["hz"] = start
            self._save()
            self.log(f"cpuboost: {appid} {self._policy_name} cap {orig // 1000} -> {start // 1000} MHz")

    def _restore_cap(self):
        a = self.data["applied"]
        if not a:
            return
        cur = self.cap()
        # only Vela's own value, only inside Balanced (Performance writes hw max = what "max" wrote: that one stays)
        if a.get("hz") != a.get("orig") and (cur == a.get("hz") or self.throttled()) and self.profile() == "balanced":
            if self._write(a["orig"]):
                self.log(f"cpuboost: {self._policy_name} cap back to {a['orig'] // 1000} MHz")
            else:
                return   # keep the record: the next pass tries again
        self.data["applied"] = None
        self._save()

    def release(self):
        """Game exit, Vela off, plugin unload, the first pass after a crash: original cap and thread placement back."""
        self._restore_cap()
        self._unplace_helpers()

    # -- the 2 s guard (only while a cap is applied; no /proc scan unless powerd re-wrote the cap)

    def guard(self, running_fn):
        a = self.data["applied"]
        if not a:
            return
        cur = self.cap()
        if self.profile() != "balanced":
            self.data["applied"] = None   # another profile now owns the cap (its value may equal ours): never write back
            self._save()
            self.log("cpuboost: power profile is no longer Balanced, cap left to powerd")
            return
        if cur != a["hz"] and self.throttled():
            return   # the kernel's thermal limit shows through the read; Vela's request is unchanged
        if cur != a["hz"]:
            # powerd applied a profile / reloaded / resumed: its value is the new original
            self.data["applied"] = None
            self._save()
            if cur:
                self.log(f"cpuboost: {self._policy_name} cap changed by someone else ({a['hz'] // 1000} -> {cur // 1000} MHz)")
            running = running_fn()
            appid, target = self._want(running)
            if appid == a["appid"]:
                self._apply(appid, target)
            return
        if self.battery_low():
            if a["hz"] != a["orig"] and self._write(a["orig"]):
                a["hz"] = a["orig"]
                self._save()
                self.log("cpuboost: battery < 20 %, cap back to the original")
            self._cool_since = None
            return
        t = self.temp_c()
        if t is None:
            return
        new = a["hz"]
        if t >= CRIT_C:
            new = a["orig"]
            self._cool_since = None
        elif t >= HOT_C:
            new = max(a["orig"], self._step(a["hz"], up=False))
            self._cool_since = None
        elif t < COOL_C:
            now = self._clock()
            if a["hz"] >= a["target"]:
                self._cool_since = None
            elif self._cool_since is None:
                self._cool_since = now
            elif now - self._cool_since >= COOL_S:
                new = min(a["target"], self._step(a["hz"], up=True))
                self._cool_since = now
        else:
            self._cool_since = None
        if new != a["hz"] and self._write(new):
            self.log(f"cpuboost: {t:.1f} C, {self._policy_name} cap {a['hz'] // 1000} -> {new // 1000} MHz")
            a["hz"] = new
            self._save()

    # -- helpers' placement (own uid 1000 only, no root)

    def _helper_pids(self):
        out = []
        try:
            names = os.listdir(self.proc)
        except OSError:
            return out
        for p in names:
            if not p.isdigit():
                continue
            comm = _read(os.path.join(self.proc, p, "comm"))
            if comm in HELPERS and self._owned(p):
                out.append((p, comm))
        return out

    def _owned(self, pid):
        for line in _read(os.path.join(self.proc, str(pid), "status")).splitlines():
            if line.startswith("Uid:"):
                ids = line.split()[1:]
                return bool(ids) and all(i == str(OWNER_UID) for i in ids)
        return False

    def _tids(self, pid):
        try:
            return [int(t) for t in os.listdir(os.path.join(self.proc, str(pid), "task")) if t.isdigit()]
        except OSError:
            return [int(pid)]

    def _place_helpers(self):
        if not self._setaff or not self._getaff:
            return
        helpers = self.helpers()
        threads, changed = self.data["threads"], False
        for pid, comm in self._helper_pids():
            want = helpers[comm]
            rec = threads.get(pid)
            if rec and rec.get("comm") != comm:
                rec = None
            for tid in self._tids(pid):
                try:
                    cur = set(self._getaff(tid))
                    if cur == want:
                        continue
                    if rec is None:
                        rec = {"comm": comm, "orig": sorted(cur), "set": sorted(want)}
                        threads[pid] = rec
                        self._save()   # original before the first change
                    self._setaff(tid, want)
                    changed = True
                except OSError:
                    continue   # thread gone, or not ours
        if changed:
            comp = sorted(helpers["Xwayland"])
            mango = sorted(helpers["mangoapp"])
            self.log(f"cpuboost: Xwayland / gamescope-wl -> cpu{comp[0]}-{comp[-1]}, mangoapp -> cpu{mango[0]}-{mango[-1]}")

    def _unplace_helpers(self):
        threads = self.data["threads"]
        if not threads:
            return
        if self._setaff and self._getaff:
            for pid, rec in list(threads.items()):
                if _read(os.path.join(self.proc, pid, "comm")) != rec.get("comm") or not self._owned(pid):
                    continue   # gone (or the pid now belongs to something else): nothing to undo
                for tid in self._tids(pid):
                    try:
                        if set(self._getaff(tid)) == set(rec["set"]):
                            self._setaff(tid, set(rec["orig"]))
                    except OSError:
                        continue
        self.data["threads"] = {}
        self._save()

    # -- the panel

    def status(self, appid):
        a = self.data["applied"]
        cap = self.cap()
        t = self.temp_c()
        return {
            "mode": self.mode(appid),
            "cur_mhz": _int(_read(os.path.join(self.policy, "scaling_cur_freq"))) // 1000 or None,
            "cap_mhz": cap // 1000 or None,
            "temp_c": round(t) if t is not None else None,
            "profile": self.profile() or None,
            "applied": bool(a) and a.get("appid") == str(appid) and a.get("hz") != a.get("orig") and cap == a.get("hz"),
            "battery_low": self.battery_low(),
            "writable": self.writable(),
        }
