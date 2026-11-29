"""Writes py_modules/dxgi_quirks.py: the games whose OptiScaler quirk turns DXGI spoofing off (GameQuirk::DisableDxgiSpoofing).

Why: the fork applies that quirk only when OptiScaler.ini has no Dxgi value (dllmain.cpp: `quirks & DisableDxgiSpoofing &&
!DxgiSpoofing.has_value()`), and sgsr3.ini_values() writes Dxgi=true for every game, so the quirk was dropped (report 9NPQFQ,
Returnal). With this list ini_values() writes Dxgi=false for those exes, the value the quirk itself sets. Not "auto": "auto" also
lets the fork switch spoofing off when no nvngx.dll is found (dllmain.cpp ~2073), and the kit ships none.

The list must come from the Quirks.h the shipped DLL is built from: the base commit named in assets/sgsr3/VERSION.json
"source" (Sloptiscaler <commit>). Patch 0000 (upstream sync) is the only fork patch that changes Quirks.h; while it is not in
the build, the base's header is the shipped one.

  python tools/gen_dxgi_quirks.py                   # header from the fork repo at the VERSION.json base (VELA_OPTI_REPO,
                                                    # default C:/src/ext/vela7/opti, git show <base>:OptiScaler/misc/Quirks.h)
  python tools/gen_dxgi_quirks.py --header <file>   # a header file instead (label it with --base)
tests/test_dxgi_quirks.py fails when the list no longer matches VERSION.json's base or the header.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "py_modules", "dxgi_quirks.py")
VERSION_JSON = os.path.join(ROOT, "assets", "sgsr3", "VERSION.json")
DEFAULT_REPO = "C:/src/ext/fsr4r/REBASE/fork"
FALLBACK_REPOS = ("C:/src/ext/fsr4r/REBASE/fork", "C:/src/ext/vela7/opti")
GAME_CONFIGS_PATH = "OptiScaler/misc/GameConfigs.cpp"
HEADER_PATH = "OptiScaler/misc/Quirks.h"
FLAG = "DisableDxgiSpoofing"


def build_base():
    """(base commit, patches) of the shipped DLL, from VERSION.json."""
    with open(VERSION_JSON, encoding="utf-8") as f:
        v = json.load(f)
    src = v.get("source", "")
    m = re.search(r"OptiScaler upstream ([0-9a-f]{7,40})", src) or re.search(r"Sloptiscaler ([0-9a-f]{7,40})", src)
    if not m:
        raise SystemExit("VERSION.json 'source' names no upstream / Sloptiscaler commit")
    return m.group(1), list(v.get("patches") or [])


def header_at(repo, base):
    """bytes of GameConfigs.cpp (upstream) or Quirks.h (legacy) at <base> in the fork repo, or None."""
    repos = [repo] + [r for r in FALLBACK_REPOS if r != repo]
    for r in repos:
        if not r or not os.path.isdir(r):
            continue
        for path in (GAME_CONFIGS_PATH, HEADER_PATH):
            try:
                return subprocess.run(["git", "-c", "safe.directory=*", "-C", r, "show", f"{base}:{path}"],
                                      capture_output=True, check=True, timeout=60).stdout
            except (OSError, subprocess.SubprocessError):
                continue
    return None


def _strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def _brace_block(text, open_pos):
    """Return (inside_text, end_index) for the '{' at open_pos."""
    i, depth, in_str, esc = open_pos + 1, 1, False, False
    while i < len(text) and depth:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        i += 1
    return text[open_pos + 1:i - 1], i


def _parse_game_configs(text):
    m = re.search(r"\bgameConfigs\s*=\s*\{", text)
    if not m:
        raise ValueError("no gameConfigs = { in GameConfigs.cpp")
    body, _ = _brace_block(text, m.end() - 1)
    entries, exes = 0, set()
    i = 0
    while i < len(body):
        j = body.find("{", i)
        if j < 0:
            break
        block, i = _brace_block(body, j)
        md = re.search(r"\.defaults\s*=\s*\{", block)
        if not md:
            continue
        defs, _ = _brace_block(block, md.end() - 1)
        if not re.search(r"\bDxgiSpoofing\s*=\s*false\b", defs):
            continue
        if re.search(r"\bOnNvidia\s*\([^)]*DxgiSpoofing\s*=\s*false", defs):
            continue
        entries += 1
        me = re.search(r"\.exes\s*=\s*\{", block)
        if me:
            eb, _ = _brace_block(block, me.end() - 1)
            for s in re.findall(r'"([^"]+)"', eb):
                exes.add(s.lower())
        mu = re.search(r"\.ueExes\s*=\s*\{", block)
        if mu:
            ub, _ = _brace_block(block, mu.end() - 1)
            for s in re.findall(r'"([^"]+)"', ub):
                exes.update({f"{s}-win64-shipping.exe".lower(), f"{s}-wingdk-shipping.exe".lower()})
    return entries, exes


def parse(header_bytes):
    """(entries, exes): GameConfigs.cpp entries with DxgiSpoofing=false, or legacy Quirks.h DisableDxgiSpoofing."""
    text = _strip_comments(header_bytes.decode("utf-8", "replace"))
    if "gameConfigs" in text:
        return _parse_game_configs(text)
    start = text.find("quirkTable[]")
    if start < 0:
        raise ValueError("no gameConfigs or quirkTable[] in the source")
    end = text.find("};", start)
    table = text[start:end]
    entries, exes = 0, set()
    for m in re.finditer(r"\bQUIRK_ENTRY(_UE)?\s*\(", table):
        i, depth = m.end(), 1
        while depth and i < len(table):
            depth += {"(": 1, ")": -1}.get(table[i], 0)
            i += 1
        args = [a.strip() for a in table[m.end():i - 1].split(",")]
        if FLAG not in {a.split("::")[-1] for a in args[1:]}:
            continue
        entries += 1
        name = args[0]
        if m.group(1):
            exes.update({f"{name}-win64-shipping.exe".lower(), f"{name}-wingdk-shipping.exe".lower()})
        else:
            exes.add(name.strip('"').lower())
    return entries, exes


def render(base, sha1, entries, exes):
    lines = [
        '"""GENERATED by tools/gen_dxgi_quirks.py, do not edit: the exes whose OptiScaler config turns DXGI spoofing off',
        f"(DxgiSpoofing = false, {GAME_CONFIGS_PATH} at OptiScaler {base}, the base of the shipped DLL).",
        "sgsr3.ini_values() writes Spoofing.Dxgi=false for them, the value the config sets (our Dxgi=true would cancel it);",
        'a profiles.py "ini" still wins (Control keeps true). tests/test_dxgi_quirks.py checks it against VERSION.json."""',
        "import os",
        "",
        f'BASE = "{base}"',
        f'SOURCE_SHA1 = "{sha1}"',
        f"ENTRIES = {entries}",
        "EXES = frozenset({",
    ]
    lines += [f'    "{e}",' for e in sorted(exes)]
    lines += [
        "})",
        "",
        "",
        "def disables_dxgi(exe):",
        '    """True when OptiScaler turns DXGI spoofing off for this game binary (name or path, any case)."""',
        "    return bool(exe) and os.path.basename(str(exe).replace(\"\\\\\", \"/\")).lower() in EXES",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("VELA_OPTI_REPO", DEFAULT_REPO))
    ap.add_argument("--header", help="a Quirks.h file instead of the repo")
    ap.add_argument("--base", help="label for --header (default: the VERSION.json base)")
    a = ap.parse_args()
    base, patches = build_base()
    if "0000" in patches and not a.header:
        raise SystemExit("patch 0000 (upstream sync, changes Quirks.h) is in the DLL build: pass the patched header with --header")
    if a.header:
        with open(a.header, "rb") as f:
            data = f.read()
        base = a.base or base
    else:
        data = header_at(a.repo, base)
        if data is None:
            raise SystemExit(f"no {HEADER_PATH} at {base} in {a.repo}")
    entries, exes = parse(data)
    if not entries:
        raise SystemExit("no DisableDxgiSpoofing entries parsed")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(base, hashlib.sha1(data).hexdigest(), entries, exes))
    print(f"{OUT}: {entries} entries, {len(exes)} exes, base {base}")


if __name__ == "__main__":
    sys.exit(main())
