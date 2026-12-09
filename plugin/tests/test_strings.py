"""Panel strings & 11-language i18n checks (src/i18n/*.json, src/strings.ts, py_modules/settings.py).
- en.json has zero Cyrillic/CJK, zero empty strings, and passes all canonical English contract checks;
- all 10 translated locale JSONs load cleanly, have 100% exact key parity with en.json, 100% exact {placeholder}
  parity, and zero empty strings;
- every key used via t("...") in src/index.tsx, src/strings.ts, src/status.ts exists in en.json;
- every hint id / updater error / fallback reason the backend can send has a text;
- no Cyrillic reaches index.tsx, status.ts, or non-docstring string constants in main.py / py_modules/*.py;
- py_modules/settings.py persists language preference ("auto" + 11 codes) and rejects unknown codes.
Run: python -I tests/test_strings.py"""
import ast
import glob
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SRC = os.path.join(ROOT, "src")
I18N_DIR = os.path.join(SRC, "i18n")
sys.path.insert(0, os.path.join(ROOT, "py_modules"))
import advisor  # noqa: E402
import device  # noqa: E402
import ui_settings as settings  # noqa: E402
import sgsr3  # noqa: E402

CYR = re.compile("[\u0400-\u04ff]")
CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
PH = re.compile(r"\{(\w+)\}")
read = lambda *p: open(os.path.join(*p), encoding="utf-8").read()

EXPECTED_LOCALES = ["de", "en", "es", "fr", "ja", "ko", "pt-BR", "ru", "uk", "zh-CN", "zh-TW"]
EXPECTED_FILES = sorted(f"{code}.json" for code in EXPECTED_LOCALES)

# ---- 11 locale files
found_files = sorted(os.listdir(I18N_DIR))
assert found_files == EXPECTED_FILES, (found_files, EXPECTED_FILES)
assert not os.path.exists(os.path.join(HERE, "fixtures", "ru_rc3_snapshot.json"))

en = json.load(open(os.path.join(I18N_DIR, "en.json"), encoding="utf-8"))
en_keys = set(en.keys())
for k, v in en.items():
    assert isinstance(v, str) and v.strip(), ("empty en.json value", k)
    assert not CYR.search(v), ("Cyrillic in en.json", k)
    assert not CJK.search(v), ("CJK in en.json", k)

# ---- verify all 10 translated locale files for 100% key parity, {placeholder} parity, and non-empty values
for code in EXPECTED_LOCALES:
    if code == "en":
        continue
    data = json.load(open(os.path.join(I18N_DIR, f"{code}.json"), encoding="utf-8"))
    keys = set(data.keys())
    missing = en_keys - keys
    extra = keys - en_keys
    assert not missing and not extra, (code, {"missing": sorted(missing), "extra": sorted(extra)})
    for k, v in data.items():
        assert isinstance(v, str) and v.strip(), (code, "empty value", k)
        en_ph = sorted(PH.findall(en[k]))
        loc_ph = sorted(PH.findall(v))
        assert en_ph == loc_ph, (code, k, en_ph, loc_ph)

ts, tsx, sts = read(SRC, "strings.ts"), read(SRC, "index.tsx"), read(SRC, "status.ts")
code = tsx + ts + sts
assert 'import en from "./i18n/en.json";' in ts and "export type Key = keyof typeof en;" in ts
for loc in EXPECTED_LOCALES:
    assert f"./i18n/{loc}.json" in ts, f"missing import for {loc}.json in strings.ts"
assert "detectSteamLocale" in ts and "setLangPref" in ts and "getActiveLang" in ts and "LANG_OPTIONS" in ts

used = set(re.findall(r'\bt\("([\w.]+)"', code))
assert used and used <= en_keys, used - en_keys
for fam, ids in {
    "model.note": ["fsr4", "fsr4fast", "anf", "fsr3", "dittosr", "sgsr2", "off"],
    "model.tag": ["fsr4", "fsr4fast", "anf", "fsr3", "dittosr", "sgsr2", "off"],
    "model.why": ["chip_no_fsr4"],
    "pic": ["auto", "sharp", "fps", "auto.note", "sharp.note", "fps.note"],
    "speed": ["fsr4", "sgsr2", "static"],
    "rp.reason": ["crash", "fsr", "image", "slow", "other"],
    "fb.why": list(sgsr3.FSR4_WHY),
    "reason": ["anticheat", "not_installed", "non_steam", "opengl", "vulkan_native", "no_inputs", "no_exe", "godot", "start_once", "launcher", "x86"],
    "hint": ["restart_window", "dx12_choice", "npu_missing_layer", "npu_install", "npu_update_up", "npu_update_sizes", "npu_qnn",
             "npu_service", "npu_failed", "npu_unknown", "npu_no_cdsp", "npu_selfcheck_off",
             "vulkan_try_dx12", "vulkan_no_dlss_dx12", "game_res", "chip_v79", "chip_other", "chip_unknown"],
    "npu_reason": ["nolayer", "nodaemon", "no_cdsp", "selfcheck_failed", "size", "busy", "timeout", "other"],
    "npu_extra.sr.sharp": ["0", "1", "2", "3"],
    "npu_extra.fg": ["multAuto", "multAutoNote", "mult2", "mult3", "mult4", "ultra", "ultraNote", "quality", "qualityNote", "fast", "fastNote"],
    "adv": list(advisor.VALID_IDS),
    "adv.act": ["fg_fast", "fsr4fast", "cunny", "grid_648", "grid_720", "grid_auto", "fg_on"],
    "warn": ["vkd3d_fl12_2_a740", "manual_latency_1", "armada_game_tweaks", "llvmpipe_env", "llvmpipe_gpu", "adapter_index"],
    "npu_upd": ["doneGpuFallback", "rolledBack", "tryAgain", "errNet", "errHash", "errSpace", "errDsp", "errBusy", "errService", "errCheck", "switchUser"],
    "npu_upd.stage": ["downloading", "verifying", "dsp", "installing", "starting", "checking", "rolling_back"],
    "sys": ["npuPower", "npuPowerAuto", "npuPowerEco", "npuPowerPerf", "autoEcoBat", "autoEcoBatDesc", "pauseAll", "pauseAllDesc", "resetGame", "resetGameConfirm", "resetGameDone", "npuGpuFallback", "npuSelfcheckNote", "outdatedOs", "outdatedOsNoMesa"],
    "fsr4": ["lowLat", "lowLatDesc"],
}.items():
    for i in ids:
        assert f"{fam}.{i}" in en, f"{fam}.{i}"

# every hint id the backend can send has a text
for i in re.findall(r'\{"id": "(\w+)"', read(ROOT, "py_modules", "presets.py")):
    assert f"hint.{i}" in en, i

# PL2 (owner rule): the word "speed" is never shown; the ids speed.* stay
assert not [k for k, v in en.items() if "speed" in v.lower()], [k for k, v in en.items() if "speed" in v.lower()]
assert en["rp.button"] == "Report a problem" and en["off_title"] == "Off" and en["hint.chip_unknown"] == "unknown chip"

# every reason py_modules/updater.py can give the panel has a text
upd_src = read(ROOT, "py_modules", "updater.py")
codes = set(re.findall(r'UpdateError\("(\w+)', upd_src)) | {"network", "github"}
assert codes >= {"bad_answer", "no_zip", "no_checksum", "hash_mismatch", "bad_zip", "not_newer"}, codes
for c in codes | {"no_decky", "other"}:
    assert f"up.err.{c}" in en, c

# ---- the menu hint: panel text = backend fallback
for inputs, key, p in ((["FSR 2", "DLSS"], "menu.fsr_dlss", {"fsr": "FSR 2"}), (["FSR 3"], "menu.fsr", {"fsr": "FSR 3"}),
                       (["DLSS", "XeSS"], "menu.dlss_xess", {}), (["DLSS"], "menu.dlss", {}), (["XeSS"], "menu.xess", {}),
                       ([], "menu.any", {})):
    assert re.sub(r"\{(\w+)\}", lambda m: p[m.group(1)], en[key]) == sgsr3.menu_hint({"inputs": inputs}), key

# ---- the chip note (sent as the hint id of chip_no_npu, logged, in game_state["device"]) = the panel's English text
v79 = device.policy({"soc": "SM8750"}, ())
assert v79["note"] == en["hint.chip_v79"], v79["note"]
other = device.policy({"soc": "X", "machine": "Foo"}, ())
assert other["note"] == en["hint.chip_other"].replace("{chip}", "Foo"), other["note"]
for pol in (v79, other, device.policy({}, ())):
    assert not any(CYR.search(s) for s in pol["unavailable"] + [pol["note"]]), pol

# ---- no Cyrillic or CJK in index.tsx, status.ts, or backend Python string constants
for name, s in (("index.tsx", tsx), ("status.ts", sts)):
    bad = [l for l in s.splitlines() if CYR.search(l) or CJK.search(l)]
    assert not bad, (name, bad[:3])
for p in [os.path.join(ROOT, "main.py")] + sorted(glob.glob(os.path.join(ROOT, "py_modules", "*.py"))):
    tree = ast.parse(read(p))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            assert not CYR.search(n.value) and not CJK.search(n.value), (os.path.basename(p), n.lineno, n.value[:60])

# ---- settings.py lang & v0.22 settings persistence
assert set(settings.VALID_LANGS) == set(["auto"] + EXPECTED_LOCALES), settings.VALID_LANGS
with tempfile.TemporaryDirectory() as tmp:
    st = settings.Settings(tmp, log=lambda *_: None)
    assert st.get_lang() == "auto" and st.get_all()["lang"] == "auto"
    assert st.get_npu_power_mode() == "auto" and st.get_auto_eco_battery() is True and st.get_paused_all() is False
    for loc in EXPECTED_LOCALES + ["auto"]:
        assert st.set_lang(loc) == loc
        assert settings.Settings(tmp, log=lambda *_: None).get_lang() == loc
    try:
        st.set_lang("klingon")
        raise AssertionError("expected ValueError for unsupported language")
    except ValueError:
        pass

DEV_DIR = "fsr4" + "bench"  # a developer-only folder name; it must never reach the panel
assert DEV_DIR not in ts and DEV_DIR not in json.dumps(en) and "install-vela-npu.sh | sudo sh" in ts
print("test_strings OK:", len(en), "texts x", len(EXPECTED_LOCALES), "locales, 100% key & placeholder parity, settings persistence OK")
