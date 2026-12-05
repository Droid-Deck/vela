"""Regression test for Sgsr3.kits_sync_paths() after upscale -> Vela settings dir migration."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_modules"))
import sgsr3  # noqa: E402


def test_kits_sync_paths():
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "home")
        assets = os.path.join(tmp, "assets")
        settings_root = os.path.join(tmp, "settings")
        old_settings = os.path.join(settings_root, "upscale")
        new_settings = os.path.join(settings_root, "Vela")
        kit_root = os.path.join(new_settings, "kits", "1178830")
        files_dir = os.path.join(kit_root, "files")
        os.makedirs(files_dir, exist_ok=True)
        os.makedirs(assets, exist_ok=True)
        os.makedirs(home, exist_ok=True)

        old_layer = os.path.join(old_settings, "kits", "1178830", "files")
        old_npu_log = os.path.join(old_settings, "npu", "layer-1178830.log")
        launch_path = os.path.join(kit_root, "launch.json")
        with open(launch_path, "w", encoding="utf-8") as f:
            json.dump({
                "on": True,
                "appid": "1178830",
                "mode": "launcher",
                "game_dir": "/games/bmi",
                "layer": old_layer,
                "work_dir": "/games/.vela-1178830",
                "files": ["OptiScaler.ini", "dxgi.dll"],
                "options": f"VELA_NPU=1 VELA_NPU_LOG_FILE={old_npu_log} %command%",
            }, f)

        ini_path = os.path.join(files_dir, "OptiScaler.ini")
        old_wine_log = sgsr3.wine_path(os.path.join(old_settings, "kits", "1178830", "OptiScaler.log"))
        with open(ini_path, "w", encoding="utf-8") as f:
            f.write(f"[Log]\nLogFileName={old_wine_log}\n[Spoofing]\nDxgi=true\n")

        s3 = sgsr3.Sgsr3(assets, home, new_settings, log=lambda *_: None)
        fixed = s3.kits_sync_paths()
        assert fixed == ["1178830"], fixed

        k = json.load(open(launch_path, encoding="utf-8"))
        assert k["layer"] == files_dir, k["layer"]
        want_npu_log = os.path.join(new_settings, "npu", "layer-1178830.log")
        assert f"VELA_NPU_LOG_FILE={want_npu_log}" in k["options"], k["options"]

        ini_txt = open(ini_path, encoding="utf-8").read()
        want_wine_log = sgsr3.wine_path(os.path.join(kit_root, "OptiScaler.log"))
        assert f"LogFileName={want_wine_log}" in ini_txt, ini_txt

        # Second call is a no-op
        assert s3.kits_sync_paths() == []


if __name__ == "__main__":
    test_kits_sync_paths()
    print("test_kits_sync_paths: PASS")
