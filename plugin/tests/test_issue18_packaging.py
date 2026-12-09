"""Issue #18 packaging regression test: build_zip must require and pack assets/staticfsr/dxgi.dll."""
import json
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import build_zip


def _make_fake_plugin(root: str, include_staticfsr: bool) -> None:
    os.makedirs(os.path.join(root, "dist"), exist_ok=True)
    os.makedirs(os.path.join(root, "src"), exist_ok=True)
    os.makedirs(os.path.join(root, "py_modules"), exist_ok=True)
    with open(os.path.join(root, "package.json"), "w", encoding="utf-8") as f:
        json.dump({"version": "0.23.2"}, f)
    with open(os.path.join(root, "src", "strings.ts"), "w", encoding="utf-8") as f:
        f.write('export const VERSION = "0.23.2";\n')
    for fn in ("plugin.json", "main.py", "LICENSE", os.path.join("dist", "index.js"), os.path.join("py_modules", "m.py")):
        with open(os.path.join(root, fn), "w", encoding="utf-8") as f:
            f.write("x")
    for rel in build_zip.ASSETS + [a for a in build_zip.NPU_ASSETS if a.endswith(".json")]:
        if rel == "assets/staticfsr/dxgi.dll" and not include_staticfsr:
            continue
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"MZ" if rel.endswith(".dll") else b"ok")


def test_build_zip_requires_and_packs_staticfsr():
    assert "assets/staticfsr/dxgi.dll" in build_zip.ASSETS

    orig_here = build_zip.HERE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_plugin(tmp, include_staticfsr=False)
            build_zip.HERE = tmp
            try:
                build_zip.main(["--no-npu"])
                raise AssertionError("Expected SystemExit when assets/staticfsr/dxgi.dll is missing")
            except SystemExit as exc:
                assert "assets/staticfsr/dxgi.dll" in str(exc), str(exc)

            shutil.rmtree(tmp)
            _make_fake_plugin(tmp, include_staticfsr=True)
            build_zip.HERE = tmp
            build_zip.main(["--no-npu"])
            out_zip = os.path.join(tmp, "out", "upscale-nonpu.zip")
            assert os.path.isfile(out_zip)
            with zipfile.ZipFile(out_zip) as zf:
                assert "upscale/assets/staticfsr/dxgi.dll" in zf.namelist()
    finally:
        build_zip.HERE = orig_here


if __name__ == "__main__":
    test_build_zip_requires_and_packs_staticfsr()
    print("PASS test_issue18_packaging")
