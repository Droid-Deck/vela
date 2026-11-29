import pathlib

out_dir = pathlib.Path(r"C:\src\ext\fsr4r\NPU_SR\layer")
out_dir.mkdir(parents=True, exist_ok=True)
for name in ("pack_rgb8", "unpack_rgb8"):
    data = (pathlib.Path(r"C:\src\ext\fsr4r\NPU_SR") / f"{name}.spv").read_bytes()
    words = [f"0x{int.from_bytes(data[i:i+4], 'little'):08x}" for i in range(0, len(data), 4)]
    lines = [", ".join(words[i:i+8]) for i in range(0, len(words), 8)]
    hdr = f"#pragma once\nstatic const unsigned int {name}_spv[] = {{\n  " + ",\n  ".join(lines) + "\n};\n"
    (out_dir / f"{name}_spv.h").write_text(hdr, encoding="utf-8", newline="\n")
    print(f"Wrote {name}_spv.h ({len(words)} words)")
