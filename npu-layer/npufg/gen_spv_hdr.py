import pathlib

out_dir = pathlib.Path(r"C:\src\ext\fsr4r\MLFI_FG\layer")
out_dir.mkdir(parents=True, exist_ok=True)
src_dir = pathlib.Path(r"C:\src\ext\fsr4r\MLFI_FG\shaders")
for name in ("pack_mlfi_s1", "pack_mlfi_qrgb", "decode_mlfi_s1", "decode_mlfi_s3", "warp_mlfi", "warp_mlfi_hdr", "warp_mlfi_10bit", "fg10_mv", "bridge_gamemv"):
    data = (src_dir / f"{name}.spv").read_bytes()
    words = [f"0x{int.from_bytes(data[i:i+4], 'little'):08x}" for i in range(0, len(data), 4)]
    lines = [", ".join(words[i:i+8]) for i in range(0, len(words), 8)]
    hdr = f"#pragma once\nstatic const unsigned int {name}_spv[] = {{\n  " + ",\n  ".join(lines) + "\n};\n"
    (out_dir / f"{name}_spv.h").write_text(hdr, encoding="utf-8", newline="\n")
    print(f"Wrote {name}_spv.h ({len(words)} words)")
