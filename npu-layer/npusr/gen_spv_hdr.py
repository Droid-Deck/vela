import pathlib

root = pathlib.Path(r"C:\src\ext\fsr4r\NPU_SR")
out_dir = root / "layer"
out_dir.mkdir(parents=True, exist_ok=True)

SPECS = [
    ("pack_s2d4",          "kPackS2d4Spv"),
    ("pack_rgb8",          "pack_rgb8_spv"),
    ("unpack_rgb8",        "unpack_rgb8_spv"),
    ("unpack_rgba8",       "unpack_rgba8_spv"),
    ("unpack_d2s2",        "unpack_d2s2_spv"),
    ("unpack_d2s3",        "unpack_d2s3_spv"),
    ("pack_tnpusr_flow",   "kPackTnpusrFlowSpv"),
    ("decode_tnpusr_flow", "kDecodeTnpusrFlowSpv"),
    ("temporal_resolve",   "kTemporalResolveSpv"),
]

for name, sym in SPECS:
    spv_path = root / f"{name}.spv"
    if not spv_path.exists():
        continue
    data = spv_path.read_bytes()
    assert len(data) % 4 == 0, f"{spv_path} not 4-byte aligned"
    words = [f"0x{int.from_bytes(data[i:i+4], 'little'):08x}u" for i in range(0, len(data), 4)]
    lines = [", ".join(words[i:i+8]) for i in range(0, len(words), 8)]
    hdr = (
        f"/* Auto-generated from {name}.comp */\n"
        f"#pragma once\n"
        f"#include <stdint.h>\n"
        f"static const uint32_t {sym}[] = {{\n  "
        + ",\n  ".join(lines)
        + "\n};\n"
    )
    (out_dir / f"{name}_spv.h").write_text(hdr, encoding="utf-8", newline="\n")
    print(f"Wrote {name}_spv.h ({sym}: {len(words)} words, {len(data)} bytes)")
