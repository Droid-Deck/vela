#!/usr/bin/env python3
"""Generate embedded C++ SPIR-V headers (*_spv.h) from compiled .spv files."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SPV_DIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "spv")
OUT_DIR = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else (HERE / "spv_hdr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPECS = [
    ("pack_s2d4",             "kPackS2d4Spv"),
    ("pack_s2d4_fast",        "kPackS2d4FastSpv"),
    ("pack_rgb8",             "pack_rgb8_spv"),
    ("unpack_rgb8",           "unpack_rgb8_spv"),
    ("unpack_rgba8",          "unpack_rgba8_spv"),
    ("unpack_d2s2",           "unpack_d2s2_spv"),
    ("unpack_d2s3",           "unpack_d2s3_spv"),
    ("pyr_luma0",             "kPyrLuma0Spv"),
    ("pyr_down",              "kPyrDownSpv"),
    ("flow_coarse",           "kFlowCoarseSpv"),
    ("flow_cand",             "kFlowCandSpv"),
    ("flow_lk_iter",          "kFlowLkIterSpv"),
    ("flow_med",              "kFlowMedSpv"),
    ("unpack_temporal_d2s2",  "kUnpackTemporalD2s2Spv"),
    ("unpack_temporal_d2s3",  "kUnpackTemporalD2s3Spv"),
    ("temporal_resolve",      "kTemporalResolveSpv"),
    ("post_aa",               "kPostAaSpv"),
]

for name, sym in SPECS:
    spv_path = SPV_DIR / f"{name}.spv"
    if not spv_path.exists():
        raise FileNotFoundError(f"Missing compiled SPIR-V: {spv_path}")
    data = spv_path.read_bytes()
    assert len(data) % 4 == 0, f"{spv_path} not 4-byte aligned"
    words = [f"0x{int.from_bytes(data[i:i+4], 'little'):08x}u" for i in range(0, len(data), 4)]
    lines = [", ".join(words[i:i+8]) for i in range(0, len(words), 8)]
    hdr = (
        f"/* Auto-generated from shaders/{name}.comp */\n"
        f"#pragma once\n"
        f"#include <stdint.h>\n"
        f"static const uint32_t {sym}[] = {{\n  "
        + ",\n  ".join(lines)
        + "\n};\n"
    )
    (OUT_DIR / f"{name}_spv.h").write_text(hdr, encoding="utf-8", newline="\n")
    print(f"Wrote {name}_spv.h ({sym}: {len(words)} words, {len(data)} bytes)")
