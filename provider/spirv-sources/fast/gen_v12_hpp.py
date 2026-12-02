#!/usr/bin/env python3
"""Generate overlay/ov/vela-v12-spv.hpp from compiled & spirv-opt -O verified Sprint 2 SPIR-V modules."""
import struct, pathlib

FAST = pathlib.Path(r"C:\src\ext\fsr4r\PUB\r0101\provider\spirv-sources\fast")
OUT  = pathlib.Path(r"C:\src\ext\fsr4r\PUB\r0101\provider\overlay\ov\vela-v12-spv.hpp")

def fnv1a64(b: bytes) -> int:
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b3) & 0xffffffffffffffff
    return h

MODS = [
    ("kV14Q1mkbV3P", "q1mkb_v3_p.spv"),
    ("kV14Q1mkbV3U", "q1mkb_v3_u.spv"),
    ("kV14PlV3P",    "pl_v3_p.spv"),
    ("kV14PlV3U",    "pl_v3_u.spv"),
    ("kV14K2luV4P",  "k2lu_v4_p.spv"),
    ("kV14K2luV4U",  "k2lu_v4_u.spv"),
    ("kV14U15cV3",   "u15c_v3.spv"),
    ("kV13U15cV2",   "u15c_v2.spv"),
]

lines = [
    "#pragma once",
    "#include <cstdint>",
    "// Vela Sprint 2 optimized FSR 4.1.1 shaders (glslang 15.1 + spirv-opt -O + spirv-val Vulkan 1.3 verified).",
]

for sym, fname in MODS:
    b = (FAST / fname).read_bytes()
    assert len(b) % 4 == 0 and b[:4] == b'\x03\x02\x23\x07', f"Invalid SPIR-V: {fname}"
    h = fnv1a64(b)
    words = struct.unpack(f"<{len(b)//4}I", b)
    lines.append(f"// {fname}: {len(b)} B ({len(words)} words) FNV-1a64 = 0x{h:016x}")
    lines.append(f"inline constexpr std::uint64_t {sym}Fnv = 0x{h:016x}ull;")
    lines.append(f"inline constexpr std::uint32_t {sym}[] = {{")
    for i in range(0, len(words), 16):
        chunk = ",".join(f"0x{w:08x}u" for w in words[i:i+16])
        comma = "," if i + 16 < len(words) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    print(f"{sym:14s} <- {fname:16s} {len(b):7d} B  FNV=0x{h:016x}")

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(f"Wrote {OUT} ({OUT.stat().st_size} B)")
