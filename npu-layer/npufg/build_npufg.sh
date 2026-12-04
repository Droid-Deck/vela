#!/bin/sh
set -e
P=aarch64-linux-gnu-
CL=/w/PUB/r0101/npu/src
LD=/w/PUB/r0101/npu-layer/npufg
OUT=$LD/bin
mkdir -p "$OUT"
W="-O2 -g -Wall -Wno-unused-result -Wno-misleading-indentation"
${P}gcc $W -fPIC -fvisibility=hidden -I"$CL" -c "$CL/fsr4npu.c" -o "$OUT/fsr4npu_pic.o"
${P}g++ $W -std=c++17 -fPIC -fvisibility=hidden -shared \
  -I"$LD" -I"$LD/spv_hdr" -I"$CL" \
  "$LD/vela_mlfifg_layer.cpp" "$OUT/fsr4npu_pic.o" \
  -o "$OUT/libVkLayer_VELA_npufg.so" \
  -static-libstdc++ -static-libgcc -Wl,--no-undefined \
  -Wl,--version-script="$LD/vela_npufg.map" -Wl,-z,now -lpthread
${P}strip --strip-unneeded "$OUT/libVkLayer_VELA_npufg.so"
echo "=== NEEDED ==="
${P}readelf -d "$OUT/libVkLayer_VELA_npufg.so" | grep NEEDED
echo "=== EXPORTS ==="
${P}nm -D --defined-only "$OUT/libVkLayer_VELA_npufg.so" | grep -E " T "
echo "=== MAX GLIBC ==="
${P}objdump -T "$OUT/libVkLayer_VELA_npufg.so" | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -1
echo "=== READELF -V ==="
${P}readelf -V "$OUT/libVkLayer_VELA_npufg.so" | grep -E "Version needs|Name: GLIBC"
echo "=== SIZE & MD5 ==="
ls -la "$OUT/libVkLayer_VELA_npufg.so"
md5sum "$OUT/libVkLayer_VELA_npufg.so"
