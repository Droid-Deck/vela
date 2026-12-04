#!/bin/sh
set -e
W=${1:-/w}
mkdir -p "$W/spv" "$W/spv_hdr"
for f in "$W/shaders"/*.comp; do
  b=$(basename "$f" .comp)
  glslangValidator -V --target-env vulkan1.1 -o "$W/spv/${b}.raw.spv" "$f"
  spirv-val --target-env vulkan1.1 "$W/spv/${b}.raw.spv"
  spirv-opt -O "$W/spv/${b}.raw.spv" -o "$W/spv/${b}.spv"
  spirv-val --target-env vulkan1.1 "$W/spv/${b}.spv"
  rm -f "$W/spv/${b}.raw.spv"
  echo "VALID ${b}.spv ($(stat -c%s "$W/spv/${b}.spv") B)"
done
python3 "$W/gen_spv_hdr.py" "$W/spv" "$W/spv_hdr"
