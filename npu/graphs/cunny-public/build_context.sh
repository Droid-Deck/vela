#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-only
set -euo pipefail
: "${QAIRT_SDK_ROOT:?Set QAIRT_SDK_ROOT to your locally obtained QAIRT 2.48.0.260626 SDK.}"
if [[ $(uname -sm) != "Linux x86_64" || $# != 3 ]]; then
  echo "Usage (Linux x86-64): $0 <public weights.pickle> <360|540|720> <new or empty output directory>" >&2
  exit 2
fi

here=$(cd "$(dirname "$0")" && pwd)
sdk=$(cd "$QAIRT_SDK_ROOT" && pwd)
valid_license=ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b
[[ $(sha256sum "$sdk/LICENSE.pdf" | cut -d' ' -f1) == "$valid_license" ]] || {
  echo "Expected QAIRT 2.48.0.260626 with its original license." >&2
  exit 2
}
pinned_version=$(sed -n 's/.*QNN_SDK_BUILD_ID.*"\([^"]*\)".*/\1/p' "$sdk/include/QNN/QnnSdkBuildId.h")
[[ $pinned_version == *2.48.0.260626120635* ]] || {
  echo "Wrong QAIRT SDK build: $pinned_version" >&2
  exit 2
}
bins="$sdk/bin/x86_64-linux-clang"
libs="$sdk/lib/x86_64-linux-clang"
export PYTHONPATH="$sdk/lib/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LC_ALL=C
height=$2
case "$height" in
  360) width=640 ;;
  540) width=960 ;;
  720) width=1280 ;;
  *) echo "Unsupported input height: $height" >&2; exit 2 ;;
esac
name="cunny_m2x_${height}_d2s2"
mkdir -p "$3"
out=$(cd "$3" && pwd)
[[ -z $(ls -A "$out") ]] || { echo 'Output directory must be empty.' >&2; exit 2; }
weights=$(realpath "$1")
work=$(mktemp -d "${TMPDIR:-/tmp}/cunny-htp.XXXXXX")
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT

cd "$work"
python3 "$here/export.py" --weights "$weights" --height "$height" --out "$work"
"$bins/qairt-converter" -i "$name.onnx" --output_path float.dlc \
  --source_model_input_layout rgb NHWC \
  --quantization_overrides io-encodings.json
"$bins/qairt-quantizer" --input_dlc float.dlc --output_dlc quantized.dlc \
  --input_list calibration.txt --weights_bitwidth 8 --act_bitwidth 8 \
  --bias_bitwidth 32 --use_per_channel_quantization

python3 - "$libs" "$work" <<'PY'
import json
from pathlib import Path
import sys
libs, work = map(Path, sys.argv[1:])
htp = {
    # The converter gives the single DLC graph the basename of float.dlc.
    "graphs": [{"graph_names": ["float"], "O": 3, "vtcm_mb": 8}],
    "devices": [{"soc_id": 69, "dsp_arch": "v79"}],
}
(work / "htp.json").write_text(json.dumps(htp))
config = {"backend_extensions": {
    "shared_library_path": str(libs / "libQnnHtpNetRunExtensions.so"),
    "config_file_path": str(work / "htp.json"),
}}
(work / "backend.json").write_text(json.dumps(config))
PY
"$bins/qnn-context-binary-generator" --backend "$libs/libQnnHtp.so" \
  --dlc_path quantized.dlc --binary_file "$name" --output_dir "$work" --config_file backend.json
c++ -std=c++17 -O2 -I"$sdk/include/QNN" "$here/check_context.cpp" -ldl -o check_context
./check_context "$name.bin" "$width" "$height"
install -m 0644 "$name.bin" "$out/$name.bin"
(
  cd "$out"
  sha256sum "$name.bin" > SHA256SUMS
)
printf 'Built and checked %s (v79, %sx%s -> %sx%s).\n' "$name" "$width" "$height" "$((2*width))" "$((2*height))"
