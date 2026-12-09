#!/bin/sh
# Builds the rootless Vela NPU user bundle, package 38: vela-npu-user-38.tar.zst (Vela v0.24.0).
# Extracts atomically into ~/.local/share/vela/npu/ for rootless Armada Store (armadaOS PR #1035+).
# Excludes OS-provided cdsprpcd, libcdsprpc.so*, libcdsp_default_listener.so*, fastrpc_shell_unsigned_3, libc++.so.1, libc++abi.so.1.
# Reproducible: fixed SOURCE_DATE_EPOCH, owner=0/group=0, sorted tar, single-threaded zstd -19.
set -e
umask 022
export LC_ALL=C
VER=38
EPOCH=1761955200   # 2025-11-01 00:00 UTC
export SOURCE_DATE_EPOCH=$EPOCH
dnf -y -q install tar zstd patchelf binutils >/dev/null 2>&1 || true
echo "tools: $(patchelf --version) / $(tar --version | head -1) / $(zstd --version | head -1) / $(readelf --version | head -1)"

FR=${FASTRPC_STAGE:?}; FSRC=${FASTRPC_SRC:?}; FCOMMIT=${FASTRPC_COMMIT_FILE:?}; NB=${NPUD_BIN:?}; G=${GRAPHS:?}
OUT=${OUT:?}; XBAD=${EXTRA_BAD_PATHS:-}
QAIRT_VER=2.47.0.260601
Q=${QAIRT:?}

QNN_HOST_FILES="9e1a73ed4f3e7cf3ef3199a23dfb3885b12a64edea30e607b0687b25b28e94f7 lib/libQnnHtp.so lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so
71253e59ef34bc1b41bd7a54c0a1bd780e65aa47f4e2d542305106eb02af6e32 lib/libQnnHtpV73Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV73Stub.so
1dcc4e535f94b7d921d5c294eafc06bc0c87968077e5ee36bb14538820ef6990 lib/libQnnSystem.so lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so
6b83dc2f78f809f469aee92d4d12473dd69db6095602f37061906e9081cc915f lib/libQnnHtpV75Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV75Stub.so
e8b7712f1df3e05e08b61f1d9ebde5b966cca0f598c55fd96c85d6bf37c41dcc lib/libQnnHtpV79Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV79Stub.so
8e8f8301ec2afaac62b9c607ac35cd92a62a82abf0c23aa3ccd519419ec60d7a lib/libQnnHtpV81Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV81Stub.so"

QNN_ADSP_FILES="b5084469a693b05e372eedf8861e29e92c6e012c1cf543144c894f6141a5348f adsp/libQnnHtpV73Skel.so lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so
472a7e75763a83dca3463b14f543f54bb4cd5b392a615343375ea1738159cafc adsp/libQairtHtpV73Skel.so lib/hexagon-v73/unsigned/libQairtHtpV73Skel.so
9be81519a066a7beee544d1c1a5fe7947df04b53e087fd8e55160b846db0c614 adsp/libQnnHtpV73.so lib/hexagon-v73/unsigned/libQnnHtpV73.so
607be3d7ec64df053f019438ad6eea59dd3eea5d5f985001709d52d5663479ba adsp/libQnnHtpV75Skel.so lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so
1229177eb5bc53220ddb5c77bb25e4025209e4c8ea0a46712aedd92e4f4e705e adsp/libQairtHtpV75Skel.so lib/hexagon-v75/unsigned/libQairtHtpV75Skel.so
14efadf5fdbac6116767d797394cb60454d252748895b284e24d2540b0560449 adsp/libQnnHtpV75.so lib/hexagon-v75/unsigned/libQnnHtpV75.so
dd8987c17928e53877e51ce5739c550d3e74393bd5b1b5ccf311326eddb08612 adsp/libQnnHtpV79Skel.so lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so
bea936b4ab0d5d8a3d172a634cbeaba38ab6b59c103c23b4580191f95717707c adsp/libQairtHtpV79Skel.so lib/hexagon-v79/unsigned/libQairtHtpV79Skel.so
998a3f868c906db88969b11a328ef9adefa4269017f5216b33780574f06d2e0c adsp/libQnnHtpV79.so lib/hexagon-v79/unsigned/libQnnHtpV79.so
0b4fa7419e7265ae33d5e57f214d49cd11abbf7302149bb7ff78d9b602903899 adsp/libQnnHtpV81Skel.so lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so
279a84ce80f1b9c3680f7f027b173978307ab2a54dc5f225735491829bd28a60 adsp/libQairtHtpV81Skel.so lib/hexagon-v81/unsigned/libQairtHtpV81Skel.so
0262f2b7309fdf358dcb2b823efe549c0cb68db1b88579011a12f5d7c4b779b9 adsp/libQnnHtpV81.so lib/hexagon-v81/unsigned/libQnnHtpV81.so"

QNN_NAMES="libQnnHtp.so libQnnHtpV73Stub.so libQnnSystem.so libQnnHtpV73Skel.so libQairtHtpV73Skel.so libQnnHtpV73.so libQnnHtpV79Stub.so libQnnHtpV79Skel.so libQairtHtpV79Skel.so libQnnHtpV79.so libQnnHtpV75Stub.so libQnnHtpV75Skel.so libQairtHtpV75Skel.so libQnnHtpV75.so libQnnHtpV81Stub.so libQnnHtpV81Skel.so libQairtHtpV81Skel.so libQnnHtpV81.so"

G79=${GRAPHS_V79:?}; G81=${GRAPHS_V81:-}; GLOW=${GRAPHS_LOW:?}; GANF=${GRAPHS_ANF:?}
GSR=${GRAPHS_SR:?}; GFG=${GRAPHS_FG:?}

T=$(mktemp -d /tmp/velauser.XXXXXX); chmod 0755 "$T"
trap 'rm -rf "$T"' EXIT

mkdir -p "$T/bin" "$T/lib" "$T/adsp" "$T/graphs/low4" "$T/graphs/v79" "$T/licenses"
[ -n "$G81" ] && mkdir -p "$T/graphs/v81"

# Binaries
install -m 0755 "$NB/fsr4npud.stripped" "$T/bin/fsr4npud"
install -m 0755 "$NB/fsr4npu-check" "$T/bin/fsr4npu-check"
patchelf --force-rpath --set-rpath '$ORIGIN/../lib' "$T/bin/fsr4npud"

# FastRPC client & listener libraries (libcdsprpc.so*, libcdsp_default_listener.so*, cdsprpcd) are OS-provided
# in Armada's fastrpc RPM (built with libyaml for /usr/share/hexagon-dsp/conf.d/armada.yaml); do NOT shadow them!

# QNN host libraries + 12 HTP skels (verified unmodified by SHA256)
echo "$QNN_HOST_FILES" | while read -r sha dst src; do
  install -m 0755 "$Q/$src" "$T/$dst"
  echo "$sha  $T/$dst" | sha256sum -c --status || { echo "QNN SHA256 MISMATCH $src"; exit 1; }
  echo "qnn sha256 ok $dst"
done
echo "$QNN_ADSP_FILES" | while read -r sha dst src; do
  install -m 0644 "$Q/$src" "$T/$dst"
  echo "$sha  $T/$dst" | sha256sum -c --status || { echo "QNN SHA256 MISMATCH $src"; exit 1; }
  echo "qnn sha256 ok $dst"
done

# Graphs across v73, low4, v79, v81 + ANF (v73)
GRAPH_LIST="nf4_k1h nf4_k1h_360 nf4_k1h_450 nf4up_k1h nf4up_k1h_450 nf4up_k1h_360 nf4_exact nf4_k1h_452 nf4up_k1h_452 nf4_k1h_405 nf4up_k1h_405 nf4_k1h_400 nf4up_k1h_400 nf4_k1h_324 nf4up_k1h_324 nf4_k1h_270 nf4up_k1h_270 nf4_k1h_720_1440p"
SR_LIST="cunny_m2x_540_d2s2 cunny_m2x_360_d2s2 cunny_m15x_720_d2s3 cunny_m2x_720_d2s2 cunny_m2x_800_d2s2 cunny_4x32_540_d2s2 cunny_8x32_540_d2s2 cunny4x32_m2x_600_d2s2 cunny8x32_m2x_600_d2s2 cunny4x32_m15x_800_d2s3 cunny8x32_m15x_800_d2s3 cunny4x32_m2x_720_d2s2 cunny8x32_m2x_720_d2s2 cunny4x32_m15x_720_d2s3 cunny8x32_m15x_720_d2s3 cunny_m15x_960_1712_d2s3 cunny8x32_m15x_960_1712_d2s3 qsr_m2x_540_d2s2 qsr_m2x_360_d2s2 qsr_m2x_540_qat qsr_m2x_360_qat qsr_m15x_720 qsr_m15x_720_v2 sesr_m11_540_d2s2_fast"
SR_V79_OPT=""
FG_LIST="mlfi_s3_320 mlfi_fused_320_w8a8 mlfi_fg2_192_s160_3lvl_u8 rife425_lite_288x160_pyr_gs16_b34 rife415_lite_288x160_pyr_gs16_b23 rife415_lite_256x160_pyr_gs16_b23 rife415_lite_224x128_pyr_gs16_b23"
ANF_LIST="anf360s32 anf480s32 anf540s32 anf648s32 anf720s32"

install_graph() {
  src="$1"; dst="$2"
  if [ -L "$src" ]; then
    ln -sf "$(readlink "$src")" "$dst"
  elif [ -f "$src" ]; then
    install -m 0644 "$src" "$dst"
  fi
}
apply_symlinks_txt() {
  sf="$1"; dstdir="$2"; tree="${3:-}"
  [ -f "$sf" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ""|\#*) continue;; esac
    clean=$(printf '%s' "$line" | sed 's/->/ /g')
    set -- $clean
    if [ $# -ge 3 ]; then
      [ -n "$tree" ] && [ "$1" != "$tree" ] && continue
      lnk="$2"; tgt="$3"
    elif [ $# -ge 2 ]; then
      lnk="$1"; tgt="$2"
    else
      continue
    fi
    [ -e "$dstdir/$tgt" ] && ln -sf "$tgt" "$dstdir/$lnk"
  done < "$sf"
}

for u in $GRAPH_LIST; do
  install -m 0644 "$G/$u.bin" "$T/graphs/$u.bin"
  install -m 0644 "$GLOW/$u.bin" "$T/graphs/low4/$u.bin"
  install -m 0644 "$G79/$u.bin" "$T/graphs/v79/$u.bin"
  [ -n "$G81" ] && install -m 0644 "$G81/$u.bin" "$T/graphs/v81/$u.bin"
done
install -m 0644 "$GLOW/SELFCHECK" "$T/graphs/low4/SELFCHECK"
for u in $ANF_LIST; do
  install -m 0644 "$GANF/$u.bin" "$T/graphs/$u.bin"
done
for u in $SR_LIST; do
  install_graph "$GSR/ctx_v73/$u.bin" "$T/graphs/$u.bin"
  install_graph "$GSR/ctx_low4/$u.bin" "$T/graphs/low4/$u.bin"
  install_graph "$GSR/ctx_v79/$u.bin" "$T/graphs/v79/$u.bin"
  [ -n "$G81" ] && install_graph "$GSR/ctx_v81/$u.bin" "$T/graphs/v81/$u.bin"
done
for u in $SR_V79_OPT; do
  [ -e "$GSR/ctx_v73/$u.bin" ] && install_graph "$GSR/ctx_v73/$u.bin" "$T/graphs/$u.bin"
  [ -e "$GSR/ctx_v79/$u.bin" ] && install_graph "$GSR/ctx_v79/$u.bin" "$T/graphs/v79/$u.bin"
  [ -n "$G81" ] && [ -e "$GSR/ctx_v81/$u.bin" ] && install_graph "$GSR/ctx_v81/$u.bin" "$T/graphs/v81/$u.bin"
done
for u in $FG_LIST; do
  install_graph "$GFG/v73/$u.bin" "$T/graphs/$u.bin"
  install_graph "$GFG/low4/$u.bin" "$T/graphs/low4/$u.bin"
  install_graph "$GFG/v79/$u.bin" "$T/graphs/v79/$u.bin"
  [ -n "$G81" ] && install_graph "$GFG/v81/$u.bin" "$T/graphs/v81/$u.bin"
done
for sf in "${SYMLINKS_FILE:-}" "$GFG/symlinks.txt" "$GSR/symlinks.txt"; do
  [ -n "$sf" ] && [ -f "$sf" ] || continue
  apply_symlinks_txt "$sf" "$T/graphs" v73
  apply_symlinks_txt "$sf" "$T/graphs/low4" low4
  apply_symlinks_txt "$sf" "$T/graphs/v79" v79
  [ -n "$G81" ] && apply_symlinks_txt "$sf" "$T/graphs/v81" v81
done

# Licenses
install -m 0644 "$FSRC/LICENSE.txt" "$T/licenses/fastrpc-BSD-3-Clause.txt"
QLIC_FILES="ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b LICENSE.pdf Qualcomm-AI-Stack-LICENSE.pdf
c8a22fa8b9ed3e9266c4a3366965474cef5cb147ee2a1f33e488bbb24a071c09 QNN_NOTICE.txt QNN_NOTICE.txt"
echo "$QLIC_FILES" | while read -r sha src dst; do
  install -m 0644 "$Q/$src" "$T/licenses/$dst"
  echo "$sha  $T/licenses/$dst" | sha256sum -c --status || { echo "QUALCOMM LICENCE SHA256 MISMATCH $src"; exit 1; }
  echo "licence sha256 ok $dst"
done

cat > "$T/licenses/README.txt" <<R
Vela NPU rootless user bundle, package $VER (Vela v0.24.0).
Installed into ~/.local/share/vela/npu/ with a systemd user service (~/.config/systemd/user/vela-npu.service).
Uses OS-provided cdsprpcd.service, libcdsprpc.so.1, and DSP shell (/usr/share/hexagon-dsp/..., fastrpc_shell_unsigned_3, libc++.so.1, libc++abi.so.1).
Qualcomm AI Engine Direct SDK runtime $QAIRT_VER, redistributed unmodified (18 files: 6 host libs + 12 HTP skels for V73/V75/V79/V81).
Licence: Qualcomm AI Stack License (Qualcomm-AI-Stack-LICENSE.pdf) and QNN_NOTICE.txt, unchanged. Distributed only as part of Vela.
fsr4npud: GPL-3.0-or-later with an additional permission (GPL-3.0 section 7) to link with and load the Qualcomm AI Engine Direct runtime.
NOT in this bundle: cdsprpcd, libcdsprpc.so*, libcdsp_default_listener.so*, fastrpc_shell_unsigned_3, libc++.so.1, libc++abi.so.1.
R

cat > "$T/release.env" <<R
X_VELA_NPU_PACKAGE=$VER
X_VELA_NPU_MODE=user
X_VELA_NPU_QAIRT=$QAIRT_VER
X_VELA_NPU_FASTRPC=$(cut -d' ' -f2 "$FCOMMIT")
X_VELA_NPU_GRAPHS=$GRAPH_LIST $ANF_LIST $SR_LIST $FG_LIST
R
chmod 0644 "$T/release.env" "$T/licenses/README.txt"

# Strict security gate
cd "$T"
fail=0

# 1. Excluded OS-provided files must NEVER be bundled
for q in cdsprpcd libcdsprpc.so libcdsprpc.so.1 libcdsprpc.so.1.0.0 libcdsp_default_listener.so libcdsp_default_listener.so.1 libcdsp_default_listener.so.1.0.0 fastrpc_shell_unsigned_3 libc++.so.1 libc++abi.so.1; do
  if [ -n "$(find . -name "$q")" ]; then
    echo "FORBIDDEN OS FILE IN USER BUNDLE: $q"
    fail=1
  fi
done

# 2. Verify ELF RPATH and scan every file for hardcoded user paths
fsr4npud_rpath_ok=0
for f in $(find . -type f | sed 's|^\./||' | sort); do
  if [ "$(head -c 4 "$f" | od -An -tx1 | tr -d ' \n')" = 7f454c46 ]; then
    rpaths=$(readelf -d "$f" 2>/dev/null | sed -n 's/.*(R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p' | tr ':' ' ' || true)
    b=$(basename "$f")
    for p in $rpaths; do
      ok=0
      if [ "$f" = "bin/fsr4npud" ] && [ "$p" = '$ORIGIN/../lib' ]; then
        ok=1; fsr4npud_rpath_ok=1
      elif [ "$p" = '$ORIGIN' ] && [ "$(dirname "$f")" = "lib" ]; then
        case " $QNN_NAMES " in *" $b "*) ok=1;; esac
      fi
      if [ $ok = 1 ]; then
        echo "path ok  $f: $p"
      else
        echo "BAD SEARCH PATH $f: $p"
        fail=1
      fi
    done
  fi
  h=$(LC_ALL=C grep -a -o -E "(/var/home|/home/|/tmp/|/run/user${XBAD:+|$XBAD})[[:graph:]]{0,40}" "$f" | sort -u || true)
  case " $QNN_NAMES " in *" $(basename "$f") "*) h=$(echo "$h" | grep -v '^/tmp/tmp\.XXXXXX' || true);; esac
  if [ -n "$h" ]; then
    echo "USER PATH STRING IN $f: $(echo "$h" | head -3 | tr '\n' ' ')"
    fail=1
  fi
done
if [ $fsr4npud_rpath_ok != 1 ]; then
  echo "MISSING REQUIRED RPATH \$ORIGIN/../lib ON bin/fsr4npud"
  fail=1
fi

# 3. Mode hygiene (no setuid/sgid/sticky, no group/world-writable files)
if [ -n "$(find . ! -type l -perm /7022)" ]; then
  echo "BAD MODE:"
  find . ! -type l -perm /7022 -exec ls -ld {} +
  fail=1
fi

[ $fail = 0 ] || { echo "SECURITY GATE FAIL"; exit 1; }
echo "security gate ok: bin/fsr4npud RPATH=\$ORIGIN/../lib, unmodified QNN RPATH=\$ORIGIN, excluded OS files absent, zero hardcoded user paths, clean permissions"

# Deterministic manifest + archive
find . -type f ! -name MANIFEST.md5 | sed 's|^\./||' | sort | xargs md5sum > "$T.manifest" && mv "$T.manifest" "$T/MANIFEST.md5"
chmod 0644 "$T/MANIFEST.md5"
find "$T" -exec touch -h -d "@$EPOCH" {} +

mkdir -p "$OUT"
TAR="$OUT/vela-npu-user-$VER.tar.zst"
tar --sort=name --mtime="@$EPOCH" --owner=0 --group=0 --numeric-owner --format=gnu -cf - -C "$T" . \
  | zstd -T1 -19 -q -f -o "$TAR"
cd "$OUT"
sha256sum "vela-npu-user-$VER.tar.zst" > "vela-npu-user-$VER.tar.zst.sha256"
zstd -dc "vela-npu-user-$VER.tar.zst" | tar -tvf - > "vela-npu-user-$VER.contents.txt"
cat "vela-npu-user-$VER.tar.zst.sha256"
ls -la "$TAR"
