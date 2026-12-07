#!/bin/sh
# Builds the Vela NPU system part, package 37: the systemd system extension vela-npu-sysext-37.raw (Vela v0.22.0).
# Changes vs package 36:
#   - Graphs: 0-spill 100% O=3 across v73/v79/v81; added RIFE v4.15-lite 288/256/224 b23, algebraic-split RIFE v4.25-lite b34,
#     and 4+1 zero-spill 16:10/1440p CuNNy 4x32/8x32 graphs; deduplicated legacy RIFE bins via relative symlinks (symlinks.txt).
#   - Daemon: RT scheduling (no sched_yield), cDSP SSR exit-75 recovery, rootless /run/vela-npu/diag ring, Auto/Eco/Perf power modes.
# Reproducible: fixed SOURCE_DATE_EPOCH, all-root, no xattrs, 1 thread (two builds give the same sha256).
set -e
umask 022
VER=37
EPOCH=1761955200   # 2025-11-01 00:00 UTC
SYSLIB=/usr/lib64/vela-npu
dnf -y -q install squashfs-tools patchelf binutils >/dev/null 2>&1 || true
echo "tools: $(patchelf --version) / $(mksquashfs -version 2>&1 | head -1) / $(readelf --version | head -1)"
FR=${FASTRPC_STAGE:?}; FSRC=${FASTRPC_SRC:?}; FCOMMIT=${FASTRPC_COMMIT_FILE:?}; NB=${NPUD_BIN:?}; G=${GRAPHS:?}; P=$(cd "$(dirname "$0")" && pwd)/units
PAY=${PAYLOAD_MD5:?}; OUT=${OUT:?}; XBAD=${EXTRA_BAD_PATHS:-}
QAIRT_VER=2.47.0.260601
Q=${QAIRT:?}
QNN_FILES="9e1a73ed4f3e7cf3ef3199a23dfb3885b12a64edea30e607b0687b25b28e94f7 usr/lib64/vela-npu/libQnnHtp.so lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so
71253e59ef34bc1b41bd7a54c0a1bd780e65aa47f4e2d542305106eb02af6e32 usr/lib64/vela-npu/libQnnHtpV73Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV73Stub.so
1dcc4e535f94b7d921d5c294eafc06bc0c87968077e5ee36bb14538820ef6990 usr/lib64/vela-npu/libQnnSystem.so lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so
b5084469a693b05e372eedf8861e29e92c6e012c1cf543144c894f6141a5348f usr/lib/rfsa/adsp/libQnnHtpV73Skel.so lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so
472a7e75763a83dca3463b14f543f54bb4cd5b392a615343375ea1738159cafc usr/lib/rfsa/adsp/libQairtHtpV73Skel.so lib/hexagon-v73/unsigned/libQairtHtpV73Skel.so
9be81519a066a7beee544d1c1a5fe7947df04b53e087fd8e55160b846db0c614 usr/lib/rfsa/adsp/libQnnHtpV73.so lib/hexagon-v73/unsigned/libQnnHtpV73.so
e8b7712f1df3e05e08b61f1d9ebde5b966cca0f598c55fd96c85d6bf37c41dcc usr/lib64/vela-npu/libQnnHtpV79Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV79Stub.so
dd8987c17928e53877e51ce5739c550d3e74393bd5b1b5ccf311326eddb08612 usr/lib/rfsa/adsp/libQnnHtpV79Skel.so lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so
bea936b4ab0d5d8a3d172a634cbeaba38ab6b59c103c23b4580191f95717707c usr/lib/rfsa/adsp/libQairtHtpV79Skel.so lib/hexagon-v79/unsigned/libQairtHtpV79Skel.so
998a3f868c906db88969b11a328ef9adefa4269017f5216b33780574f06d2e0c usr/lib/rfsa/adsp/libQnnHtpV79.so lib/hexagon-v79/unsigned/libQnnHtpV79.so
6b83dc2f78f809f469aee92d4d12473dd69db6095602f37061906e9081cc915f usr/lib64/vela-npu/libQnnHtpV75Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV75Stub.so
607be3d7ec64df053f019438ad6eea59dd3eea5d5f985001709d52d5663479ba usr/lib/rfsa/adsp/libQnnHtpV75Skel.so lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so
1229177eb5bc53220ddb5c77bb25e4025209e4c8ea0a46712aedd92e4f4e705e usr/lib/rfsa/adsp/libQairtHtpV75Skel.so lib/hexagon-v75/unsigned/libQairtHtpV75Skel.so
14efadf5fdbac6116767d797394cb60454d252748895b284e24d2540b0560449 usr/lib/rfsa/adsp/libQnnHtpV75.so lib/hexagon-v75/unsigned/libQnnHtpV75.so
8e8f8301ec2afaac62b9c607ac35cd92a62a82abf0c23aa3ccd519419ec60d7a usr/lib64/vela-npu/libQnnHtpV81Stub.so lib/aarch64-oe-linux-gcc11.2/libQnnHtpV81Stub.so
0b4fa7419e7265ae33d5e57f214d49cd11abbf7302149bb7ff78d9b602903899 usr/lib/rfsa/adsp/libQnnHtpV81Skel.so lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so
279a84ce80f1b9c3680f7f027b173978307ab2a54dc5f225735491829bd28a60 usr/lib/rfsa/adsp/libQairtHtpV81Skel.so lib/hexagon-v81/unsigned/libQairtHtpV81Skel.so
0262f2b7309fdf358dcb2b823efe549c0cb68db1b88579011a12f5d7c4b779b9 usr/lib/rfsa/adsp/libQnnHtpV81.so lib/hexagon-v81/unsigned/libQnnHtpV81.so"
QNN_NAMES="libQnnHtp.so libQnnHtpV73Stub.so libQnnSystem.so libQnnHtpV73Skel.so libQairtHtpV73Skel.so libQnnHtpV73.so libQnnHtpV79Stub.so libQnnHtpV79Skel.so libQairtHtpV79Skel.so libQnnHtpV79.so libQnnHtpV75Stub.so libQnnHtpV75Skel.so libQairtHtpV75Skel.so libQnnHtpV75.so libQnnHtpV81Stub.so libQnnHtpV81Skel.so libQairtHtpV81Skel.so libQnnHtpV81.so"
G79=${GRAPHS_V79:?}; G81=${GRAPHS_V81:-}; DROPIN=$P; GLOW=${GRAPHS_LOW:?}; GANF=${GRAPHS_ANF:?}
GSR=${GRAPHS_SR:?}; GFG=${GRAPHS_FG:?}
T=$(mktemp -d /tmp/velapub.XXXXXX); chmod 0755 $T
L=$T$SYSLIB; D=$T/usr/share/licenses/armada-vela-npu
mkdir -p $L $L/v79 $L/low4 $T/usr/bin $T/usr/lib/udev/rules.d $T/usr/lib/systemd/system/vela-npu-setup.service.d $T/usr/lib/systemd/system/vela-npu.service.d $T/usr/lib/extension-release.d $T/usr/lib/modules-load.d $T/usr/lib/rfsa/adsp $D
[ -n "$G81" ] && mkdir -p $L/v81
install -m 0755 $FR/lib/libcdsprpc.so.1.0.0 $FR/lib/libcdsp_default_listener.so.1.0.0 $L/
ln -s libcdsprpc.so.1.0.0 $L/libcdsprpc.so.1; ln -s libcdsprpc.so.1 $L/libcdsprpc.so
ln -s libcdsp_default_listener.so.1.0.0 $L/libcdsp_default_listener.so.1; ln -s libcdsp_default_listener.so.1 $L/libcdsp_default_listener.so
install -m 0755 $FR/sbin/cdsprpcd $L/cdsprpcd
install -m 0755 $NB/fsr4npud.stripped $L/fsr4npud
install -m 0755 $NB/fsr4npu-check $L/fsr4npu-check
ln -s ../lib64/vela-npu/fsr4npu-check $T/usr/bin/fsr4npu-check
GRAPH_LIST="nf4_k1h nf4_k1h_360 nf4_k1h_450 nf4up_k1h nf4up_k1h_450 nf4up_k1h_360 nf4_exact nf4_k1h_452 nf4up_k1h_452 nf4_k1h_405 nf4up_k1h_405 nf4_k1h_400 nf4up_k1h_400 nf4_k1h_324 nf4up_k1h_324 nf4_k1h_270 nf4up_k1h_270 nf4_k1h_720_1440p"
SR_LIST="cunny_m2x_540_d2s2 cunny_m2x_360_d2s2 cunny_m15x_720_d2s3 cunny_m2x_720_d2s2 cunny_m2x_800_d2s2 cunny_4x32_540_d2s2 cunny_8x32_540_d2s2 cunny4x32_m2x_600_d2s2 cunny8x32_m2x_600_d2s2 cunny4x32_m15x_800_d2s3 cunny8x32_m15x_800_d2s3 cunny4x32_m2x_720_d2s2 cunny8x32_m2x_720_d2s2 cunny4x32_m15x_720_d2s3 cunny8x32_m15x_720_d2s3 cunny_m15x_960_1712_d2s3 cunny8x32_m15x_960_1712_d2s3 qsr_m2x_540_d2s2 qsr_m2x_360_d2s2 qsr_m2x_540_qat qsr_m2x_360_qat qsr_m15x_720 qsr_m15x_720_v2 sesr_m11_540_d2s2_fast"
SR_V79_OPT=""
FG_LIST="mlfi_s3_320 mlfi_fused_320_w8a8 mlfi_fg2_192_s160_3lvl_u8 rife425_lite_288x160_pyr_gs16_b34 rife415_lite_288x160_pyr_gs16_b23 rife415_lite_256x160_pyr_gs16_b23 rife415_lite_224x128_pyr_gs16_b23"
# Helper: copy graph or preserve relative symlink if source is a symlink (deduplicated RIFE graphs)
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
    # Accept "tree link target", "link -> target", or "link target"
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
for u in $GRAPH_LIST; do install -m 0644 $G/$u.bin $L/$u.bin; done
for u in $GRAPH_LIST; do install -m 0644 $G79/$u.bin $L/v79/$u.bin; done
if [ -n "$G81" ]; then for u in $GRAPH_LIST; do install -m 0644 $G81/$u.bin $L/v81/$u.bin; done; fi
for u in $GRAPH_LIST; do install -m 0644 $GLOW/$u.bin $L/low4/$u.bin; done; install -m 0644 $GLOW/SELFCHECK $L/low4/SELFCHECK
for u in anf360s32 anf480s32 anf540s32 anf648s32 anf720s32; do install -m 0644 $GANF/$u.bin $L/$u.bin; done
# Universal Any-Game NPU Upscaler & ML FrameGen 2.4 for all 4 HTP targets
for u in $SR_LIST; do
  install_graph $GSR/ctx_v73/$u.bin $L/$u.bin
  install_graph $GSR/ctx_low4/$u.bin $L/low4/$u.bin
  install_graph $GSR/ctx_v79/$u.bin $L/v79/$u.bin
  [ -n "$G81" ] && install_graph $GSR/ctx_v81/$u.bin $L/v81/$u.bin
done
for u in $SR_V79_OPT; do
  [ -e "$GSR/ctx_v73/$u.bin" ] && install_graph "$GSR/ctx_v73/$u.bin" "$L/$u.bin"
  [ -e "$GSR/ctx_v79/$u.bin" ] && install_graph "$GSR/ctx_v79/$u.bin" "$L/v79/$u.bin"
  [ -n "$G81" ] && [ -e "$GSR/ctx_v81/$u.bin" ] && install_graph "$GSR/ctx_v81/$u.bin" "$L/v81/$u.bin"
done
for u in $FG_LIST; do
  install_graph $GFG/v73/$u.bin $L/$u.bin
  install_graph $GFG/low4/$u.bin $L/low4/$u.bin
  install_graph $GFG/v79/$u.bin $L/v79/$u.bin
  [ -n "$G81" ] && install_graph $GFG/v81/$u.bin $L/v81/$u.bin
done
# Apply deduplication symlinks from symlinks.txt (e.g. legacy rife425_288/256 -> rife425_288_b34)
for sf in "${SYMLINKS_FILE:-}" "$GFG/symlinks.txt" "$GSR/symlinks.txt"; do
  [ -n "$sf" ] && [ -f "$sf" ] || continue
  apply_symlinks_txt "$sf" "$L" v73
  apply_symlinks_txt "$sf" "$L/low4" low4
  apply_symlinks_txt "$sf" "$L/v79" v79
  [ -n "$G81" ] && apply_symlinks_txt "$sf" "$L/v81" v81
done
echo "$QNN_FILES" | while read -r sha dst src; do
  case $dst in usr/lib64/*) m=0755;; *) m=0644;; esac
  install -m $m "$Q/$src" "$T/$dst"
  echo "$sha  $T/$dst" | sha256sum -c --status || { echo "QNN SHA256 MISMATCH $src"; exit 1; }
  echo "qnn sha256 ok $dst"
done
install -m 0644 $P/70-vela-npu.rules $T/usr/lib/udev/rules.d/70-vela-npu.rules
install -m 0644 $P/vela-npu.service $P/vela-npu-listener.service $P/vela-npu-setup.service $T/usr/lib/systemd/system/
install -m 0644 $P/vela-npu.conf $T/usr/lib/modules-load.d/vela-npu.conf
install -m 0644 $DROPIN/vela-npu-setup-chip.conf $T/usr/lib/systemd/system/vela-npu-setup.service.d/50-vela-npu-chip.conf
install -m 0644 $DROPIN/vela-npu-chip.conf $T/usr/lib/systemd/system/vela-npu.service.d/50-vela-npu-chip.conf
install -m 0644 $FSRC/LICENSE.txt $D/fastrpc-BSD-3-Clause.txt
QLIC_FILES="ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b LICENSE.pdf Qualcomm-AI-Stack-LICENSE.pdf
c8a22fa8b9ed3e9266c4a3366965474cef5cb147ee2a1f33e488bbb24a071c09 QNN_NOTICE.txt QNN_NOTICE.txt"
echo "$QLIC_FILES" | while read -r sha src dst; do
  install -m 0644 "$Q/$src" "$D/$dst"
  echo "$sha  $D/$dst" | sha256sum -c --status || { echo "QUALCOMM LICENCE SHA256 MISMATCH $src"; exit 1; }
  echo "licence sha256 ok $dst"
done
SM8850_DESC="SM8850 (HTP v73 graphs, HTP v81 runtime)"
[ -n "$G81" ] && SM8850_DESC="SM8850 (HTP v81, graphs in v81/)"
cat > $D/README.txt <<R
Vela NPU system part, package $VER (public image).
Ours: fsr4npud, fsr4npu-check (the NPU daemon and its checker), the 18 One-View FSR 4.1.1 graphs nf4*.bin (incl. 1440p nf4_k1h_720_1440p),
the 23+1 Universal Any-Game NPU Upscaler graphs (cunny_m2x_540_d2s2, cunny_m2x_360_d2s2, cunny_m15x_720_d2s3, cunny_m2x_720_d2s2, cunny_m2x_800_d2s2, cunny_4x32_540_d2s2, cunny_8x32_540_d2s2, cunny4x32_m2x_600_d2s2, cunny8x32_m2x_600_d2s2, cunny4x32_m15x_800_d2s3, cunny8x32_m15x_800_d2s3, cunny4x32_m2x_720_d2s2, cunny8x32_m2x_720_d2s2, cunny4x32_m15x_720_d2s3, cunny8x32_m15x_720_d2s3, cunny_m15x_960_1712_d2s3, cunny8x32_m15x_960_1712_d2s3 [v79/v81]: CuNNy-4x24/4x32/8x32-NVL, LGPL-3.0 https://github.com/funnyplanter/CuNNy; qsr_m2x_*, qsr_m15x_*, sesr_m11_540_d2s2_fast: AIMET QuickSRNet & SESR QAT INT8, BSD-3-Clause Qualcomm),
the 7 canonical ML Frame Generation graphs + 4 compatibility symlinks (rife415_lite_{288x160,256x160,224x128}_pyr_gs16_b23, rife425_lite_288x160_pyr_gs16_b34: 0-spill MIT Practical-RIFE v4.15-lite/v4.25-lite W8A8; mlfi_s3_320, mlfi_fused_320_w8a8, mlfi_fg2_192_s160_3lvl_u8: W8A8, MIT FidelityFX SDK v2.4.0),
for HTP v73, low4 (4 MB VTCM), v79 (Snapdragon 8 Elite SM8750), and v81 (Snapdragon 8 Elite Gen 5 SM8850),
the systemd units and drop-ins, the udev rule, and the five Adreno Neural Fusion (Qualcomm) graph families anf*s32.bin (HTP v73, 32 phase graphs each).
quic/fastrpc (BSD-3-Clause, fastrpc-BSD-3-Clause.txt): cdsprpcd, libcdsprpc, libcdsp_default_listener, built from source.
Qualcomm AI Engine Direct SDK runtime $QAIRT_VER, redistributed by the Vela author, unmodified (18 files: host + V73 + V75 + V79 + V81).
Licence: Qualcomm AI Stack License (Qualcomm-AI-Stack-LICENSE.pdf) and QNN_NOTICE.txt, unchanged. Distributed only as part of Vela, never on a standalone basis.
fsr4npud: GPL-3.0-or-later with an additional permission (GPL-3.0 section 7) to link with and load the Qualcomm AI Engine Direct runtime.
NOT in this image: the DSP-side shell and C++ runtime (fastrpc_shell_unsigned_3, libc++.so.1, libc++abi.so.1).
R
cat > $T/usr/lib/extension-release.d/extension-release.armada-vela-npu <<R
ID=_any
ARCHITECTURE=arm64
# Not used by systemd-sysext: what is inside.
X_VELA_NPU_PACKAGE=$VER
X_VELA_NPU_PART=base + Qualcomm QNN runtime (public r2; the device's DSP shell: extension armada-vela-npu-qnn)
X_VELA_NPU_GRAPHS=$GRAPH_LIST anf360s32 anf480s32 anf540s32 anf648s32 anf720s32 $SR_LIST $FG_LIST
X_VELA_NPU_UNIT=vela-npu.service
X_VELA_NPU_CHIPS=SM8550 (HTP v73) SM8650 (HTP v73 graphs, HTP v75 runtime) SM8750 (HTP v79 E-BS, graphs in v79/) $SM8850_DESC
X_VELA_NPU_QAIRT=$QAIRT_VER
X_VELA_NPU_FASTRPC=$(cut -d' ' -f2 $FCOMMIT)
X_VELA_NPU_BUILT_ON_IMAGE=20261010.c3d178c
R
cd $T; fail=0
for f in $(find usr -type f ! -path "usr/share/*" ! -name "extension-release.*" | sort); do
  want=$(grep "  ./$f\$" $PAY | cut -d' ' -f1); got=$(md5sum $f | cut -d' ' -f1)
  if [ -n "$want" ] && [ "$want" = "$got" ]; then echo "md5 ok   $f"; else echo "md5 DIFF $f ($got vs tested ${want:-none})"; fail=1; fi
done
for q in fastrpc_shell_unsigned_3 libc++.so.1 libc++abi.so.1; do
  [ -z "$(find . -name $q)" ] || { echo "DSP PARTITION FILE IN IMAGE: $q"; fail=1; }; done
[ $fail = 0 ] || { echo "FAIL"; exit 1; }
patchelf --set-rpath $SYSLIB .$SYSLIB/libcdsp_default_listener.so.1.0.0
patchelf --force-rpath --set-rpath $SYSLIB .$SYSLIB/fsr4npud
for f in $(find usr -type f | sort); do
  if [ "$(head -c 4 $f | od -An -tx1 | tr -d ' \n')" = 7f454c46 ]; then
    for p in $(readelf -d $f 2>/dev/null | sed -n 's/.*(R\(UN\)\{0,1\}PATH).*\[\(.*\)\]/\2/p' | tr ':' ' '); do
      b=$(basename $f); ok=0
      [ "$p" = $SYSLIB ] && ok=1
      [ "$p" = '$ORIGIN' ] && [ "$(dirname /$f)" = $SYSLIB ] && case " $QNN_NAMES " in *" $b "*) ok=1;; esac
      if [ $ok = 1 ]; then echo "path ok  $f: $p"; else echo "BAD SEARCH PATH $f: $p"; fail=1; fi
    done
  fi
  h=$(LC_ALL=C grep -a -o -E "(/var/home|/home/|/tmp/|/run/user${XBAD:+|$XBAD})[[:graph:]]{0,40}" $f | sort -u || true)
  case " $QNN_NAMES " in *" $(basename $f) "*) h=$(echo "$h" | grep -v '^/tmp/tmp\.XXXXXX' || true);; esac
  if [ -n "$h" ]; then echo "USER PATH STRING IN $f: $(echo "$h" | head -3 | tr '\n' ' ')"; fail=1; fi
done
[ -z "$(find usr ! -type l -perm /7022)" ] || { echo "BAD MODE:"; find usr ! -type l -perm /7022 -exec ls -ld {} +; fail=1; }
[ $fail = 0 ] || { echo "SECURITY GATE FAIL"; exit 1; }
echo "security gate ok: search paths only $SYSLIB (or \$ORIGIN on unmodified Qualcomm files), no user-writable path strings, no setuid/sgid/sticky, no group/world-writable file"
find usr -type f ! -name MANIFEST.md5 | sort | xargs md5sum > "$T.manifest" && mv "$T.manifest" "$L/MANIFEST.md5"
chmod 0644 "$L/MANIFEST.md5"
find $T -exec touch -h -d @$EPOCH {} +
mkdir -p $OUT; IMG=$OUT/vela-npu-sysext-$VER.raw
mksquashfs $T $IMG -all-root -no-xattrs -noappend -comp zstd -processors 1 -quiet -mkfs-time $EPOCH -all-time $EPOCH
cd $OUT && sha256sum vela-npu-sysext-$VER.raw > vela-npu-sysext-$VER.raw.sha256 && unsquashfs -lls vela-npu-sysext-$VER.raw > vela-npu-sysext-$VER.contents.txt
cat vela-npu-sysext-$VER.raw.sha256; ls -la $IMG
rm -rf $T
