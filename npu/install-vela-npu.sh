#!/bin/sh
# Vela NPU system part, package 38: lets Vela run FSR 4 / FSR 4 Fast / Universal NPU SR (CuNNy-4x24/4x32/8x32 2x & 1.5x SSAA incl. 1080p/1200p/1440p/1600p, QuickSRNet) & ML FrameGen 2.4 on the Hexagon NPU (Snapdragon 8 Gen 2, SM8550;
# Snapdragon 8 Gen 3, SM8650; Snapdragon 8 Elite, SM8750, experimental; Snapdragon 8 Elite Gen 5, SM8850, experimental).
# Needs sudo ONCE (it adds a system extension, a udev rule and system services). Run in Desktop mode -> Konsole, game closed:
#   curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh | sudo sh
# What it does:
#   1. downloads vela-npu-sysext-38.raw (hardened NPU daemon with RT scheduling, SSR auto-recovery, rootless diag ring, Auto/Eco/Perf power modes, adaptive inter-frame HMX sleep, 18 zero-spill One-View v3 FSR 4 graphs incl. 1440p, 24 zero-spill Universal NPU SR graphs incl. 16:10/1440p CuNNy 4x32/8x32, and deduplicated ML FrameGen 2.4 graphs incl. MIT Practical-RIFE v4.15-lite 288/256/224 b23 & v4.25-lite b34_split across HTP v73/low4/v79/v81, 5 ANF graph families for HTP v73, quic/fastrpc, and the
#      Qualcomm AI Engine Direct (QNN) runtime 2.47.0.260601, unmodified) and checks its sha256;
#   2. reads the DSP shell and C++ runtime (3 files) read-only from your device's own dsp partition;
#   3. installs both as systemd system extensions in /var/lib/extensions (with atomic rollback on failure), enables the
#      NPU daemon, and checks each graph with a fixed input. Prints "Vela NPU: OK" or "Vela NPU: FAILED" + the reason.
# Remove: uninstall-vela-npu.sh (same release). Options: --image/--local <local vela-npu-sysext-38.raw>, --force.
# The image carries the QNN runtime (no SDK download); library search paths: /usr/lib64/vela-npu only; root:root, umask 022.
set -u
umask 022
export LC_ALL=C
VER=39
# TAG: the release that carries vela-npu-sysext-39.raw (Vela 0.25.0; the image is attached to that release as an asset)
TAG=v0.25.0
BASE_URL="https://github.com/zrprod9-cmyk/vela/releases/download/$TAG"
IMAGE=vela-npu-sysext-$VER.raw
IMAGE_SHA256=f93945978e24e8be398bcb16d8839961d638c12f696ad6940dbcd8acb115d99c
EXT=/var/lib/extensions
QDIR=/var/lib/extensions/armada-vela-npu-qnn
# One daemon serves all graphs (one cDSP session). The graphs are loaded on first use, so the check below loads each one in turn.
UNIT=vela-npu.service
GRAPHS="nf4_k1h nf4_k1h_360 nf4_k1h_450 nf4up_k1h nf4up_k1h_450 nf4up_k1h_360 nf4_exact nf4_k1h_452 nf4up_k1h_452 nf4_k1h_405 nf4up_k1h_405 nf4_k1h_400 nf4up_k1h_400 nf4_k1h_324 nf4up_k1h_324 nf4_k1h_270 nf4up_k1h_270 nf4_k1h_720_1440p"
# Older packages: one unit per graph, or on-demand slots. All of these are stopped before the image is swapped.
OLD_UNITS="vela-npu@nf4_exact.service vela-npu@nf4_k1h.service vela-npu@nf4_k1h_360.service vela-npu@nf4_k1h_450.service vela-npu@nf4up_k1h.service vela-npu@nf4up_k1h_450.service vela-npu@nf4up_k1h_360.service vela-npu-up.service"
# DSP files from the device's dsp partition (/cdsp/<name>): the hashes of the tested Retroid Pocket 6; another hash = a warning
# (another device, e.g. an SM8750 or SM8850 one, has its own copies: they are used)
DSP_FILES="cb2a0a8ed448bd6e0fea0a81bd0c3892b93373f3eff5c43ca577c7a0628d7251 fastrpc_shell_unsigned_3
6050f67f1416a69a81d3b7f34fa4ccdca139d8c752a24698a7fd679bf418b90f libc++.so.1
934f8039214f15b1a692a2278909a9468f1b5561affafbf60efb96e158583563 libc++abi.so.1"
# fsr4npu-check output hash per daemon (fixed input). SM8550: measured on the tested device (HTP v73 graphs); SM8650 (the same
# v73 graphs on the HTP v75 runtime) gives the same 17 hashes (measured on a Lenovo TB321FU, PR #6).
WANT="fsr4npud_nf4up_k1h 4a698e9a5ff430c6
fsr4npud_nf4up_k1h_450 4245eee8f41031e3
fsr4npud_nf4up_k1h_360 9b759df72ebb413d
fsr4npud_nf4_k1h 370782b6d3428e19
fsr4npud_nf4_k1h_450 e91eb5f5625fae46
fsr4npud_nf4_k1h_360 80543bbaf9b5666d
fsr4npud_nf4_exact a7d569c86baff36c
fsr4npud_nf4_k1h_452 98d315fe3108ba8c
fsr4npud_nf4up_k1h_452 ec386e537f6783b8
fsr4npud_nf4_k1h_405 fbaf8cc8c8e5b5df
fsr4npud_nf4up_k1h_405 580c493e07c9d412
fsr4npud_nf4_k1h_400 bb20577c5ead0152
fsr4npud_nf4up_k1h_400 69f1dabc545fdf37
fsr4npud_nf4_k1h_324 dec923ebae7a35f5
fsr4npud_nf4up_k1h_324 15ca7785a6ee6948
fsr4npud_nf4_k1h_270 5a76587576c92b85
fsr4npud_nf4up_k1h_270 5476224eea85c06c
fsr4npud_nf4_k1h_720_1440p f8486e96a78c5741"
# SM8750: the HTP v79 graphs, from the x86 HTP simulator of the QNN SDK (it reproduces the 17 SM8550 hashes above);
# on the device a daemon also passes when it runs on the NPU without a bit-exact hash (see step 6)
WANT_SM8750="fsr4npud_nf4up_k1h 4a698e9a5ff430c6
fsr4npud_nf4up_k1h_450 4245eee8f41031e3
fsr4npud_nf4up_k1h_360 9b759df72ebb413d
fsr4npud_nf4_k1h 370782b6d3428e19
fsr4npud_nf4_k1h_450 e91eb5f5625fae46
fsr4npud_nf4_k1h_360 80543bbaf9b5666d
fsr4npud_nf4_exact a7d569c86baff36c
fsr4npud_nf4_k1h_452 98d315fe3108ba8c
fsr4npud_nf4up_k1h_452 ec386e537f6783b8
fsr4npud_nf4_k1h_405 fbaf8cc8c8e5b5df
fsr4npud_nf4up_k1h_405 580c493e07c9d412
fsr4npud_nf4_k1h_400 bb20577c5ead0152
fsr4npud_nf4up_k1h_400 69f1dabc545fdf37
fsr4npud_nf4_k1h_324 dec923ebae7a35f5
fsr4npud_nf4up_k1h_324 15ca7785a6ee6948
fsr4npud_nf4_k1h_270 5a76587576c92b85
fsr4npud_nf4up_k1h_270 5476224eea85c06c
fsr4npud_nf4_k1h_720_1440p f8486e96a78c5741"
# ANF (package 18), HTP v73 graphs, checked on the Snapdragon 8 Gen 2 and 8 Gen 3 (the v73 graphs on the HTP v75 runtime): the output hash of phase 0 of each graph family on the
# fixed ramp input (fsr4npu-check, no --phases). These are the x86 HTP simulator's hashes; the 8 Gen 2 device gave the same hash in
# every phase of every family it ran (ANF/IMPL1.md, "Device vs simulator").
ANF_GRAPHS="anf360s32 anf480s32 anf540s32 anf648s32 anf720s32"
WANT_ANF="fsr4npud_anf360s32 45c31095dabc20bf
fsr4npud_anf480s32 576f25a7bd307737
fsr4npud_anf540s32 2077348c1927bdf2
fsr4npud_anf648s32 6d7313cc7eb723af
fsr4npud_anf720s32 92c727792706acad"

BACKUP_DIR=/var/lib/vela-npu/.backup
HAVE_BACKUP=0
say() { printf '%s\n' "$*"; }
dump_diag() {
  say "  --- service status ---"
  systemctl status "$UNIT" vela-npu-listener.service --no-pager -l 2>/dev/null | head -n 40 | sed 's/^/  /' || true
  say "  --- device nodes ---"
  ls -la /dev/fastrpc* /dev/dma_heap* 2>/dev/null | sed 's/^/  /' || true
  say "  --- service journal (last 25 lines) ---"
  journalctl -b -u vela-npu-listener.service -u "$UNIT" --no-pager -n 25 2>/dev/null | sed 's/^/  /' || true
}
rollback_sysext() {
  [ "$HAVE_BACKUP" = 1 ] || return 0
  say "== rolling back to previous Vela NPU package"
  systemctl stop "$UNIT" vela-npu-listener.service 2>/dev/null || true
  if [ -f "$BACKUP_DIR/armada-vela-npu.raw" ]; then
    cp -a --reflink=auto "$BACKUP_DIR/armada-vela-npu.raw" "$EXT/armada-vela-npu.raw.rb" && mv -f "$EXT/armada-vela-npu.raw.rb" "$EXT/armada-vela-npu.raw" || true
  fi
  if [ -d "$BACKUP_DIR/armada-vela-npu-qnn" ]; then
    rm -rf "$QDIR" && cp -a --reflink=auto "$BACKUP_DIR/armada-vela-npu-qnn" "$QDIR" || true
  fi
  systemd-sysext refresh >/dev/null 2>&1 || true
  systemctl daemon-reload >/dev/null 2>&1 || true
  systemctl restart "$UNIT" >/dev/null 2>&1 || true
  rm -rf "$BACKUP_DIR" 2>/dev/null || true
  HAVE_BACKUP=0
  say "VELA_NPU_ROLLED_BACK"
}
fail() {
  [ "$HAVE_BACKUP" = 1 ] && { dump_diag; rollback_sysext; }
  say ""; say "Vela NPU: FAILED - $*"; say "Vela keeps running FSR 4 on the GPU."; exit 1
}

LOCAL_IMAGE=""; FORCE=0
while [ $# -gt 0 ]; do case "$1" in
  --qairt) say "(--qairt is not needed any more: the image carries the QNN runtime)"; shift 2;; --image|--local) LOCAL_IMAGE=${2:-}; shift 2;; --force) FORCE=1; shift;;
  -h|--help) sed -n 2,14p "$0" 2>/dev/null; exit 0;; *) fail "unknown option $1";; esac; done

say "== Vela NPU package $VER installer"
DRY=${VELA_NPU_DRY:-0}   # 1 = test of steps 1-3 only (no root, nothing installed; VELA_NPU_PART = a dsp image file)
[ $DRY = 1 ] && { ID=armada; VERSION_ID=44; } || . /etc/os-release
[ $DRY = 1 ] || [ "$(id -u)" = 0 ] || fail "run it with sudo (it asks for your password once)"
[ "${ID:-}" = armada ] || fail "this is for armadaOS (found ID=${ID:-?})"
[ $DRY = 1 ] || [ "$(uname -m)" = aarch64 ] || fail "this is for ARM64 devices"
# the chip, from the kernel's device tree (VELA_NPU_COMPATIBLE: a stand-in file for the dry run)
DT=/proc/device-tree/compatible; [ $DRY = 1 ] && DT=${VELA_NPU_COMPATIBLE:-}
CHIP=""
if [ -n "$DT" ]; then
  compat=$(tr '\0' '\n' < "$DT" 2>/dev/null)
  sid=$(cat /sys/devices/soc0/soc_id 2>/dev/null || true)
  if echo "$compat" | grep -qx "qcom,sm8550" || echo "$compat" | grep -qx "qcom,qcs8550" || [ "$sid" = 519 ] || [ "$sid" = 536 ] || [ "$sid" = 603 ]; then CHIP=SM8550
  elif echo "$compat" | grep -qx "qcom,sm8650" || echo "$compat" | grep -qx "qcom,sm8650p" || echo "$compat" | grep -qx "qcom,sm8650q" || echo "$compat" | grep -qx "qcom,sm8650-q" || echo "$compat" | grep -qx "qcom,qcs8650" || [ "$sid" = 557 ] || [ "$sid" = 577 ] || [ "$sid" = 657 ] || [ "$sid" = 658 ]; then CHIP=SM8650
  elif echo "$compat" | grep -qx "qcom,sm8750" || echo "$compat" | grep -qx "qcom,sun" || echo "$compat" | grep -qx "qcom,sunp" || [ "$sid" = 618 ] || [ "$sid" = 639 ] || [ "$sid" = 706 ]; then CHIP=SM8750
  elif echo "$compat" | grep -qx "qcom,kaanapali" || echo "$compat" | grep -qx "qcom,sm8850" || echo "$compat" | grep -qx "qcom,canoe" || echo "$compat" | grep -qx "qcom,canoep" || [ "$sid" = 660 ] || [ "$sid" = 661 ]; then CHIP=SM8850
  else fail "the NPU graphs are built for Snapdragon 8 Gen 2 (SM8550), 8 Gen 3 (SM8650), 8 Elite (SM8750) and 8 Elite Gen 5 (SM8850) only; on this chip Vela runs FSR 4 on the GPU"; fi
fi
case $CHIP in
  SM8550) say "  chip: SM8550 (Snapdragon 8 Gen 2), HTP v73 graphs";;
  SM8650) say "  chip: SM8650 (Snapdragon 8 Gen 3), HTP v73 graphs on the HTP v75 runtime (same output hashes as SM8550)";;
  SM8750) say "  chip: Snapdragon 8 Elite (SM8750): experimental. HTP v79 E-BS graphs (/usr/lib64/vela-npu/v79)"; WANT=$WANT_SM8750;;
  SM8850) say "  chip: Snapdragon 8 Elite Gen 5 (SM8850): experimental. HTP v81 runtime (v81/ graphs if bundled, else HTP v73 graphs; same output hashes as SM8550)";;
esac
USER_NAME=${SUDO_USER:-armada}; USER_HOME=$(getent passwd "$USER_NAME" | cut -d: -f6); USER_UID=$(id -u "$USER_NAME" 2>/dev/null || echo 1000)
[ "$USER_UID" = 1000 ] || say "WARNING: the NPU daemon accepts only uid 1000 (the default armadaOS user); $USER_NAME has uid $USER_UID"
for t in sha256sum systemd-sysext systemctl udevadm debugfs runuser pgrep; do command -v $t >/dev/null 2>&1 || fail "missing tool: $t"; done
STAGE=${VELA_NPU_STAGE_DIR:-${TMPDIR:-/tmp}}
mkdir -p "$STAGE" 2>/dev/null || STAGE=/tmp
W=$(mktemp -d "$STAGE/vela-npu-install.XXXXXX") || fail "cannot make a temp folder"
trap 'rm -rf "$W"' EXIT

say "== 1. our image ($IMAGE)"
if [ -n "$LOCAL_IMAGE" ]; then cp "$LOCAL_IMAGE" "$W/img" || fail "cannot read $LOCAL_IMAGE"
else command -v curl >/dev/null 2>&1 || fail "missing tool: curl"
  curl -fL --retry 3 -o "$W/img" "$BASE_URL/$IMAGE" || fail "download failed: $BASE_URL/$IMAGE"; fi
echo "$IMAGE_SHA256  $W/img" | sha256sum -c --status || fail "$IMAGE: sha256 does not match (broken download?)"
say "  sha256 ok"

mkdir -p "$W/stage/usr/lib/rfsa/adsp" "$W/stage/usr/lib/extension-release.d"

say "== 2. DSP shell and C++ runtime from this device's dsp partition (read-only)"
SLOT=$(tr ' ' '\n' < /proc/cmdline | sed -n 's/^androidboot.slot_suffix=//p' | head -1); SLOT=${SLOT:-_a}
PART=${VELA_NPU_PART:-/dev/disk/by-partlabel/dsp$SLOT}; [ -e "$PART" ] || fail "no dsp partition $PART"
echo "$DSP_FILES" | while read -r sha name; do
  debugfs -R "dump /cdsp/$name $W/stage/usr/lib/rfsa/adsp/$name" "$PART" >/dev/null 2>&1
  [ -s "$W/stage/usr/lib/rfsa/adsp/$name" ] || { echo x; break; }
  if echo "$sha  $W/stage/usr/lib/rfsa/adsp/$name" | sha256sum -c --status; then echo "  ok $name" >&2
  elif [ "$CHIP" != SM8550 ]; then echo "  ok $name ($CHIP device copy)" >&2
  else echo "  ok $name (different build than RP6; using this device's own copy)" >&2; fi
done | grep -qx x && fail "cannot read the /cdsp/ files from $PART"
chmod 0644 "$W"/stage/usr/lib/rfsa/adsp/*
cat > "$W/stage/usr/lib/extension-release.d/extension-release.armada-vela-npu-qnn" <<R
ID=_any
ARCHITECTURE=arm64
# Not used by systemd-sysext: the device's DSP shell + C++ runtime for Vela NPU package $VER, from $PART (name kept from the first installer)
X_VELA_NPU_PACKAGE=$VER
X_VELA_NPU_PART=dsp (the device's DSP shell; the QNN runtime is in armada-vela-npu.raw)
R
[ $DRY = 1 ] && { trap - EXIT; say "DRY RUN: staged in $W/stage, nothing installed"; exit 0; }

say "== 3. stop the Vela NPU daemons, install the two extensions"
# While the old unit files still exist: stop every old daemon by name and by pattern, then remove their enable links.
systemctl stop $OLD_UNITS "vela-npu@*.service" "vela-npu-slot@*.service" "vela-npu-slot@*.socket" vela-npu-boot.service $UNIT vela-npu-listener.service 2>/dev/null || true
systemctl disable $OLD_UNITS "vela-npu-slot@*.socket" $UNIT 2>/dev/null || true
n=0; while pgrep -x fsr4npud >/dev/null 2>&1 && [ $n -lt 15 ]; do sleep 1; n=$((n + 1)); done
pgrep -x fsr4npud >/dev/null 2>&1 && fail "an NPU daemon is still running (pgrep fsr4npud): close the game and run this again"
mkdir -p "$EXT" "$QDIR/usr/lib/rfsa/adsp" "$QDIR/usr/lib/extension-release.d"
# Snapshot existing extension outside /var/lib/extensions for atomic rollback if refresh/start/check fails
if [ -f "$EXT/armada-vela-npu.raw" ]; then
  rm -rf "$BACKUP_DIR"
  if mkdir -p "$BACKUP_DIR" && cp -a --reflink=auto "$EXT/armada-vela-npu.raw" "$BACKUP_DIR/armada-vela-npu.raw"; then
    [ -d "$QDIR" ] && cp -a --reflink=auto "$QDIR" "$BACKUP_DIR/armada-vela-npu-qnn" || true
    HAVE_BACKUP=1
  fi
fi
# The first installer put the QNN host libraries here too; the image carries them now: move the old copies out of the extension
[ -d "$QDIR/usr/lib64" ] && { mv "$QDIR/usr/lib64" "$W/old-r1-lib64" || fail "cannot move the old $QDIR/usr/lib64 aside"; }
cp "$W/img" "$EXT/armada-vela-npu.raw.new" && mv -f "$EXT/armada-vela-npu.raw.new" "$EXT/armada-vela-npu.raw" || fail "cannot write $EXT"
for d in usr/lib/rfsa/adsp usr/lib/extension-release.d; do cp -p "$W/stage/$d"/* "$QDIR/$d/" || fail "cannot write $QDIR"; done
chown -R root:root "$QDIR" && chmod -R go-w "$QDIR" || fail "cannot set root:root on $QDIR"
systemd-sysext refresh || fail "systemd-sysext refresh failed"
systemctl daemon-reload
systemd-sysext status | grep -q armada-vela-npu-qnn || fail "systemd-sysext did not merge the extensions (see: systemd-sysext status)"

say "== 4. device access (udev rule: group render may open /dev/fastrpc-cdsp and /dev/dma_heap/system)"
modprobe system_heap 2>/dev/null || true
udevadm control --reload
udevadm trigger --action=change --settle --subsystem-match=misc --sysname-match=fastrpc-cdsp
udevadm trigger --action=change --settle --subsystem-match=dma_heap --sysname-match=system

say "== 5. service: one NPU daemon + a boot unit that starts it after the extension merge"
B=/etc/systemd/system/vela-npu-boot.service
cat > "$B.tmp" <<UNIT
[Unit]
Description=Vela NPU: start the NPU daemon after the sysext merge (sysext units miss the boot transaction)
After=systemd-sysext.service
Wants=systemd-sysext.service

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl start --no-block $UNIT

[Install]
WantedBy=multi-user.target
UNIT
mv -f "$B.tmp" "$B"
# Install locked-down 1-click updater helper so Vela can update the NPU package from Gaming Mode without Desktop Mode or re-entering sudo password.
mkdir -p /var/lib/vela-npu && chown root:root /var/lib/vela-npu && chmod 0755 /var/lib/vela-npu
cat > /var/lib/vela-npu/vela-npu-update.sh.tmp <<'UPD'
#!/bin/sh
# Locked-down Vela NPU updater invoked by the Vela Decky plugin via sudo -n.
# Strictly pulls from https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh (zero arbitrary args).
set -eu
export LC_ALL=C
if [ "${1:-}" = "--check" ] && [ $# -eq 1 ]; then
  echo "VELA_NPU_UPDATER_READY"
  exit 0
fi
[ $# -eq 0 ] || { echo "usage: vela-npu-update.sh [--check]" >&2; exit 2; }
[ "$(id -u)" = 0 ] || { echo "must run as root" >&2; exit 1; }
URL="https://github.com/zrprod9-cmyk/vela/releases/latest/download/install-vela-npu.sh"
STAGE=${VELA_NPU_STAGE_DIR:-${TMPDIR:-/tmp}}
mkdir -p "$STAGE" 2>/dev/null || STAGE=/tmp
TMP=$(mktemp "$STAGE/vela-npu-upd.XXXXXX") || exit 1
trap 'rm -f "$TMP"' EXIT
echo "== 0. downloading latest Vela NPU installer from GitHub"
curl -fsSL --retry 3 --connect-timeout 15 --max-time 60 -o "$TMP" "$URL" || { echo "Vela NPU: FAILED - download failed ($URL)"; exit 1; }
head -n 1 "$TMP" | grep -qx "#!/bin/sh" || { echo "Vela NPU: FAILED - invalid installer header"; exit 1; }
grep -q "https://github.com/zrprod9-cmyk/vela/releases/download/" "$TMP" || { echo "Vela NPU: FAILED - unexpected installer origin"; exit 1; }
chmod 0700 "$TMP"
rc=0
/bin/sh "$TMP" ${1+"$@"} || rc=$?
rm -f "$TMP"
exit $rc
UPD
chown root:root /var/lib/vela-npu/vela-npu-update.sh.tmp && chmod 0755 /var/lib/vela-npu/vela-npu-update.sh.tmp
mv -f /var/lib/vela-npu/vela-npu-update.sh.tmp /var/lib/vela-npu/vela-npu-update.sh
if [ -d /etc/sudoers.d ] && command -v visudo >/dev/null 2>&1; then
  printf '%s ALL=(root) NOPASSWD: /var/lib/vela-npu/vela-npu-update.sh "", /var/lib/vela-npu/vela-npu-update.sh --check\n' "$USER_NAME" > "$W/vela-npu-update.sudoers"
  chmod 0440 "$W/vela-npu-update.sudoers" && chown root:root "$W/vela-npu-update.sudoers"
  if visudo -cf "$W/vela-npu-update.sudoers" >/dev/null 2>&1; then
    mv -f "$W/vela-npu-update.sudoers" /etc/sudoers.d/vela-npu-update
    say "  in-plugin 1-click NPU updater enabled (/etc/sudoers.d/vela-npu-update)"
  else
    rm -f "$W/vela-npu-update.sudoers"
    say "  WARNING: skipped sudoers rule (visudo validation failed)"
  fi
fi
systemctl daemon-reload
systemctl enable $UNIT vela-npu-boot.service >/dev/null 2>&1 || fail "systemctl enable failed"
systemctl restart vela-npu-setup.service || fail "vela-npu-setup.service failed (journalctl -u vela-npu-setup)"
# The daemon checks its graphs when it starts; when both graph sets give wrong results it ends with exit code 4 ("FAIL graph set: NONE")
# and does not come back: a unit whose NPU computes wrongly. That is not an install error: Vela runs FSR 4 on the GPU there.
npu_exit4() { systemctl show -p ExecMainStatus $UNIT 2>/dev/null | grep -qx "ExecMainStatus=4" || journalctl -b -u $UNIT --no-pager 2>/dev/null | grep -q "FAIL graph set: NONE"; }
npu_off() {
  say ""
  say "============================================================"
  say "Install: OK (your system is fine)"
  say "NPU: disabled on this device (startup self-check failed)"
  say "Vela will automatically run FSR 4 on the GPU instead."
  say "============================================================"
  if [ "$CHIP" = SM8750 ]; then
    say "Details: journalctl -u vela-npu.service -n 20 --no-pager (SM8750 tracking: issue #7)"
  else
    say "Optional diagnostic: https://github.com/zrprod9-cmyk/vela/releases/tag/npu-rp6-test8 (issue #2)"
  fi
  say "To remove Vela NPU: uninstall-vela-npu.sh (with sudo)"
  exit 3
}
# Stop OS-provided cdsprpcd.service (armadaOS PR #1035+) before starting vela-npu-listener.service to avoid AEE_EITEMBUSY (exit 32).
systemctl stop cdsprpcd.service 2>/dev/null || true
n=0; while pgrep -x cdsprpcd >/dev/null 2>&1 && [ $n -lt 5 ]; do sleep 1; n=$((n + 1)); done
if ! systemctl restart $UNIT 2>/dev/null; then
  npu_exit4 && { rm -rf "$BACKUP_DIR" 2>/dev/null || true; HAVE_BACKUP=0; npu_off; }
  # Retry once if OS cdsprpcd.service respawned and caused AEE_EITEMBUSY
  if journalctl -b -u vela-npu-listener.service -u $UNIT --no-pager -n 15 2>/dev/null | grep -qiE "eitembusy|exit.*32|cdsprpcd"; then
    say "  retrying $UNIT after stopping cdsprpcd.service..."
    systemctl stop cdsprpcd.service 2>/dev/null || true
    sleep 1
    systemctl restart $UNIT 2>/dev/null || { npu_exit4 && { rm -rf "$BACKUP_DIR" 2>/dev/null || true; HAVE_BACKUP=0; npu_off; }; fail "$UNIT did not start (journalctl -b -u $UNIT -u vela-npu-listener)"; }
  else
    fail "$UNIT did not start (journalctl -b -u $UNIT -u vela-npu-listener)"
  fi
fi
sleep 3
[ "$(systemctl is-active $UNIT)" = active ] || ! npu_exit4 || { rm -rf "$BACKUP_DIR" 2>/dev/null || true; HAVE_BACKUP=0; npu_off; }

say "== 6. check every graph with a fixed input (each one is loaded in turn)"
bad=0; nohash=0
for g in $GRAPHS; do s=fsr4npud_$g; w=$(echo "$WANT" | sed -n "s/^$s //p")
  o=$(runuser -u "$USER_NAME" -- /usr/lib64/vela-npu/fsr4npu-check --name "$s" --runs 20 2>&1) || true
  h=$(echo "$o" | grep -oE 'output hash [0-9a-f]+' | cut -d' ' -f3)
  up=$(systemctl is-active "$UNIT")
  if [ "$up" = active ] && echo "$o" | grep -q "RESULT OK" && [ -n "$w" ] && [ "$h" = "$w" ]; then say "  ok $g"
  elif { [ "$CHIP" = SM8750 ] || [ "$CHIP" = SM8850 ]; } && [ "$up" = active ] && echo "$o" | grep -q "backend qnn (NPU)" && [ -n "$h" ] && ! echo "$o" | grep -q "^FAIL"; then
    # the HTP v79 of the Snapdragon 8 Elite computes the graphs with small run-to-run rounding noise (measured on an
    # Odin 3: within about 40 dB of the simulator output), so its output hash cannot match a fixed value
    say "  ok $g (runs on the NPU; results are not bit-exact on this chip, which is expected)"
  elif [ "$up" = active ] && [ -z "$w" ] && echo "$o" | grep -q "RESULT OK" && echo "$o" | grep -q "backend qnn (NPU)"; then
    # a graph with no measured hash yet: it must run on the NPU and repeat its own output
    say "  ok $g (runs on the NPU, hash $h, no reference hash)"; nohash=$((nohash + 1))
  else say "  FAILED $g (service $up, hash ${h:-none}, expected ${w:-any})"; bad=$((bad + 1)); fi
done
if [ "$CHIP" = SM8550 ] || [ "$CHIP" = SM8650 ]; then
  say "  ANF graph families (Adreno Neural Fusion, Qualcomm; a family loads on its first use, so a check is tried again for a few seconds)"
  ANF_FILE="$USER_HOME/.local/share/vela/npu_anf_check"; ANF_TXT="chip $CHIP
package $VER"
  for g in $ANF_GRAPHS; do s=fsr4npud_$g; w=$(echo "$WANT_ANF" | sed -n "s/^$s //p"); ok=0; tries=0; h=""
    while [ $tries -lt 6 ]; do tries=$((tries + 1))
      o=$(runuser -u "$USER_NAME" -- /usr/lib64/vela-npu/fsr4npu-check --name "$s" --runs 20 2>&1) || true
      h=$(echo "$o" | grep -oE 'output hash [0-9a-f]+' | cut -d' ' -f3)
      if [ "$(systemctl is-active "$UNIT")" = active ] && echo "$o" | grep -q "RESULT OK" && [ -n "$w" ] && [ "$h" = "$w" ]; then ok=1; break; fi
      sleep 1
    done
    if [ $ok = 1 ]; then say "  ok $g"; ANF_TXT="$ANF_TXT
$g ok $h"
    else say "  FAILED $g (service $(systemctl is-active "$UNIT"), hash ${h:-none}, expected $w)"; bad=$((bad + 1)); ANF_TXT="$ANF_TXT
$g FAILED ${h:-none}"; fi
  done
  # the Vela panel reads this file: on the Snapdragon 8 Gen 3 it offers ANF only when every family passed on this unit
  if mkdir -p "$(dirname "$ANF_FILE")" 2>/dev/null && printf '%s\n' "$ANF_TXT" > "$ANF_FILE" 2>/dev/null; then chown "$USER_NAME" "$(dirname "$ANF_FILE")" "$ANF_FILE" 2>/dev/null || true; fi
else say "  ANF graphs are not checked on $CHIP (Adreno Neural Fusion runs on the Snapdragon 8 Gen 2 and 8 Gen 3 only for now)"; fi
say "  Universal NPU Upscaler & AMD FSR 4.0.2 ML FrameGen graphs (on-demand QNN HTP)"
for g in cunny_m2x_540_d2s2 cunny_m2x_360_d2s2 cunny_m15x_720_d2s3 cunny_m2x_720_d2s2 cunny_m2x_800_d2s2 cunny_4x32_540_d2s2 cunny_8x32_540_d2s2 cunny4x32_m2x_600_d2s2 cunny8x32_m2x_600_d2s2 cunny4x32_m15x_800_d2s3 cunny8x32_m15x_800_d2s3 cunny4x32_m2x_720_d2s2 cunny8x32_m2x_720_d2s2 cunny4x32_m15x_720_d2s3 cunny8x32_m15x_720_d2s3 cunny_m15x_960_1712_d2s3 qsr_m2x_540_d2s2 qsr_m2x_360_d2s2 qsr_m15x_720_v2 sesr_m11_540_d2s2_fast mlfi_s3_320 mlfi_fused_320_w8a8 mlfi_fg2_192_s160_3lvl_u8 rife425_lite_288x160_pyr_gs16_b34 rife415_lite_288x160_pyr_gs16_b23 rife415_lite_256x160_pyr_gs16_b23 rife415_lite_224x128_pyr_gs16_b23; do s=fsr4npud_$g
  [ -e "/usr/lib64/vela-npu/$g.bin" ] || [ -e "/usr/lib64/vela-npu/v79/$g.bin" ] || [ -e "/usr/lib64/vela-npu/v81/$g.bin" ] || [ -e "/usr/lib64/vela-npu/packs/sr.wpack" ] || [ -e "/usr/lib64/vela-npu/packs/fg.wpack" ] || continue
  ok=0; tries=0; o=""
  while [ $tries -lt 3 ]; do tries=$((tries + 1))
    o=$(runuser -u "$USER_NAME" -- /usr/lib64/vela-npu/fsr4npu-check --name "$s" --runs 5 2>&1) || true
    up=$(systemctl is-active "$UNIT")
    if [ "$up" = active ] && echo "$o" | grep -q "backend qnn (NPU)" && ! echo "$o" | grep -q "^FAIL"; then ok=1; break; fi
    [ "$up" = active ] && echo "$o" | grep -qiE "timeout|timed out" || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    say "  ok $g (runs on the NPU)"
  else
    reason=$(echo "$o" | grep -m1 "^FAIL" || echo "$o" | tail -n 1)
    jlog=$(journalctl -b -u "$UNIT" --no-pager -n 15 2>/dev/null | grep -E "rc 0x|FAIL|failed|timeout|timed out" | tail -n 1 | sed 's/.*fsr4npud\[[0-9]*\]: *//')
    if { [ "$g" = "mlfi_fused_320_w8a8" ] || [ "$g" = "mlfi_fg2_192_s160_3lvl_u8" ] || [ "$g" = "rife425_lite_288x160_pyr_gs16_b34" ] || [ "$g" = "rife415_lite_288x160_pyr_gs16_b23" ] || [ "$g" = "rife415_lite_256x160_pyr_gs16_b23" ] || [ "$g" = "rife415_lite_224x128_pyr_gs16_b23" ]; } && { [ "$CHIP" = SM8750 ] || [ "$CHIP" = SM8850 ]; }; then
      say "  WARN $g (optional optical-flow FG skipped on experimental $CHIP; service $up${reason:+: $reason})"
      [ -n "$jlog" ] && say "       daemon log: $jlog"
    else
      say "  FAILED $g (service $up${reason:+: $reason})"
      [ -n "$jlog" ] && say "         daemon log: $jlog"
      bad=$((bad + 1))
    fi
  fi
done
[ $nohash = 0 ] || say "  $nohash graphs have no reference hash yet"
if [ $bad = 0 ]; then
  rm -rf "$BACKUP_DIR" 2>/dev/null || true
  HAVE_BACKUP=0
  say ""; say "Vela NPU: OK - all NPU graphs checked work. Start your game again; the Vela panel shows \"on the NPU\"."
  [ "$CHIP" = SM8750 ] && say "Snapdragon 8 Elite (SM8750) is experimental: please report how it runs."
  [ "$CHIP" = SM8850 ] && say "Snapdragon 8 Elite Gen 5 (SM8850) is experimental on armadaOS: please report how it runs."
  exit 0
fi
if [ "$HAVE_BACKUP" = 1 ]; then
  dump_diag
  rollback_sysext
fi
say ""; say "Vela NPU: FAILED - $bad of the NPU graphs checked do not work. Logs: journalctl -b -u $UNIT -u vela-npu-listener"
say "Reboot once and look at the Vela panel. To remove: uninstall-vela-npu.sh (with sudo)"
exit 2
