#!/bin/sh
# Removes the Vela NPU system part (install-vela-npu.sh). Needs sudo once. Vela then runs FSR 4 on the GPU.
#   curl -fsSL https://github.com/zrprod9-cmyk/vela/releases/download/v0.8.21/uninstall-vela-npu.sh | sudo sh
set -u
UNIT=vela-npu.service
# Older packages: one unit per graph, or on-demand slots.
OLD_UNITS="vela-npu@nf4_exact.service vela-npu@nf4_k1h.service vela-npu@nf4_k1h_360.service vela-npu@nf4_k1h_450.service vela-npu@nf4up_k1h.service vela-npu@nf4up_k1h_450.service vela-npu@nf4up_k1h_360.service vela-npu-up.service"
[ "$(id -u)" = 0 ] || { echo "Vela NPU uninstall: FAILED - run it with sudo"; exit 1; }
echo "== stop and disable the Vela NPU services"
systemctl stop $UNIT $OLD_UNITS "vela-npu@*.service" "vela-npu-slot@*.service" "vela-npu-slot@*.socket" vela-npu-boot.service vela-npu-listener.service vela-npu-setup.service 2>/dev/null || true
n=0; while pgrep -x cdsprpcd >/dev/null 2>&1 && [ $n -lt 5 ]; do sleep 1; n=$((n + 1)); done
systemctl disable $UNIT $OLD_UNITS "vela-npu-slot@*.socket" vela-npu-boot.service >/dev/null 2>&1 || true
rm -f /etc/systemd/system/vela-npu-boot.service /etc/sudoers.d/vela-npu-update /var/lib/vela-npu/vela-npu-update.sh
rm -rf /var/lib/vela-npu/.stage
rmdir /var/lib/vela-npu 2>/dev/null || true
echo "== remove the two extensions (only the files the installer wrote)"
rm -f /var/lib/extensions/armada-vela-npu.raw /var/lib/extensions/armada-vela-npu.raw.new
cd /var/lib/extensions/armada-vela-npu-qnn 2>/dev/null && {
  rm -f usr/lib64/vela-npu/libQnnHtp.so usr/lib64/vela-npu/libQnnHtpV73Stub.so usr/lib64/vela-npu/libQnnSystem.so \
        usr/lib/rfsa/adsp/libQnnHtpV73Skel.so usr/lib/rfsa/adsp/libQairtHtpV73Skel.so usr/lib/rfsa/adsp/libQnnHtpV73.so \
        usr/lib/rfsa/adsp/fastrpc_shell_unsigned_3 usr/lib/rfsa/adsp/libc++.so.1 usr/lib/rfsa/adsp/libc++abi.so.1 \
        usr/lib/extension-release.d/extension-release.armada-vela-npu-qnn
  rmdir usr/lib64/vela-npu usr/lib64 usr/lib/rfsa/adsp usr/lib/rfsa usr/lib/extension-release.d usr/lib usr 2>/dev/null
  cd / && rmdir /var/lib/extensions/armada-vela-npu-qnn 2>/dev/null; }
cd /
systemd-sysext refresh
systemctl daemon-reload
udevadm control --reload
udevadm trigger --action=add --settle --subsystem-match=misc --sysname-match=fastrpc-cdsp 2>/dev/null || true
udevadm trigger --action=add --settle --subsystem-match=dma_heap --sysname-match=system 2>/dev/null || true
if systemctl cat cdsprpcd.service >/dev/null 2>&1; then
  systemctl reset-failed cdsprpcd.service 2>/dev/null || true
  systemctl start cdsprpcd.service 2>/dev/null || true
fi
if [ -e /var/lib/extensions/armada-vela-npu.raw ] || [ -e /var/lib/extensions/armada-vela-npu-qnn ] || systemd-sysext status | grep -q armada-vela-npu; then
  echo "Vela NPU uninstall: FAILED - something is left (ls /var/lib/extensions; systemd-sysext status)"; exit 2
fi
if [ "$(systemctl is-active cdsprpcd.service 2>/dev/null)" = active ]; then
  echo "Vela NPU uninstall: OK - removed; OS cdsprpcd.service is active (no reboot needed)."
else
  echo "Vela NPU uninstall: OK - removed. /dev/fastrpc-cdsp goes back to root-only at the next reboot."
fi
