#!/usr/bin/env bash
set -uo pipefail
TARGET="${1:-$HOME/GC_ubuntu_20261127/plan_pc_h7}"
LOG="$TARGET/gemini_diagnosis.txt"
exec > >(tee "$LOG") 2>&1
echo '=== USB and permissions ==='
id
lsusb -d 2bc5:
lsusb -t
for dev in /sys/bus/usb/devices/*; do
  [ -f "$dev/idVendor" ] || continue
  [ "$(cat "$dev/idVendor")" = 2bc5 ] || continue
  printf -v node '/dev/bus/usb/%03d/%03d' "$(cat "$dev/busnum")" "$(cat "$dev/devnum")"
  cat "$dev/idProduct"
  ls -l "$node"
  [ -r "$node" ] && echo 'read=yes' || echo 'read=no'
  [ -w "$node" ] && echo 'write=yes' || echo 'write=no'
  command -v fuser >/dev/null && fuser -v "$node"
done
echo '=== Existing camera processes ==='
ps -eo pid,args | grep -Ei 'astra|orbbec|openni|gemini|camera.*launch' | grep -v grep || true
echo '=== USB rules ==='
grep -RilE '2bc5|orbbec|openni' /etc/udev/rules.d /lib/udev/rules.d 2>/dev/null || true
echo '=== SDK enumeration ==='
if [ -f "$TARGET/gemini_env.sh" ]; then source "$TARGET/gemini_env.sh"; fi
python3 "$TARGET/gemini_probe.py"
echo '=== Existing camera packages ==='
if [ -f /opt/ros/humble/setup.bash ]; then
  set +u
  source /opt/ros/humble/setup.bash
  set -u
  ros2 pkg list | grep -Ei 'astra|orbbec|camera|openni' || true
fi
find "$HOME" -maxdepth 5 -type f \( -iname '*gemini*launch*' -o -iname '*astra*launch*' -o -name 'libOpenNI2.so*' -o -name 'libOrbbecSDK.so*' -o -name 'setup.bash' \) 2>/dev/null | head -80
echo "Log saved to $LOG"
