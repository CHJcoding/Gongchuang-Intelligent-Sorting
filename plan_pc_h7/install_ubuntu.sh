#!/usr/bin/env bash
set -euo pipefail

# 从 VMware HGFS 共享目录复制到 Ubuntu 本地磁盘，避免 OpenCV/SDK 受共享目录权限影响。
SRC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_ROOT="${1:-$HOME/GC_ubuntu_20261127}"
mkdir -p "$DEST_ROOT"
if [ "$(readlink -f "$SRC_ROOT")" = "$(readlink -f "$DEST_ROOT")" ]; then
  echo "目标就是源目录，无需复制：$DEST_ROOT"
  exit 0
fi

for item in plan_pc_h7 rdk weights runs; do
  if [ -e "$SRC_ROOT/$item" ]; then
    mkdir -p "$DEST_ROOT/$item"
    cp -a "$SRC_ROOT/$item"/. "$DEST_ROOT/$item"/
  else
    echo "警告：共享目录缺少 $item，跳过"
  fi
done
for item in camera_intrinsic.json camera_intrinsic_near.json camera_intrinsic_top.json \
            hand_eye_near.json hand_eye_top.json; do
  [ -e "$SRC_ROOT/$item" ] && cp -a "$SRC_ROOT/$item" "$DEST_ROOT/"
done
chmod +x "$DEST_ROOT"/plan_pc_h7/*.sh "$DEST_ROOT"/plan_pc_h7/*.py 2>/dev/null || true
echo "已复制到：$DEST_ROOT"
echo "下一步：cd $DEST_ROOT && bash plan_pc_h7/ubuntu_bootstrap.sh"
