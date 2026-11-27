#!/usr/bin/env bash
set -euo pipefail
GC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$GC_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "[GC] $GC_ROOT"
"$PYTHON_BIN" --version
for item in plan_pc_h7 rdk/vision_sorter weights/10cls_1126b runs/v8s_9cls_pinyin_1126c; do
  test -e "$item" || { echo "缺少运行依赖: $item"; exit 2; }
done
"$PYTHON_BIN" - <<'PY'
import importlib
import sys
missing = []
for n in ("cv2", "numpy", "serial", "ultralytics", "torch", "pyorbbecsdk"):
    try:
        importlib.import_module(n)
        print("%-12s OK" % n)
    except Exception as exc:
        print("%-12s FAILED: %s" % (n, exc))
        missing.append(n)
if missing:
    print("Gemini Max SDK repair: bash plan_pc_h7/repair_gemini_sdk.sh")
    sys.exit(2)
PY
chmod +x plan_pc_h7/*.sh plan_pc_h7/ubuntu_bootstrap.sh
echo "下一步：./plan_pc_h7/0b_gemini_probe.sh"
echo "随后：./plan_pc_h7/0c_gemini_viewer.sh"
echo "分拣：./plan_pc_h7/4_run_sort.sh top"
