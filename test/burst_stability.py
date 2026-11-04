
# -*- coding: utf-8 -*-
"""看同一类里连续帧（同一场景连拍）的框是否稳定：稳=真目标，乱抖=误检。"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
for cls in sys.argv[2:]:
    d = root / cls
    files = sorted(d.glob("*.txt"))
    print("=== %s (%d) ===" % (cls, len(files)))
    prev = None
    line = []
    for t in files[:14]:
        p = t.read_text().split()
        cx, cy, bw, bh = [float(v) for v in p[1:5]]
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        if prev is not None:
            ax1, ay1, ax2, ay2 = [v * 640 if i % 2 == 0 else v * 480 for i, v in enumerate(prev)]
            bx1, by1, bx2, by2 = [v * 640 if i % 2 == 0 else v * 480 for i, v in enumerate(box)]
            ix = max(0, min(ax2, bx2) - max(ax1, bx1))
            iy = max(0, min(ay2, by2) - max(ay1, by1))
            inter = ix * iy
            ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            line.append("%.2f" % (inter / ua if ua > 0 else 0))
        prev = box
    print("  相邻帧 IoU: " + " ".join(line))
    cs = []
    for t in files[:14]:
        p = t.read_text().split()
        cs.append((float(p[1]) * 640, float(p[2]) * 480, float(p[3]) * 640, float(p[4]) * 480))
    a = np.array(cs)
    print("  宽 均值%.0f 标准差%.0f | 高 均值%.0f 标准差%.0f | 中心u 均值%.0f 标准差%.0f | 中心v 均值%.0f 标准差%.0f"
          % (a[:, 2].mean(), a[:, 2].std(), a[:, 3].mean(), a[:, 3].std(),
             a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 1].std()))
