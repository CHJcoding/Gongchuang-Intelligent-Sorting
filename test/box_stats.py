
# -*- coding: utf-8 -*-
"""统计自动标注框的几何分布，判断是否符合"单物料 24mm 摆在料盘上"的物理预期。"""
import argparse
from pathlib import Path

import numpy as np

LABELS = ["LK", "SMT", "WLZ", "SLZ", "YZHU", "YZ", "BQ", "CUBE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=480)
    args = ap.parse_args()
    root = Path(args.labels)
    for cls in LABELS:
        d = root / cls
        files = sorted(d.glob("*.txt")) if d.is_dir() else []
        if not files:
            continue
        ws, hs, cxs, cys = [], [], [], []
        for t in files:
            p = t.read_text().split()
            _, cx, cy, bw, bh = [float(v) for v in p[:5]]
            ws.append(bw * args.w)
            hs.append(bh * args.h)
            cxs.append(cx * args.w)
            cys.append(cy * args.h)
        q = lambda a: np.percentile(np.array(a), [5, 50, 95]).round(0).astype(int)
        print("%-5s n=%3d  宽px %s  高px %s  中心u %s  中心v %s"
              % (cls, len(files), list(q(ws)), list(q(hs)), list(q(cxs)), list(q(cys))))


if __name__ == "__main__":
    main()
