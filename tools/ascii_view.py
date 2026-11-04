
# -*- coding: utf-8 -*-
"""把图片压成字符网格打印出来（无图像输入时用来看构图），并框出标注框。"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

RAMP = " .:-=+*#%@"


def render(img, box, cols=40):
    H, W = img.shape[:2]
    rows = max(1, int(cols * H / W * 0.5))
    small = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
    v = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    v = (v - v.min()) / max(1.0, v.max() - v.min())
    grid = [[RAMP[min(9, int(x * 10))] for x in row] for row in v]
    if box is not None:
        x1, y1, x2, y2 = box
        c1, c2 = int(x1 / W * cols), int(x2 / W * cols)
        r1, r2 = int(y1 / H * rows), int(y2 / H * rows)
        for c in range(max(0, c1), min(cols - 1, c2) + 1):
            grid[max(0, r1)][c] = "["
            grid[min(rows - 1, r2)][c] = "]"
        for r in range(max(0, r1), min(rows - 1, r2) + 1):
            grid[r][max(0, c1)] = "<"
            grid[r][min(cols - 1, c2)] = ">"
    return "\n".join("".join(row) for row in grid), (W, H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img")
    ap.add_argument("--label", default="")
    ap.add_argument("--cols", type=int, default=40)
    a = ap.parse_args()
    img = cv2.imread(a.img)
    H, W = img.shape[:2]
    box = None
    if a.label and Path(a.label).exists():
        p = Path(a.label).read_text().split()
        cx, cy, bw, bh = [float(v) for v in p[1:5]]
        box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
        print("label cls=%s box=(%.0f,%.0f,%.0f,%.0f)" % (p[0], *box))
    art, size = render(img, box, a.cols)
    print("size=%s" % (size,))
    print(art)


if __name__ == "__main__":
    main()
