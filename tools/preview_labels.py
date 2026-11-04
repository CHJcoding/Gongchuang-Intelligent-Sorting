
# -*- coding: utf-8 -*-
"""把数据集里随机抽样的图连框一起拼成预览图，供人工快速核对自动标注质量。"""
import random, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

NAMES = ["hollow_cube","tetrahedron","pentagonal_prism","triangular_prism",
         "cone","cylinder","hemisphere","cube"]
ds = Path(sys.argv[1]); out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
per = 12; tile = (320, 240); cols = 4
bad = []

groups = defaultdict(list)
for lab in sorted((ds / "labels" / "train").glob("*.txt")):
    stem = lab.stem
    imgs = list((ds / "images" / "train").glob(stem + ".*"))
    if not imgs:
        continue
    txt = lab.read_text(encoding="utf-8").strip()
    key = "empty" if not txt else txt.split()[0]
    for line in txt.splitlines():
        p = line.split()
        if len(p) != 5:
            bad.append((lab.name, "字段数", line[:40])); continue
        c, x, y, w, h = int(p[0]), *map(float, p[1:])
        if c > 7 or not (0 < w <= 1 and 0 < h <= 1) or not (-0.01 <= x <= 1.01 and -0.01 <= y <= 1.01):
            bad.append((lab.name, "范围", line[:40]))
    groups[key].append((imgs[0], txt))

for key, items in sorted(groups.items()):
    pick = random.Random(0).sample(items, min(per, len(items)))
    rows = (len(pick) + cols - 1) // cols
    canvas = np.full((rows * tile[1], cols * tile[0], 3), 30, np.uint8)
    for i, (ip, txt) in enumerate(pick):
        img = cv2.imread(str(ip))
        H, W = img.shape[:2]
        for line in txt.splitlines():
            p = line.split()
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H)
            x2, y2 = int((x + w / 2) * W), int((y + h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, NAMES[c], (x1 + 2, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        thumb = cv2.resize(img, tile)
        r, cc = divmod(i, cols)
        canvas[r * tile[1]:(r + 1) * tile[1], cc * tile[0]:(cc + 1) * tile[0]] = thumb
    name = ("cls%s_%s" % (key, NAMES[int(key)])) if key != "empty" else "background"
    cv2.imwrite(str(out / (name + ".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("%-22s 图 %3d 抽样 %2d" % (name, len(items), len(pick)))
print("格式异常标签", len(bad), bad[:5])
