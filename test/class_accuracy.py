
# -*- coding: utf-8 -*-
"""按文件夹真值统计模型分类正确率：文件名形如 s0_<FOLDER>_00001_xxx.jpg。"""
import sys, re
from collections import Counter, defaultdict
from pathlib import Path
from ultralytics import YOLO

names = ["hexagonal_prism","pentagonal_prism","triangular_prism","cylinder",
         "cube","tetrahedron","cuboid","pentahedron","frustum","sphere"]
fold = {"LK":0,"SMT":1,"WLZ":2,"SLZ":3,"YZHU":4,"YZ":5,"BQ":6,"CUBE":7}
ds = Path(sys.argv[1]); split = sys.argv[2]
for w in sys.argv[3:]:
    model = YOLO(w)
    ok = bad = miss = 0
    per = defaultdict(lambda: [0, 0])
    wrong = Counter()
    imgs = sorted((ds / "images" / split).glob("s0_*.jpg"))
    res = model.predict([str(p) for p in imgs], imgsz=640, conf=0.4, verbose=False)
    for p, r in zip(imgs, res):
        m = re.match(r"s0_([A-Z]+)_", p.name)
        if not m or m.group(1) not in fold:
            continue
        truth = fold[m.group(1)]
        per[m.group(1)][1] += 1
        if r.boxes is None or len(r.boxes) == 0:
            miss += 1
            continue
        k = int(r.boxes.conf.argmax())
        pred = int(r.boxes.cls[k])
        if pred == truth:
            ok += 1; per[m.group(1)][0] += 1
        else:
            bad += 1; wrong["%s->%s" % (m.group(1), names[pred])] += 1
    tot = ok + bad
    print("%s 图 %d 有框 %d 分类正确 %d (%.1f%%) 错 %d 无框 %d" % (
        Path(w).parent.parent.name, tot + miss, tot,
        ok, 100.0 * ok / max(tot, 1), bad, miss))
    print("   各类: " + " ".join("%s %d/%d" % (k, v[0], v[1]) for k, v in sorted(per.items())))
    print("   主要错法: " + ", ".join("%s×%d" % (k, v) for k, v in wrong.most_common(5)))
