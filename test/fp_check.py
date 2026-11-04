
# -*- coding: utf-8 -*-
"""空盘背景误检体检：在 negative 连拍上跑模型，看"稳定簇"判据会不会把误检当真目标。"""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_dataset import bursts_of, cluster
from ultralytics import YOLO

folder = Path(sys.argv[1]); weights = sys.argv[2]; conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
ratio = 0.6
model = YOLO(weights)
files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".jpg")
bursts = bursts_of(files)
print("帧 %d 连拍 %d" % (len(files), len(bursts)))
tot_frames = tot_stable_frames = 0; burst_with_stable = 0
for burst in bursts:
    res = model.predict([str(p) for p in burst], imgsz=640, conf=conf, agnostic_nms=True, verbose=False)
    dets = []
    for fi, r in enumerate(res):
        if r.boxes is None: continue
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            dets.append([fi, [float(v) for v in b], float(c)])
    cl = cluster(dets)
    need = max(2, int(round(ratio * len(burst))))
    good = [c for c in cl if len({i[0] for i in c["items"]}) >= need]
    frames_hit = len({i[0] for c in good for i in c["items"]})
    tot_frames += len(burst); tot_stable_frames += frames_hit
    burst_with_stable += 1 if good else 0
    print("  burst %-28s 帧%2d 候选%2d 稳定簇%2d 命中帧%2d" % (
        burst[0].name, len(burst), len(cl), len(good), frames_hit))
print("汇总：%d/%d 帧会被判成真目标；%d/%d 个连拍至少有一个稳定簇" % (
    tot_stable_frames, tot_frames, burst_with_stable, len(bursts)))
