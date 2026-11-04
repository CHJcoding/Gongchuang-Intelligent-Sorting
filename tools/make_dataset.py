
# -*- coding: utf-8 -*-
"""把一次采集会话做成 YOLO 数据集：连拍一致性过滤 + 自动打框 + train/val 划分。

思路：同一场景连拍多帧（间隔 ~0.3s），真目标在连拍中位置稳定，误检会乱跳。
  1. 对每帧用现有模型跑 agnostic NMS，拿所有候选框；
  2. 按时间戳把同场景帧切成 burst；
  3. 在 burst 内做 IoU 聚类，保留出现在 >=ratio 帧里的簇 → 判定为真目标；
  4. 簇内取每帧自己的框（缺失则用簇中位数），类别强制取文件夹对应的类号；
  5. 没有稳定簇的帧不写标签（作为纯背景，计入报告）；
  6. negative 文件夹全部写成空标签（纯背景负样本）。

用法：
  python tools/make_dataset.py --raw <raw> --out <dataset> --weights <pt> [--val-ratio 0.15]
"""
import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

LABELS = ["LK", "SMT", "WLZ", "SLZ", "YZHU", "YZ", "BQ", "CUBE"]
IMGSZ = 640


def bursts_of(files, gap_ms=1500):
    """按文件名里的毫秒戳把连拍分组。"""
    out, cur, last = [], [], None
    for p in files:
        m = re.search(r"_(\d+)\.jpg$", p.name)
        ts = int(m.group(1)) if m else None
        if ts is None or last is None or (ts - last) <= gap_ms or ts < last:
            cur.append(p)
        else:
            out.append(cur)
            cur = [p]
        last = ts if ts is not None else last
    if cur:
        out.append(cur)
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cluster(dets, thr=0.5):
    """dets: [[frame_idx, box, conf], ...] → 簇列表（同簇框互相 IoU>=thr）。"""
    clusters = []
    for fi, box, conf in dets:
        for c in clusters:
            if iou(box, c["box"]) >= thr:
                c["items"].append((fi, box, conf))
                c["box"] = np.median([i[1] for i in c["items"]], axis=0)
                break
        else:
            clusters.append({"box": np.array(box, float), "items": [(fi, box, conf)]})
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--ratio", type=float, default=0.6, help="簇至少出现在 burst 的多少帧里")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sat", type=float, default=45.0,
                    help="框内饱和度中位下限，低于则判为背景误检（空盘背景实测 ~18-20）")
    ap.add_argument("--skip", default="", help="逗号分隔，跳过的类别（如 LK）")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    rng = np.random.default_rng(args.seed)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    report = {"weights": args.weights, "classes": {}, "bursts": {}}

    for ci, cls in enumerate(LABELS + ["negative"]):
        folder = raw / cls
        if cls in skip:
            report["classes"][cls] = {"images": 0, "note": "按 --skip 跳过"}
            print("%-8s 按 --skip 跳过" % cls)
            continue
        if not folder.is_dir():
            report["classes"][cls] = {"images": 0, "note": "缺文件夹"}
            continue
        files = sorted([p for p in folder.iterdir() if p.suffix.lower() == ".jpg"])
        bursts = bursts_of(files)
        label_of, stable, unstable, sat_drop = {}, 0, 0, []
        if cls == "negative":
            for p in files:
                label_of[p] = None
        else:
            for bi, burst in enumerate(bursts):
                res = model.predict([str(p) for p in burst], imgsz=IMGSZ, conf=args.conf,
                                    agnostic_nms=True, verbose=False)
                dets = []
                shapes = {}
                for fi, r in enumerate(res):
                    shapes[fi] = r.orig_shape
                    if r.boxes is None:
                        continue
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    cf = r.boxes.conf.cpu().numpy()
                    for b, c in zip(xyxy, cf):
                        dets.append([fi, [float(v) for v in b], float(c)])
                clusters = cluster(dets)
                need = max(2, int(round(args.ratio * len(burst))))
                good = [c for c in clusters if len({i[0] for i in c["items"]}) >= need]
                if not good:
                    for p in burst:
                        label_of[p] = None
                        unstable += 1
                    continue
                best = max(good, key=lambda c: (len({i[0] for i in c["items"]}),
                                                float(np.mean([i[2] for i in c["items"]]))))
                if cls != "negative" and args.min_sat > 0:
                    mid = burst[len(burst) // 2]
                    img = cv2.imread(str(mid))
                    x1, y1, x2, y2 = [int(round(v)) for v in best["box"]]
                    mx, my = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
                    roi = img[y1 + my:y2 - my, x1 + mx:x2 - mx]
                    sat = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1])) if roi.size else 0.0
                    if sat < args.min_sat:
                        for pf in burst:
                            label_of[pf] = None
                        unstable += len(burst)
                        sat_drop.append((mid.name, round(sat, 1)))
                        continue
                per_frame = {i[0]: i[1] for i in best["items"]}
                for fi, p in enumerate(burst):
                    h, w = shapes[fi]
                    b = per_frame.get(fi, best["box"])
                    label_of[p] = (ci, b, w, h)
                    stable += 1
        # 划分
        idx = rng.permutation(len(files))
        n_val = int(round(len(files) * args.val_ratio))
        val_set = {files[i] for i in idx[:n_val]}
        counts = Counter()
        for p in files:
            if label_of.get(p) is None and cls != "negative":
                counts["dropped"] += 1   # 找不到稳定目标 -> 整张丢弃，避免教模型"这里什么都没有"
                continue
            split = "val" if p in val_set else "train"
            shutil.copy2(p, out / "images" / split / (cls + "_" + p.name))
            lab = out / "labels" / split / (cls + "_" + p.stem + ".txt")
            lab.parent.mkdir(parents=True, exist_ok=True)
            item = label_of.get(p)
            if item is None:
                lab.write_text("", encoding="utf-8")
                counts[split + "_bg"] += 1
            else:
                c, b, w, h = item
                x1, y1, x2, y2 = b
                lab.write_text("%d %.6f %.6f %.6f %.6f\n" % (
                    c, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h,
                    (x2 - x1) / w, (y2 - y1) / h), encoding="utf-8")
                counts[split + "_box"] += 1
        report["classes"][cls] = {"images": len(files), "bursts": len(bursts),
                                  "stable": stable, "unstable": unstable,
                                  "sat_dropped_bursts": len(sat_drop),
                                  **{k: v for k, v in counts.items()}}
        print("%-8s 图 %3d  连拍 %2d  稳定 %3d  丢弃 %3d  饱和度剔除连拍 %d  train框 %d  val框 %d"
              % (cls, len(files), len(bursts), stable, unstable, len(sat_drop),
                 counts["train_box"], counts["val_box"]))

    names = "\n".join("  %d: %s" % (i, n) for i, n in enumerate(
        ["hollow_cube", "tetrahedron", "pentagonal_prism", "triangular_prism",
         "cone", "cylinder", "hemisphere", "cube"]))
    (out / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n%s\n" % (out.as_posix(), names),
        encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出", out / "data.yaml")


if __name__ == "__main__":
    main()
