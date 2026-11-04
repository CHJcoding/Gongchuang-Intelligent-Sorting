
# -*- coding: utf-8 -*-
"""用现有模型给新采集的会话照片自动打框（类别取文件夹名），并出复核拼图。

每个类一个子目录（文件夹名 = 类别），一张图假定只有一个物料：
用 agnostic NMS 预测，取置信度最高的那个框，类别强制改成文件夹对应的类。
输出：
  <out>/labels/<CLASS>/<name>.txt   YOLO 格式
  <out>/review/<CLASS>_sheet.jpg    每类一张 5 列拼图（画框 + 置信度）
  <out>/report.json                 统计（缺框清单、类别与文件夹不一致清单）
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

LABELS = ["LK", "SMT", "WLZ", "SLZ", "YZHU", "YZ", "BQ", "CUBE"]


def draw(img, box, text, color=(0, 255, 0)):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, text, (x1 + 2, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def sheet(items, cols, cell, path):
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * cell[1], cols * cell[0], 3), 32, np.uint8)
    for k, (im, label, color) in enumerate(items):
        r, c = divmod(k, cols)
        im = cv2.resize(im, cell, interpolation=cv2.INTER_AREA)
        draw(im, (0, 0, cell[0] - 1, cell[1] - 1), label, color)
        canvas[r * cell[1]:(r + 1) * cell[1], c * cell[0]:(c + 1) * cell[0]] = im
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw 目录（下面每类一个子目录）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-sheets", type=int, default=40, help="每类拼图最多放几张")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    names = model.names
    report = {"weights": args.weights, "conf": args.conf,
              "classes": {}, "missing": [], "class_mismatch": [], "multi": []}

    for ci, cls in enumerate(LABELS):
        folder = src / cls
        if not folder.is_dir():
            report["classes"][cls] = {"images": 0, "labeled": 0, "note": "缺文件夹"}
            continue
        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        (out / "labels" / cls).mkdir(parents=True, exist_ok=True)
        items, stats, miss = [], Counter(), 0
        for i in range(0, len(files), args.batch):
            chunk = files[i:i + args.batch]
            res = model.predict([str(p) for p in chunk], imgsz=args.imgsz,
                                conf=args.conf, agnostic_nms=True, verbose=False)
            for path, r in zip(chunk, res):
                h, w = r.orig_shape
                boxes = r.boxes
                stem = path.stem
                if boxes is None or len(boxes) == 0:
                    miss += 1
                    report["missing"].append(str(path))
                    if len(items) < args.max_sheets:
                        im = cv2.imread(str(path))
                        items.append((im, cls + " NO-DET", (0, 0, 255)))
                    continue
                confs = boxes.conf.cpu().numpy()
                xyxy = boxes.xyxy.cpu().numpy()
                pred = boxes.cls.cpu().numpy().astype(int)
                k = int(np.argmax(confs))
                if len(boxes) > 1:
                    report["multi"].append(str(path))
                if names[pred[k]] != cls.lower() and names[pred[k]] != cls:
                    report["class_mismatch"].append(
                        {"file": str(path), "folder": cls, "pred": names[pred[k]],
                         "conf": float(confs[k])})
                stats[names[pred[k]]] += 1
                x1, y1, x2, y2 = xyxy[k]
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                (out / "labels" / cls / (stem + ".txt")).write_text(
                    "%d %.6f %.6f %.6f %.6f\n" % (ci, cx, cy, bw, bh), encoding="utf-8")
                if len(items) < args.max_sheets:
                    im = cv2.imread(str(path))
                    draw(im, (x1, y1, x2, y2), "%s %.2f->%s" % (cls, confs[k], names[pred[k]]))
                    items.append((im, cls + " #%d" % len(items), (0, 255, 0)))
        got = len(files) - miss
        report["classes"][cls] = {"images": len(files), "labeled": got, "missing": miss,
                                  "model_pred": dict(stats)}
        if items:
            sheet(items, 5, (256, 192), out / "review" / ("%s_sheet.jpg" % cls))
        print("%-5s 图 %3d  打框 %3d  缺 %3d  模型原判 %s"
              % (cls, len(files), got, miss, dict(stats.most_common(4))))

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = sum(v.get("images", 0) for v in report["classes"].values())
    lab = sum(v.get("labeled", 0) for v in report["classes"].values())
    print("合计 %d 张，打框 %d 张，缺 %d 张；类别与文件夹不一致 %d 张；多目标 %d 张"
          % (tot, lab, len(report["missing"]), len(report["class_mismatch"]), len(report["multi"])))


if __name__ == "__main__":
    main()
