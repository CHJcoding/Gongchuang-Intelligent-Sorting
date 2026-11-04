
# -*- coding: utf-8 -*-
"""交叉校验自动标注框：模型框 vs HSV 前景分割框（IoU），并给出掩膜统计。

用法: python tools/qa_boxes.py --raw <raw> --labels <_auto/labels> [--limit 0]
输出: 每个类一行统计 + 逐张 flags（低 IoU / 框内不比框外更"有料"）
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

LABELS = ["LK", "SMT", "WLZ", "SLZ", "YZHU", "YZ", "BQ", "CUBE"]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def fg_box(img):
    """HSV 前景：高饱和 或 明显偏离背景亮的像素，取最大连通域外接框。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    bg_v = float(np.median(v))
    mask = ((s > 70) | (np.abs(v.astype(np.float32) - bg_v) > 45)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None, mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP], \
        stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
    if w * h < 300:
        return None, mask
    return (float(x), float(y), float(x + w), float(y + h)), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    raw, lab_root = Path(args.raw), Path(args.labels)

    report = {}
    for cls in LABELS:
        d = lab_root / cls
        files = sorted(d.glob("*.txt")) if d.is_dir() else []
        ious, s_in, s_out, flags = [], [], [], []
        for t in files:
            img = cv2.imread(str(raw / cls / (t.stem + ".jpg")))
            if img is None:
                continue
            H, W = img.shape[:2]
            parts = t.read_text().split()
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
            fb, mask = fg_box(img)
            if fb is not None:
                ious.append(iou(box, fb))
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            m = np.zeros((H, W), np.uint8)
            m[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 1
            vin, vout = hsv[:, :, 1][m > 0].mean(), hsv[:, :, 1][m == 0].mean()
            s_in.append(vin)
            s_out.append(vout)
            if fb is not None and iou(box, fb) < 0.30:
                flags.append({"file": str(t), "iou": round(iou(box, fb), 3)})
            elif vin < vout + 5:
                flags.append({"file": str(t), "iou": round(iou(box, fb), 3) if fb else None,
                              "sat_in": round(float(vin), 1), "sat_out": round(float(vout), 1)})
        report[cls] = {
            "n": len(files),
            "iou_med": round(float(np.median(ious)), 3) if ious else None,
            "iou_p10": round(float(np.percentile(ious, 10)), 3) if ious else None,
            "sat_in_med": round(float(np.median(s_in)), 1) if s_in else None,
            "sat_out_med": round(float(np.median(s_out)), 1) if s_out else None,
            "flags": len(flags),
            "flag_list": flags[:8],
        }
        print("%-5s n=%3d  IoU中位 %.2f  P10 %.2f  框内S %.0f / 框外S %.0f  可疑 %d"
              % (cls, len(files), report[cls]["iou_med"] or -1, report[cls]["iou_p10"] or -1,
                 report[cls]["sat_in_med"] or -1, report[cls]["sat_out_med"] or -1, len(flags)))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("写出", args.out)


if __name__ == "__main__":
    main()
