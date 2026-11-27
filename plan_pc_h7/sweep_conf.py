# -*- coding: utf-8 -*-
"""置信度扫描：为什么"只能识别出圆柱"——用数据说话，不猜。

同一个模型、同一批图，把检出按置信度分档统计每个类别的数量。
如果圆柱在 0.6 以上还有一堆、别的类别只有 0.1~0.3，那问题就是**门槛太高/模型对那几类确实没信心**；
如果所有类别都在 0.1 以下（含圆柱），那是**域偏移**（训练图和现场画面不像）。

用法：
    # 拿现场拍的照片（目录）
    python sweep_conf.py --dir C:\\some\\photos
    # 直接开电脑上的相机
    python sweep_conf.py --camera 0 --frames 30
    # 也可以指定权重
    python sweep_conf.py --dir ... --weights C:\\...\\gc_10cls_1126b.pt

输出：一张表，行=类别，列=各置信度门槛下的检出数。
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.dirname(HERE)
DEFAULT_W = os.path.join(GC, "weights", "10cls_1126b", "gc_10cls_1126b.pt")
THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.60, 0.80]
PROBE_CONF = 0.05          # 先按很低的门槛全部拿出来，再自己分档


def setup_console():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def iter_images(d):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(d, "**", e), recursive=True))
    return sorted(files)


def main():
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_W)
    ap.add_argument("--dir", default=None, help="图片目录（递归）")
    ap.add_argument("--camera", type=int, default=None, help="相机序号，如 0")
    ap.add_argument("--frames", type=int, default=30, help="相机模式取多少帧")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="最多看几张图（0=全部）")
    args = ap.parse_args()

    from ultralytics import YOLO
    m = YOLO(args.weights)
    names = list(m.names.values())
    print("权重 %s" % args.weights)
    print("类别 %d：%s" % (len(names), names))

    stats = {n: {t: 0 for t in THRESHOLDS} for n in names}
    frames = []

    if args.dir:
        files = iter_images(args.dir)
        if args.limit:
            files = files[:args.limit]
        print("图片目录 %s（%d 张）" % (args.dir, len(files)))
        frames = files
        source_desc = "图片"
    elif args.camera is not None:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("✗ 打不开相机 %d" % args.camera)
            return 2
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        imgs = []
        for _ in range(max(args.frames, 1)):
            ok, frame = cap.read()
            if ok and frame is not None:
                imgs.append(frame)
        cap.release()
        print("相机 %d 取到 %d 帧" % (args.camera, len(imgs)))
        frames = imgs
        source_desc = "相机"
    else:
        print("要给出 --dir 或 --camera")
        return 2

    if not frames:
        print("✗ 没有可用画面")
        return 2

    n_shot = 0
    for f in frames:
        if isinstance(f, str):
            img = cv2.imread(f)
            if img is None:
                continue
        else:
            img = f
        r = m.predict(img, imgsz=args.imgsz, conf=PROBE_CONF, verbose=False)[0]
        n_shot += 1
        if len(r.boxes) == 0:
            continue
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for c, p in zip(clss, confs):
            nm = names[c]
            for t in THRESHOLDS:
                if p >= t:
                    stats[nm][t] += 1

    print("-" * 74)
    print("%s：共 %d 帧，探底门槛 %.2f" % (source_desc, n_shot, PROBE_CONF))
    header = "%-8s" % "类别" + "".join("%8s" % ("≥%.2f" % t) for t in THRESHOLDS)
    print(header)
    print("-" * 74)
    total = {t: 0 for t in THRESHOLDS}
    for nm in names:
        row = stats[nm]
        if all(v == 0 for v in row.values()):
            print("%-8s%8s%s" % (nm, "0", "        " * (len(THRESHOLDS) - 1)))
            continue
        print("%-8s" % nm + "".join("%8d" % row[t] for t in THRESHOLDS))
        for t in THRESHOLDS:
            total[t] += row[t]
    print("-" * 74)
    print("%-8s" % "合计" + "".join("%8d" % total[t] for t in THRESHOLDS))

    # ---- 结论 ----
    print("-" * 74)
    hi = total[0.60]
    mid = total[0.30]
    low = total[0.10]
    if n_shot == 0:
        print("没有可用帧")
    elif low == 0:
        print("结论：连 0.10 门槛都一个都没检出 → **域偏移**（训练图和现场画面不像）。")
        print("      需要拿现场图微调，而不是调门槛。")
    elif hi == 0:
        print("结论：0.60 以上一个都没有，但 0.10 有 %d 个 → **门槛定得太高**，或模型没信心。" % low)
        print("      把 CONF_THRES 降到 0.25~0.35 先跑起来看效果。")
    elif hi < mid * 0.5:
        print("结论：0.60 以上只剩 %d 个，0.30 有 %d 个 → 大部分检出被门槛砍掉了。" % (hi, mid))
        print("      典型表现就是「只认得出个别类别」。先把门槛降到 0.30，再看是哪几类弱。")
    else:
        print("结论：0.60 以上有 %d 个（0.10 有 %d 个）→ 门槛不是主要问题。" % (hi, low))
        print("      如果仍然「只识别某几类」，那就是模型对该类本身弱（样本少/域偏移），要补数据。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
