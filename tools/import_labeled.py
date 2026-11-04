#!/usr/bin/env python3
"""把 labelimg 手工标的 LK 图并进现有数据集，生成新数据集目录（默认 ds_1032）。

约定：--src 下放 图片 + 同名 .txt（labelimg 的 YOLO 格式：cls cx cy w h 归一化）。
所有框的类别都会强制成 --class-id（默认 0 = hollow_cube/LK）——这一批只拍一种料，
labelimg 的 classes.txt 里编成几号都不影响结果。

用法：
  python tools/import_labeled.py --src C:/Users/34559/Desktop/GC/lk_raw --dry-run
  python tools/import_labeled.py --src C:/Users/34559/Desktop/GC/lk_raw
"""
import argparse, glob, os, random, shutil, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 控制台别把中文变问号
except Exception:
    pass

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
GC = "C:/Users/34559/Desktop/GC"


def read_yolo(txt):
    boxes, problems = [], []
    with open(txt, "r", encoding="utf-8-sig", errors="ignore") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                problems.append("第%d行字段数=%d" % (ln, len(parts)))
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            except ValueError:
                problems.append("第%d行不是数字" % ln)
                continue
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                problems.append("第%d行中心越界(%.3f,%.3f)" % (ln, cx, cy))
                continue
            if bw <= 0.002 or bh <= 0.002:
                problems.append("第%d行框太小(%.4f,%.4f)" % (ln, bw, bh))
                continue
            if bw > 1.0 or bh > 1.0:
                problems.append("第%d行框超过整图(%.3f,%.3f)" % (ln, bw, bh))
                continue
            boxes.append((cls, cx, cy, bw, bh))
    return boxes, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--base", default=GC + "/ds_1031")
    ap.add_argument("--out", default=GC + "/ds_1032")
    ap.add_argument("--class-id", type=int, default=0)
    ap.add_argument("--class-name", default="hollow_cube")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        print("找不到 --src 目录: %s" % args.src)
        return 2

    import cv2
    imgs = [f for f in sorted(glob.glob(os.path.join(args.src, "*")))
            if f.lower().endswith(IMG_EXT)]
    print("发现图片 %d 张" % len(imgs))
    if not imgs:
        print("目录里没有图片（支持 %s）" % ", ".join(IMG_EXT))
        return 2

    good, bad, warn = [], [], []
    cls_seen = {}
    for f in imgs:
        txt = os.path.splitext(f)[0] + ".txt"
        if not os.path.exists(txt):
            bad.append((os.path.basename(f), "没有同名 txt"))
            continue
        img = cv2.imread(f)
        if img is None:
            bad.append((os.path.basename(f), "图片读不出来"))
            continue
        boxes, problems = read_yolo(txt)
        for b in boxes:
            cls_seen[b[0]] = cls_seen.get(b[0], 0) + 1
        if problems:
            if not boxes:
                bad.append((os.path.basename(f), "全部框非法: " + "; ".join(problems[:3])))
            else:
                warn.append((os.path.basename(f), "丢了 %d 个非法框: %s"
                             % (len(problems), "; ".join(problems[:3]))))
            if not boxes:
                continue
        if not boxes and not problems:
            warn.append((os.path.basename(f), "txt 是空的 → 当负样本（没有框）"))
        good.append((f, img.shape[1], img.shape[0], boxes))

    n_box = sum(len(g[3]) for g in good)
    print("可用图片 %d 张 / 框 %d 个 | 不合格 %d | 有告警 %d"
          % (len(good), n_box, len(bad), len(warn)))
    if cls_seen:
        print("labelimg 里的类别号: %s → 全部强制成 %d(%s)"
              % (cls_seen, args.class_id, args.class_name))
    for name, why in bad[:10]:
        print("  [不合格] %s: %s" % (name, why))
    for name, why in warn[:10]:
        print("  [告警]   %s: %s" % (name, why))
    if bad:
        print("有不合格的图，先修掉再合并")
        return 1
    if not good:
        print("没有可用的标注")
        return 1
    if args.dry_run:
        print("[dry-run] 没有写任何文件")
        return 0

    if not os.path.isdir(args.base):
        print("基准数据集不存在: %s" % args.base)
        return 2
    if os.path.exists(args.out):
        print("输出目录已存在，先删掉或换 --out: %s" % args.out)
        return 2

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(args.out, sub, split), exist_ok=True)
    n_copy = 0
    for sub in ("images", "labels"):
        for split in ("train", "val"):
            src = os.path.join(args.base, sub, split)
            if not os.path.isdir(src):
                continue
            for f in os.listdir(src):
                shutil.copy2(os.path.join(src, f), os.path.join(args.out, sub, split, f))
                n_copy += 1
    print("已复制基准数据集文件 %d 个" % n_copy)

    random.seed(args.seed)
    random.shuffle(good)
    n_val = max(1, int(round(len(good) * args.val_ratio))) if len(good) > 3 else 0
    for i, (f, w, h, boxes) in enumerate(good):
        split = "val" if i < n_val else "train"
        stem = "LK_new_%04d" % i
        shutil.copy2(f, os.path.join(args.out, "images", split, stem + ".jpg"))
        with open(os.path.join(args.out, "labels", split, stem + ".txt"),
                  "w", encoding="utf-8") as fo:
            for (_c, cx, cy, bw, bh) in boxes:
                fo.write("%d %.6f %.6f %.6f %.6f\n" % (args.class_id, cx, cy, bw, bh))
    print("新增 LK: train %d / val %d" % (len(good) - n_val, n_val))

    names = []
    for line in open(os.path.join(args.base, "data.yaml"), encoding="utf-8"):
        if line.startswith("  ") and ":" in line:
            names.append(line.rstrip())
    if not names:
        names = ["  %d: %s" % (i, n) for i, n in enumerate(
            ["hollow_cube", "tetrahedron", "pentagonal_prism", "triangular_prism",
             "cone", "cylinder", "hemisphere", "cube"])]
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as fo:
        fo.write("path: %s\n" % args.out)
        fo.write("train: images/train\nval: images/val\nnames:\n")
        fo.write("\n".join(names) + "\n")
    print("data.yaml 已写: %s" % os.path.join(args.out, "data.yaml"))
    print("")
    print("下一步重训：")
    print("  & \"D:/yolo/envs/yolo/python.exe\" tools/train_1032.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())