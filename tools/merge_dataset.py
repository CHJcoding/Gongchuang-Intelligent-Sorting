
# -*- coding: utf-8 -*-
"""合并多个 YOLO 数据集为一个，按比例重新划分 train/val（保持文件名唯一前缀）。"""
import argparse, random, shutil
from collections import Counter
from pathlib import Path

NAMES = ["hollow_cube","tetrahedron","pentagonal_prism","triangular_prism",
         "cone","cylinder","hemisphere","cube"]

ap = argparse.ArgumentParser()
ap.add_argument("--src", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--val-ratio", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = Path(args.out)
if out.exists():
    shutil.rmtree(out)
for s in ("images/train","images/val","labels/train","labels/val"):
    (out / s).mkdir(parents=True, exist_ok=True)

items = []   # (img_path, label_path, tag)
for si, src in enumerate(args.src):
    sp = Path(src)
    for split in ("train", "val", "test"):
        idir, ldir = sp / "images" / split, sp / "labels" / split
        if not idir.is_dir():
            continue
        for img in sorted(idir.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = ldir / (img.stem + ".txt")
            items.append((img, lab if lab.exists() else None, "s%d" % si))
print("候选图片", len(items))

rng = random.Random(args.seed)
rng.shuffle(items)
n_val = int(round(len(items) * args.val_ratio))
counts = Counter()
for i, (img, lab, tag) in enumerate(items):
    split = "val" if i < n_val else "train"
    stem = "%s_%s" % (tag, img.stem)
    shutil.copy2(img, out / "images" / split / (stem + img.suffix.lower()))
    dst = out / "labels" / split / (stem + ".txt")
    if lab is None:
        dst.write_text("", encoding="utf-8")
        counts[split + "_empty"] += 1
    else:
        txt = lab.read_text(encoding="utf-8").strip()
        dst.write_text(txt + ("\n" if txt else ""), encoding="utf-8")
        counts[split + ("_box" if txt else "_empty")] += 1
        for line in txt.splitlines():
            counts["cls" + line.split()[0]] += 1

(out / "data.yaml").write_text(
    "path: %s\ntrain: images/train\nval: images/val\nnames:\n%s\n" % (
        out.as_posix(), "\n".join("  %d: %s" % (i, n) for i, n in enumerate(NAMES))),
    encoding="utf-8")
print("总计", dict(counts))
print("train 图片", len(list((out/"images/train").iterdir())),
      "val 图片", len(list((out/"images/val").iterdir())))
print("写出", out / "data.yaml")
