"""在 ds_1032 的 val 上用标注真值评估：每类是否识别正确（逐框匹配）。"""
import glob, os, sys
import numpy as np
from ultralytics import YOLO

GC = "C:/Users/34559/Desktop/GC"
NAMES = ["hexagonal_prism","pentagonal_prism","triangular_prism","cylinder","cube","tetrahedron","cuboid","pentahedron","frustum","sphere"]
PT = sys.argv[1] if len(sys.argv) > 1 else GC + "/runs/v8s_1032/weights/best.pt"


def load_gt(txt):
    out = []
    for line in open(txt, encoding="utf-8-sig"):
        p = line.split()
        if len(p) >= 5:
            out.append((int(float(p[0])), *[float(v) for v in p[1:5]]))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2-x1), max(0.0, y2-y1)
    inter = iw*ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0


def main():
    m = YOLO(PT)
    img_dir = GC + "/ds_1032/images/val"
    lbl_dir = GC + "/ds_1032/labels/val"
    stat = {i: [0, 0, []] for i in range(8)}
    imgs = sorted(glob.glob(img_dir + "/*.jpg"))
    for f in imgs:
        stem = os.path.splitext(os.path.basename(f))[0]
        gt = load_gt(os.path.join(lbl_dir, stem + ".txt"))
        if not gt:
            continue
        img = __import__("cv2").imread(f)
        h, w = img.shape[:2]
        r = m.predict(img, conf=0.25, iou=0.45, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy()
        pc = r.boxes.cls.cpu().numpy().astype(int)
        pf = r.boxes.conf.cpu().numpy()
        for (gc, cx, cy, bw, bh) in gt:
            box = ((cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h)
            stat[gc][0] += 1
            best, bi = 0.0, -1
            for j in range(len(pb)):
                v = iou(box, pb[j])
                if v > best:
                    best, bi = v, j
            if best >= 0.5 and bi >= 0 and pc[bi] == gc:
                stat[gc][1] += 1
            else:
                got = ("无检测" if bi < 0 or best < 0.5
                       else "%s %.2f iou%.2f" % (NAMES[pc[bi]], pf[bi], best))
                stat[gc][2].append("%s→%s" % (stem, got))
    tot = cor = 0
    print("用 %s" % PT)
    for i in range(8):
        n, c, errs = stat[i]
        tot += n; cor += c
        if n == 0:
            print("  %-18s 无样本" % NAMES[i]); continue
            
        print("  %-18s %d/%d = %5.1f%%  %s" % (NAMES[i], c, n, 100.0*c/n,
              "" if not errs else "错: " + ", ".join(errs[:4])))
    print("总计 %d/%d = %.1f%%" % (cor, tot, 100.0*cor/max(1, tot)))


if __name__ == "__main__":
    main()