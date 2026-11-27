#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HSV 颜色阈值标定（PC 端，对着真实相机标）。

为什么需要它：板端那套 COLOR_RANGES_HSV 是照着板载相机（brightness=50 /
saturation=60 / 曝光 900）调的，换到 PC 相机、换房间灯光、换物料批次，
同一块绿料的 S 中位数可能从 39 跳到 160 —— 阈值不重标就会"一半判不出"。

三种用法：

  1. 交互标定（最常用，要窗口）
     python pc/hsv_calib.py                       # 用 pc_config 里的相机
     python pc/hsv_calib.py --replay 某目录        # 用现成图片冒充相机
     操作：鼠标拖一个框圈住物料 → 按颜色键(0~9) → 累加样本；按 s 保存。
           或者按 a 进入"自动框选"：YOLO 画出框，把鼠标移到框上按颜色键即可。

  2. 批量标定（没有窗口也能跑，按颜色分目录）
     python pc/hsv_calib.py --batch C:/data/hsv/    # 目录下 green/ red/ ... 子目录

  3. 校验现有阈值
     python pc/hsv_calib.py --check C:/data/hsv/    # 每种颜色召回了多少

结果写到 pc/hsv_config.json，并把可直接粘贴的片段打印出来；
加 --apply 会顺手改写 pc/pc_config.py 里的 COLOR_RANGES_OVERRIDE。

颜色键：0红 1橙 2黄 3绿 4棕 5蓝 6紫 7粉 8黑 9白
"""

import argparse
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GC_ROOT, "rdk", "vision_sorter"))
sys.path.insert(0, os.path.join(GC_ROOT, "tools"))

import cv2  # noqa: E402

import pc_config as PC  # noqa: E402
import config as C  # noqa: E402
import hsv_calib as HC  # noqa: E402   # 复用板端那份 suggest/conflicts/snippet 逻辑

# 颜色键顺序，和 STM32 表一致
KEYS = ["red", "orange", "yellow", "green", "brown",
        "blue", "purple", "pink", "black", "white"]
KEY2COLOR = {ord(str(i)): name for i, name in enumerate(KEYS)}
COLOR2KEY = {name: str(i) for i, name in enumerate(KEYS)}
OUT_JSON = os.path.join(HERE, "hsv_config.json")
OUT_TXT = os.path.join(HERE, "hsv_config.txt")


def collect_pixels_pc(data_dir, ratio=0.40, min_s=0, min_v=0):
    """同 HC.collect_pixels，但多一步"剔除与背景同色"的像素。

    多这一步的原因：物料中心的 ROI 里必然带一圈桌面/白纸，
    灰色桌面的 H 是 0、S 是 0，会把绿色/红色的 H 区间拉成 [31,167] 这种废值。
    """
    colors = {}
    for name in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, name)
        if not os.path.isdir(d):
            continue
        files = [f for f in sorted(os.listdir(d))
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not files:
            print("[跳过] %s：没有图片" % name)
            continue
        chunks = []
        for f in files:
            img = cv2.imread(os.path.join(d, f))
            if img is None:
                print("[警告] 读不了 %s/%s" % (name, f))
                continue
            h, w = img.shape[:2]
            rh, rw = int(h * ratio), int(w * ratio)
            y0, x0 = (h - rh) // 2, (w - rw) // 2
            box = (x0, y0, x0 + rw, y0 + rh)
            px = pixels_in_box(img, box, shrink=0.0, min_s=min_s, min_v=min_v)
            if px is not None and len(px):
                chunks.append(px)
        if chunks:
            arr = np.vstack(chunks)
            colors[name] = arr
            print("[读取] %-8s %2d 张，%7d 像素（已剔背景）"
                  % (name, len(files), len(arr)))
        else:
            print("[跳过] %s：没有可用像素" % name)
    return colors


def circ_range_pc(h, cover=0.98, margin=2, min_bin_frac=0.002):
    """圆形色相区间：找"最长的空档"，剩下的弧就是区间。

    为什么不用 tools/hsv_calib.py 里那个：纯红物料在 H≈0 时噪声会把像素
    打散到 0 和 179 两端，那个实现在这种"骑在 0° 上"的分布上会返回 (1,1)，
    也就是只认 1° —— 实测红色召回直接从 99% 掉到 20%。

    做法：按 1° 直方图统计，把占比低于 `min_bin_frac` 的 bin 当噪声，
    找最长连续空档，弧 = 空档的补集；两端再加 margin 并保证覆盖率 ≥ cover。
    """
    h = np.asarray(h).astype(np.int32) % 180
    n = len(h)
    if n == 0:
        return (0, 179, False)
    hist = np.bincount(h, minlength=180).astype(np.int64)
    occ = hist >= max(1.0, min_bin_frac * n)
    if not occ.any():
        return (0, 179, False)
    start = int(np.flatnonzero(occ)[0])
    occ2 = np.roll(occ, -start)                  # occ2[0] 一定被占用

    best_len, best_end, cur = 0, -1, 0
    for i in range(1, 181):
        if not occ2[i % 180]:
            cur += 1
            if cur > best_len:
                best_len, best_end = cur, i
        else:
            cur = 0
    if best_len == 0:                            # 没有空档 = 全环
        return (0, 179, False)

    lo = (best_end + 1 + start) % 180            # 空档之后第一个占用
    hi = (best_end - best_len + start) % 180     # 空档之前最后一个占用

    # 两端外扩 margin，直到覆盖率达到 cover（物料边缘像素本来就会掉）
    def _cover(lo_, hi_, wrapped_):
        if wrapped_:
            m = (h >= lo_) | (h <= hi_)
        else:
            m = (h >= lo_) & (h <= hi_)
        return float(m.mean()), int(m.sum())

    arc = (hi - lo) % 180 + 1
    for _ in range(90):
        cov, _cnt = _cover(lo, hi, lo > hi)
        if cov >= cover or arc >= 180:
            break
        lo = (lo - 1) % 180
        hi = (hi + 1) % 180
        arc += 2
    if arc >= 180:
        return (0, 179, False)
    return (int(lo), int(hi), bool(lo > hi))


def suggest_pc(colors):
    """H 用"去掉近灰像素"的子集算，S/V 用全量算。

    为什么分开：灰色桌面/过渡像素的 H 是噪声（会把绿色拉成 [31,167]），
    但它们又是物料边缘的一部分，S/V 下限必须把它们算进去，
    否则阈值会切掉 30% 的边缘像素 —— 表现就是"框在那儿但判不出颜色"。
    """
    base = HC.suggest(colors)
    for name, px in colors.items():
        if name in ("black", "white") or name not in base:
            continue
        sub = hue_ready(px)
        lo, hi, wrapped = circ_range_pc(sub[:, 0])
        base[name]["h"] = (lo, hi, wrapped)
        base[name]["h_src"] = "hue_ready(%d px)" % len(sub)
    return base


# ============================ 采样 ============================
def _roi_box(img, box, shrink=0.15):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    x1 += bw * shrink
    x2 -= bw * shrink
    y1 += bh * shrink
    y2 -= bh * shrink
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    return (x1, y1, x2, y2) if (x2 - x1 >= 4 and y2 - y1 >= 4) else None


def border_hsv(img, box, frac=0.06):
    """取框最外圈像素的 HSV 中位数，当作"背景色"估计。"""
    b = _roi_box(img, box, shrink=0.0)
    if b is None:
        return None
    x1, y1, x2, y2 = b
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    k = int(max(2, min(hsv.shape[0], hsv.shape[1]) * frac))
    ring = np.concatenate([hsv[:k].reshape(-1, 3), hsv[-k:].reshape(-1, 3),
                           hsv[:, :k].reshape(-1, 3), hsv[:, -k:].reshape(-1, 3)])
    return np.median(ring, axis=0)


def drop_background(px, bg, tol_h=8, tol_s=45, tol_v=45):
    """从样本里剔除"和背景同色"的像素（灰桌面/白纸最常见）。

    背景是灰/白/黑（S 很低）时 H 是无意义的噪声（实测灰桌面的环形中位数
    H 能算出 58，因为它把物料的绿色混进来做算术中位数），所以这种情况
    只用"S 也低 + 亮度接近"两条判断，否则会一个像素都删不掉。

    过滤后剩余不足 15% 时认为"物料本身就和背景同色"，原样返回，
    避免把有效样本全删光。
    """
    if bg is None or len(px) == 0:
        return px
    s = px[:, 1].astype(np.int32)
    v = px[:, 2].astype(np.int32)
    dv = np.abs(v - int(bg[2]))
    if int(bg[1]) < 40:                        # 背景近灰：不算 H
        same = (s <= min(80, int(bg[1]) + tol_s)) & (dv <= tol_v)
    else:
        dh = np.abs(px[:, 0].astype(np.int32) - int(bg[0]))
        dh = np.minimum(dh, 180 - dh)
        same = ((dh <= tol_h)
                & (np.abs(s - int(bg[1])) <= tol_s)
                & (dv <= tol_v))
    out = px[~same]
    return out if len(out) >= max(50, 0.15 * len(px)) else px


def hue_ready(px, s_floor=45):
    """彩色颜色算 H 之前先丢掉近灰像素（S 太小 H 无意义，会把区间拉爆）。"""
    if len(px) == 0:
        return px
    out = px[px[:, 1] >= s_floor]
    return out if len(out) >= max(50, 0.15 * len(px)) else px


def pixels_in_box(img, box, shrink=0.15, min_s=0, min_v=0):
    """取框内（向内收 shrink 比例）的 HSV 像素，并剔除与背景同色的像素。"""
    b = _roi_box(img, box, shrink)
    if b is None:
        return None
    x1, y1, x2, y2 = b
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    px = hsv.reshape(-1, 3).astype(np.int32)
    px = drop_background(px, border_hsv(img, box))
    if min_s > 0 or min_v > 0:
        px = px[(px[:, 1] >= min_s) & (px[:, 2] >= min_v)]
    return px if len(px) else None


def ranges_from_sugg(sugg):
    """把 suggest() 的结果转成 {color: [[lo],[hi]], ...}（红色拆两段）。"""
    out = {}
    for name, it in sugg.items():
        slo, shi, vlo, vhi = it["suggest"]
        if "h" not in it:                       # black / white：H 全覆盖
            out[name] = [[[0, slo, vlo], [179, shi, vhi]]]
            continue
        lo, hi, wrapped = it["h"]
        if wrapped:
            out[name] = [[[0, slo, vlo], [int(hi), shi, vhi]],
                         [[int(lo), slo, vlo], [179, shi, vhi]]]
        else:
            out[name] = [[[int(lo), slo, vlo], [int(hi), shi, vhi]]]
    return out


def mask_for(img_bgr, ranges):
    """按 {color: [ [lo,hi], ... ]} 画综合掩膜（调试用）。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    out = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for _name, pairs in (ranges or {}).items():
        for lo, hi in pairs:
            out |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return out


# ============================ 保存 ============================
def save_result(colors, sugg, apply_config=False):
    """落 json + 片段文本，可选直接改写 pc_config.py。"""
    ranges = ranges_from_sugg(sugg)
    data = {
        "note": "PC 相机 HSV 标定结果；ranges 可直接作为 pc_config.COLOR_RANGES_OVERRIDE",
        "colors": {n: {"n_pixels": sugg[n]["n_pixels"],
                       "s_p1": sugg[n]["s_p1"], "s_p50": sugg[n]["s_p50"],
                       "s_p99": sugg[n]["s_p99"],
                       "v_p1": sugg[n]["v_p1"], "v_p50": sugg[n]["v_p50"],
                       "v_p99": sugg[n]["v_p99"],
                       "h": list(sugg[n]["h"]) if "h" in sugg[n] else None}
                   for n in sugg},
        "ranges": ranges,
    }
    with io.open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    text = ["# HSV 标定结果（%s）" % OUT_JSON,
            "# 样本像素：" + ", ".join("%s=%d" % (n, sugg[n]["n_pixels"])
                                       for n in sorted(sugg)),
            "",
            "# ---- 覆盖用的 dict（贴到 pc_config.COLOR_RANGES_OVERRIDE）----",
            repr_override(ranges),
            "",
            "# 移植到板端 config.COLOR_RANGES_HSV 时注意：一个颜色只放一对 (lo,hi)；",
            "# 红色这种跨 0° 的，第二段要单独写成 RED_HSV_LOWER2。",
            ""]
    conf = HC.conflicts(sugg)
    if conf:
        text.append("# 冲突警告（H 区间重叠）：")
        for a, b, ov in conf:
            text.append("#   %s <-> %s 重叠 %d°" % (a, b, ov))
    with io.open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")

    print("\n[保存] %s" % OUT_JSON)
    print("[保存] %s" % OUT_TXT)
    print("\n覆盖用片段（贴到 pc_config.COLOR_RANGES_OVERRIDE）：\n")
    print(repr_override(ranges))
    if conf:
        print("\n⚠ H 区间冲突：")
        for a, b, ov in conf:
            print("   %s <-> %s 重叠 %d°（同色系容易互相抢，考虑合并或收窄）" % (a, b, ov))

    if apply_config:
        ok = write_into_pc_config(ranges)
        print("\n[写入] pc_config.py %s" % ("已更新" if ok else "更新失败（手改吧）"))
    return data


def repr_override(ranges):
    """生成 python dict 字面量（按颜色排序，好读）。"""
    out = ["COLOR_RANGES_OVERRIDE = {"]
    for name in sorted(ranges):
        pairs = ranges[name]
        big = "["
        for lo, hi in pairs:
            big += "(%3d, %3d, %3d), (%3d, %3d, %3d), " % (lo[0], lo[1], lo[2],
                                                           hi[0], hi[1], hi[2])
        big = big.rstrip().rstrip(",") + "]"
        out.append('    "%s": %s,' % (name, big))
    out.append("}")
    return "\n".join(out)


def write_into_pc_config(ranges):
    """把结果写回 pc_config.py（替换 COLOR_RANGES_OVERRIDE 的整个 dict 字面量）。"""
    p = os.path.join(HERE, "pc_config.py")
    if not os.path.isfile(p):
        return False
    src = io.open(p, encoding="utf-8").read()
    key = src.find("COLOR_RANGES_OVERRIDE")
    if key < 0:
        return False
    start = src.find("{", key)
    if start < 0:
        return False
    depth = 0
    end = -1
    for i in range(start, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return False
    body = repr_override(ranges)
    new = src[:start] + body[body.find("{"):] + src[end + 1:]
    io.open(p, "w", encoding="utf-8", newline="\n").write(new)
    return True


# ============================ 交互标定 ============================
class Tuner(object):
    def __init__(self, args):
        self.args = args
        self.samples = {n: [] for n in KEYS}       # color -> [ndarray]
        self.win = "hsv_calib"
        self.drag = None
        self.box = None
        self.auto = False
        self.show_mask = True
        self.last_color = None
        self.frame = None
        self.dets = []
        self.det = None
        self.mouse = (0, 0)
        self.sugg = {}
        self.ranges = {}

    # ---------- 鼠标 ----------
    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if self.auto:
            return                                  # 自动模式不用拖框
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y)
            self.box = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            x0, y0 = self.drag
            self.box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
            x0, y0 = self.drag
            self.box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            self.drag = None

    # ---------- 采样 ----------
    def sample(self, color, box):
        if self.frame is None or box is None:
            return
        px = pixels_in_box(self.frame, box, min_s=self.args.min_s,
                           min_v=self.args.min_v)
        if px is None:
            print("[采样] 框太小或全是背景，跳过")
            return
        self.samples[color].append(px)
        self.last_color = color
        total = sum(len(v) for v in self.samples[color])
        h, s, v = px[:, 0], px[:, 1], px[:, 2]
        print("[采样] %s += %d px（累计 %d）H p1/50/99=%d/%d/%d  "
              "S=%d/%d/%d  V=%d/%d/%d"
              % (color, len(px), total,
                 np.percentile(h, 1), np.percentile(h, 50), np.percentile(h, 99),
                 np.percentile(s, 1), np.percentile(s, 50), np.percentile(s, 99),
                 np.percentile(v, 1), np.percentile(v, 50), np.percentile(v, 99)))
        self.recompute()

    def recompute(self):
        colors = {n: np.vstack(v) for n, v in self.samples.items() if v}
        self.sugg = suggest_pc(colors) if colors else {}
        self.ranges = ranges_from_sugg(self.sugg) if self.sugg else {}

    def undo(self):
        if self.last_color and self.samples.get(self.last_color):
            self.samples[self.last_color].pop()
            print("[撤销] %s 上一条样本" % self.last_color)
            self.recompute()

    def box_under_mouse(self, x, y):
        for d in self.dets:
            x1, y1, x2, y2 = d["bbox"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return d["bbox"]
        return None

    # ---------- 主循环 ----------
    def run(self, source):
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, 900, 680)
        cv2.setMouseCallback(self.win, self.on_mouse)

        if self.args.auto:
            self.det = self.make_detector()
            self.auto = True
            print("[模式] 自动框选：鼠标移到 YOLO 框上，按颜色键采样（a 键切回手框）")

        print("[提示] 拖框 → 按颜色键(0~9) 采样；u 撤销；s 保存；a 自动模式；"
              "m 掩膜；q 退出")
        while True:
            ok, frame = source.read()
            if not ok:
                print("[取图] 结束了")
                break
            self.frame = frame
            if self.auto and self.det is not None:
                self.dets = self.det.detect(frame, conf=self.args.conf)
            else:
                self.dets = []

            vis = frame.copy()
            for d in self.dets:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(vis, d["name"], (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if self.box:
                x1, y1, x2, y2 = self.box
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if self.show_mask and self.ranges:
                m = mask_for(frame, self.ranges)
                vis = cv2.addWeighted(vis, 1.0, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR),
                                      0.35, 0)

            head = ("采样: " + " ".join("%s=%d" % (n[:3], sum(len(v) for v in self.samples[n]))
                                        for n in KEYS if self.samples[n]) or "采样: 空")
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
            cv2.putText(vis, head, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, "keys 0-9=颜色 u=撤销 s=保存 a=自动 m=掩膜 q=退出",
                        (4, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(self.win, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key == ord("q"):
                break
            if key == ord("a"):
                self.auto = not self.auto
                if self.auto and self.det is None:
                    self.det = self.make_detector()
                print("[模式] %s" % ("自动框选" if self.auto else "手拖框"))
                continue
            if key == ord("m"):
                self.show_mask = not self.show_mask
                continue
            if key == ord("u"):
                self.undo()
                continue
            if key == ord("s"):
                if not self.sugg:
                    print("[保存] 还没有样本")
                    continue
                save_result(self.samples, self.sugg, apply_config=self.args.apply)
                continue
            if key in KEY2COLOR:
                color = KEY2COLOR[key]
                if self.auto:
                    box = self.box_under_mouse(*self.mouse)
                    if box is None:
                        print("[采样] 鼠标不在任何框里")
                        continue
                else:
                    box = self.box
                    if box is None:
                        print("[采样] 先拖一个框")
                        continue
                self.sample(color, box)
                self.box = None
        cv2.destroyAllWindows()
        if self.sugg:
            save_result(self.samples, self.sugg, apply_config=self.args.apply)
        return 0

    def make_detector(self):
        # 延迟导入，手框模式不需要 torch
        sys.path.insert(0, HERE)
        try:
            from pc_sort import Detector
            return Detector(PC.WEIGHTS, self.args.conf, PC.IOU_THRES,
                            PC.IMGSZ, PC.DEVICE)
        except Exception as e:
            print("[自动模式] 起不来（%s），退回手拖框" % e)
            self.auto = False
            return None


# ============================ 批量标定 ============================
def batch_mode(data_dir, args):
    if not os.path.isdir(data_dir):
        print("目录不存在：%s" % data_dir)
        return 2
    print("[批量] 扫描 %s（子目录名 = 颜色名：%s）" % (data_dir, "/".join(KEYS)))
    colors = collect_pixels_pc(data_dir, ratio=args.ratio,
                               min_s=args.min_s, min_v=args.min_v)
    if not colors:
        print("没采到像素：检查子目录名是不是英文色名")
        return 2
    for n, px in colors.items():
        print("  %-8s %6d px" % (n, len(px)))
    sugg = suggest_pc(colors)
    save_result(colors, sugg, apply_config=args.apply)
    return 0


# ============================ 校验 ============================
def check_mode(data_dir, args):
    if not os.path.isdir(data_dir):
        print("目录不存在：%s" % data_dir)
        return 2
    colors = collect_pixels_pc(data_dir, ratio=args.ratio,
                               min_s=args.min_s, min_v=args.min_v)
    if not colors:
        print("没采到像素")
        return 2

    # 用 pc_config 覆盖后的阈值（apply_config 里已经把 override 写进 C）
    ev = HC.evaluate(colors)
    print("\n%-8s %8s %8s %8s   %s" % ("颜色", "像素", "召回", "被抢", "说明"))
    bad = 0
    for n in sorted(colors):
        r = ev.get(n, {}).get("recall")
        if r is None:
            print("%-8s %8d %8s %8s   %s" % (n, len(colors[n]), "-", "-",
                                             "当前阈值里没有这个颜色"))
            continue
        rec = r * 100.0
        steal = ev.get(n, {}).get("steal", {})
        steal_txt = ",".join("%s:%.0f%%" % (k, v * 100) for k, v in steal.items())
        flag = "" if rec >= 90 else ("<= 召回不足" if rec < 70 else "偏低")
        if rec < 90:
            bad += 1
        print("%-8s %8d %7.1f%% %8s   %s %s" % (n, len(colors[n]), rec,
                                                steal_txt or "-", flag,
                                                "" if rec >= 90 else "(建议重标)"))
    print("\n结论：%s" % ("全部达标" if bad == 0 else "%d 种颜色需要重标" % bad))
    return 0 if bad == 0 else 1


# ============================ 自测 ============================
def selftest():
    """不开窗口自测：合成灰底 + 彩色块，走一遍采样→建议→召回。

    验证的是三件容易错的事：
      1. 背景剔除真的把灰底删掉了（否则 H 区间会被拉成 31~167 这种废值）；
      2. 每种颜色的 H 中心落在预期位置（±6°）；
      3. 用建议区间回测自己的像素，召回 ≥95%。
    """
    truth = {"red": 0, "orange": 15, "yellow": 30, "green": 60,
             "blue": 120, "purple": 150}
    rng = np.random.default_rng(0)
    colors = {}
    fail = 0
    for name, hue in truth.items():
        px_all = []
        for _ in range(3):
            patch = np.full((60, 60, 3), (0, 0, 0), np.uint8)
            hsv = np.array([[[hue, 220, 150]]], np.uint8)
            patch[:] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            img = np.full((120, 120, 3), 128, np.uint8)          # 灰底
            img[30:90, 30:90] = patch
            noise = rng.normal(0, 3, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            px = pixels_in_box(img, (25, 25, 95, 95), shrink=0.0)
            if px is not None:
                px_all.append(px)
        colors[name] = np.vstack(px_all)

    sugg = suggest_pc(colors)
    ranges = ranges_from_sugg(sugg)
    print("%-8s %8s %8s %8s" % ("颜色", "像素", "H中心", "召回"))
    for name in truth:
        lo, hi, wrapped = sugg[name]["h"]
        if wrapped:
            center = 0 if hi < 90 else (lo + hi) / 2.0
        else:
            center = (lo + hi) / 2.0
        d = abs(center - truth[name])
        d = min(d, 180 - d)
        px = colors[name]
        own = np.zeros(len(px), dtype=bool)
        for a, b in ranges[name]:
            own |= ((px[:, 0] >= a[0]) & (px[:, 0] <= b[0])
                    & (px[:, 1] >= a[1]) & (px[:, 1] <= b[1])
                    & (px[:, 2] >= a[2]) & (px[:, 2] <= b[2]))
        recall = float(own.mean())
        bad = (d > 6) or (recall < 0.95)
        fail += int(bad)
        print("%-8s %8d %7.1f° %7.1f%%  %s"
              % (name, len(px), center, recall * 100,
                 "<= H 偏了" if d > 6 else ("<= 召回不足" if recall < 0.95 else "ok")))
    print("\n自测%s（%d 项异常）" % ("通过" if fail == 0 else "失败", fail))
    return 0 if fail == 0 else 1


# ============================ 入口 ============================
def build_parser():
    p = argparse.ArgumentParser(description="HSV 颜色阈值标定（PC 端）")
    p.add_argument("--role", choices=["near", "top"], default="near",
                   help="使用 near/C100 或 top/Gemini 的 RGB 流")
    p.add_argument("--camera-index", type=int, default=None)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--replay", default=None, help="用图片/目录冒充相机")
    p.add_argument("--batch", default=None, help="批量模式：按颜色分目录的图片根目录")
    p.add_argument("--check", default=None, help="校验模式：用分颜色目录评估现有阈值")
    p.add_argument("--ratio", type=float, default=0.40, help="批量模式取中心区域比例")
    p.add_argument("--min-s", type=int, default=0, help="采样时丢弃 S 小于它的像素")
    p.add_argument("--min-v", type=int, default=0, help="采样时丢弃 V 小于它的像素")
    p.add_argument("--conf", type=float, default=0.35, help="自动框选模式的置信度")
    p.add_argument("--auto", action="store_true", help="启动就进自动框选模式")
    p.add_argument("--apply", action="store_true", help="保存时顺手改写 pc_config.py")
    p.add_argument("--selftest", action="store_true", help="合成图自测（不开窗口）")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # 先把 pc_config 覆盖进 C，这样 evaluate() 用的是 PC 当前生效的阈值
    sys.path.insert(0, HERE)
    from pc_sort import setup_console
    setup_console()
    for name, rng in (PC.COLOR_RANGES_OVERRIDE or {}).items():
        if name in C.COLOR_RANGES_HSV:
            C.COLOR_RANGES_HSV[name] = rng

    if args.selftest:
        return selftest()
    if args.batch:
        return batch_mode(args.batch, args)
    if args.check:
        return check_mode(args.check, args)

    import cameras
    _cfg = PC.CAMERAS[args.role]
    from pc_sort import DirFrames, GeminiCamera, UvcCamera, collect_images
    if args.replay:
        src = DirFrames(collect_images(args.replay), loop=True, fps=10)
    elif (_cfg.get("kind") or "uvc").lower() == "gemini":
        src = GeminiCamera(_cfg)
        print("[相机] 使用 Orbbec SDK：Gemini RGB 流")
    else:
        _idx, _why = cameras.resolve_index(
            name=_cfg.get("name"),
            index=args.camera_index if args.camera_index is not None else _cfg.get("index"))
        _cfg["index"] = _idx
        print("[相机] %s" % _why)
        src = UvcCamera(_idx, args.width, args.height, _cfg.get("fps", 30))
    try:
        src.open()
    except Exception as e:
        print("[相机] 打不开：%s" % e)
        return 2
    print("[相机] %s" % src.note())
    try:
        return Tuner(args).run(src)
    finally:
        src.close()


if __name__ == "__main__":
    sys.exit(main())
