# -*- coding: utf-8 -*-
"""
颜色判定后端（PC 侧）：深度当掩膜 + IR 剔高光，再交给 HSV 阈值投票。

为什么需要这个
--------------
板端原先的做法是「YOLO 框内所有像素一起投 HSV 票」。两个已知失效场景：

1. 框把背景吃进来。框天生比物体大（回归 + 阴影），浅色台面/纸进入 ROI 后，
   白/黑区间会把真颜色的票数稀释掉（现场实测绿料 conf 只有 0.60，正好压在
   判色下限上随机失败）。
2. 高光。塑料件表面的镜面反射是「光源的像」，V 接近 255、S 接近 0，
   在 HSV 里会被判成白色或直接拉低饱和度中位数 —— 也就是用户说的「反光判错色」。

对策（两份独立信息，缺哪个就退回到不用它）
------------------------------------------
* 深度掩膜：Gemini Max 的深度图里，物料顶面是一个离相机等距的平面。
  取框中心的有效深度中位数当台面高度，只保留 |d - 中位| <= tol 的像素，
  再取最大连通块并腐蚀一圈 —— 背景和侧面自然被剔除，框大框小都不影响。
* IR 剔高光：Gemini 的左右 IR 是单色图，高光在 IR 里同样过亮（高光=光源的像），
  用 IR 的稳健高分位做阈值把这段像素挑出来从掩膜里减掉。
  没有 IR 时退回 RGB 判据（V 高且 S 低）。

注意：IR 与 RGB 由不同镜头成像，像素级不严格对齐。所以高光掩膜要**膨胀**几像素，
宁可多删一点边缘，也不要漏掉一块高光让它继续投票。

所有阈值都能在 pc_config.py 里改；本模块不碰硬盘、不依赖 ROS，可离线单测：
    python color_backend.py --selftest
"""
from __future__ import print_function

import sys

import cv2
import numpy as np

# ---------------------------------------------------------------- 默认参数
DEPTH_TOL_MM = 6.0          # 顶面高度容差：物料 40mm 厚，6mm 足够包住顶面起伏
DEPTH_MIN_VALID = 0.25      # 框内有效深度像素低于这个比例就不用深度
DEPTH_MAX_VALID_M = 3.0     # 超过 3m 视为背景/无效（Gemini Max 近场作业）
DEPTH_ERODE = 2             # 掩膜向内收：边缘像素深度混叠，最不可信

IR_HIGHLIGHT_PCT = 99.0     # IR 亮度分位：高于此视为高光
IR_HIGHLIGHT_MIN = 200      # 分位算出来太低时兜底（IR 是 8bit 时 200 已很亮）
IR_DILATE = 2               # IR 与 RGB 不对齐的余量（像素）

RGB_GLARE_V_MIN = 245       # 没有 IR 时的替代判据：V 高 +
RGB_GLARE_S_MAX = 30        # S 低 = 镜面白

BOX_INSET = 0.06            # 框内收比例：先扔掉框边一圈（最容易混进背景）
MIN_PIXELS = 60             # 掩膜里少于这么多像素就判「没料」


# ---------------------------------------------------------------- 工具函数
def _inset_box(box, w, h, frac=BOX_INSET):
    """把框按比例向内收一圈，并裁到图像范围内。box=(x1,y1,x2,y2)。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    dx, dy = bw * frac, bh * frac
    x1, y1, x2, y2 = int(round(x1 + dx)), int(round(y1 + dy)), int(round(x2 - dx)), int(round(y2 - dy))
    x1, y1 = max(0, min(x1, w - 2)), max(0, min(y1, h - 2))
    x2, y2 = max(x1 + 2, min(x2, w)), max(y1 + 2, min(y2, h))
    return x1, y1, x2, y2


def _fill_box(shape, box):
    m = np.zeros(shape[:2], np.uint8)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = 255
    return m


def _largest_component(mask, min_area):
    """保留最大连通块；面积不够就返回全零（说明深度没给出清晰顶面）。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    if areas[idx - 1] < min_area:
        return np.zeros_like(mask)
    return np.where(lab == idx, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------- 深度掩膜
def depth_plateau_mask(depth, box, tol_mm=DEPTH_TOL_MM, min_valid=DEPTH_MIN_VALID,
                       erode=DEPTH_ERODE):
    """用深度图在框内切出「物料顶面」掩膜。

    参数
        depth  : float32/uint16，单位 mm（0 或 <=0 视为无效）；或米制 float 且 <=10
        box    : (x1,y1,x2,y2)
    返回
        (mask uint8, info dict)
    """
    info = {"used": False, "reason": "", "valid": 0.0, "level_mm": None, "frac": 0.0}
    if depth is None:
        info["reason"] = "no depth"
        return None, info

    d = np.asarray(depth)
    if d.ndim == 3:                     # 兼容 (H,W,1) / (H,W,3)
        d = d[:, :, 0]
    h, w = d.shape[:2]
    x1, y1, x2, y2 = _inset_box(box, w, h, frac=0.0)
    roi = d[y1:y2, x1:x2].astype(np.float32)

    # 单位归一：大于 20 认为已是 mm，否则当米
    scale = 1.0 if float(np.nanmax(roi)) > 20 else 1000.0
    roi_mm = roi * scale
    valid = (roi_mm > 1.0) & (roi_mm < DEPTH_MAX_VALID_M * 1000.0)
    frac = float(valid.sum()) / float(max(valid.size, 1))
    info["valid"] = frac
    if frac < min_valid:
        info["reason"] = "有效深度只有 %.0f%% (<%.0f%%)" % (frac * 100, min_valid * 100)
        return None, info

    level = float(np.median(roi_mm[valid]))          # 台面/顶面高度
    info["level_mm"] = round(level, 1)
    plane = valid & (np.abs(roi_mm - level) <= tol_mm)

    m = np.zeros((h, w), np.uint8)
    m[y1:y2, x1:x2] = np.where(plane, 255, 0).astype(np.uint8)
    m = _largest_component(m, min_area=max(MIN_PIXELS, int(0.02 * (x2 - x1) * (y2 - y1))))
    if cv2.countNonZero(m) == 0:
        info["reason"] = "顶面连通块太小（可能没料或深度太噪）"
        return None, info
    if erode > 0:
        m = cv2.erode(m, np.ones((erode * 2 + 1, erode * 2 + 1), np.uint8))
    info["used"] = True
    info["frac"] = cv2.countNonZero(m) / float(max((x2 - x1) * (y2 - y1), 1))
    info["reason"] = "顶面 %.0fmm ±%.0fmm，占框 %.0f%%" % (level, tol_mm, info["frac"] * 100)
    return m, info


# ---------------------------------------------------------------- 高光掩膜
def highlight_mask(rgb, ir=None, box=None):
    """挑出高光像素（specular highlight）。

    ir 给了就用 IR 的稳健高分位阈值（高光是光源的像，IR 里同样过亮）；
    没给就退回 RGB：V 很高且 S 很低。返回 (mask, info)。
    """
    info = {"source": "none", "frac": 0.0, "thr": None}
    if box is not None:
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = _inset_box(box, w, h, frac=0.0)
    else:
        x1, y1, x2, y2 = 0, 0, rgb.shape[1], rgb.shape[0]

    if ir is not None:
        g = np.asarray(ir)
        if g.ndim == 3:
            g = g[:, :, 0]
        if g.shape[:2] != rgb.shape[:2]:
            g = cv2.resize(g, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        if g.dtype != np.uint8:
            g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        roi = g[y1:y2, x1:x2]
        thr = float(np.percentile(roi, IR_HIGHLIGHT_PCT))
        thr = max(thr, float(IR_HIGHLIGHT_MIN))
        m = np.zeros(g.shape[:2], np.uint8)
        m[y1:y2, x1:x2] = np.where(roi >= thr, 255, 0).astype(np.uint8)
        info.update(source="ir", thr=round(thr, 1))
    else:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
        v, s = hsv[:, :, 2], hsv[:, :, 1]
        m = np.zeros(rgb.shape[:2], np.uint8)
        glare = (v >= RGB_GLARE_V_MIN) & (s <= RGB_GLARE_S_MAX)
        m[y1:y2, x1:x2] = np.where(glare[y1:y2, x1:x2], 255, 0).astype(np.uint8)
        info.update(source="rgb", thr=RGB_GLARE_V_MIN)

    if IR_DILATE > 0:
        m = cv2.dilate(m, np.ones((IR_DILATE * 2 + 1, IR_DILATE * 2 + 1), np.uint8))
    info["frac"] = cv2.countNonZero(m) / float(max((x2 - x1) * (y2 - y1), 1))
    return m.astype(np.uint8), info


# ---------------------------------------------------------------- HSV 投票
def _chromatic(hsv, s_min, v_min):
    return (((hsv[:, :, 1] >= s_min) & (hsv[:, :, 2] >= v_min))
            .astype(np.uint8) * 255)


def vote_hsv(rgb, mask, ranges, red_second=None, chromatic=None):
    """在掩膜内按 HSV 区间逐色投票（语义与板端 color_classifier 保持一致）。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    sel = mask if mask is not None else np.full(rgb.shape[:2], 255, np.uint8)
    n = int(cv2.countNonZero(sel))
    if n == 0:
        return {}, 0, {}

    # 彩色占比高时只在彩色像素上投票（黑白台面不稀释真颜色）
    use_chiral = False
    if chromatic is not None:
        s_min, v_min, min_frac = chromatic
        ch = cv2.bitwise_and(_chromatic(hsv, s_min, v_min), sel)
        if cv2.countNonZero(ch) / float(n) >= min_frac:
            use_chiral = True
            sel = ch
            n = int(cv2.countNonZero(sel))

    votes = {}
    for name, (lo, hi) in ranges.items():
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        if name == "red" and red_second is not None:
            m = cv2.bitwise_or(m, cv2.inRange(hsv, np.array(red_second[0], np.uint8),
                                              np.array(red_second[1], np.uint8)))
        m = cv2.bitwise_and(m, sel)
        votes[name] = int(cv2.countNonZero(m))
    return votes, n, {"chromatic_only": use_chiral}


def _circ_dist(a, b):
    """色相环形距离（OpenCV H 是 0~180）。"""
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def _range_dist(h, lo_hi):
    lo, hi = float(lo_hi[0][0]), float(lo_hi[1][0])
    mid = lo + ((hi - lo) % 180.0) / 2.0
    return _circ_dist(h, mid % 180.0)


def _pick_color(hsv, mask, votes, ranges, red_second=None):
    """票数相同时用「掩膜内色相中位数离哪个区间更近」决胜。

    真实场景里红色与橙色、紫色与粉色、白色与浅黄在阈值边界上会同时命中，
    票数可能正好相等；此时按色相距离取更贴近的那个，而不是靠字典顺序。
    """
    if not votes:
        return (None, 0)
    top = max(votes.values())
    cands = [n for n, v in votes.items() if v == top]
    if len(cands) == 1:
        return (cands[0], top)

    h_ch = hsv[:, :, 0]
    sel = h_ch[mask > 0]
    if sel.size == 0:
        return (cands[0], top)
    h_med = float(np.median(sel))

    best, bd = cands[0], 1e9
    for name in cands:
        rng = ranges.get(name)
        if not rng:
            continue
        d = _range_dist(h_med, rng)
        if name == "red" and red_second is not None:
            d = min(d, _range_dist(h_med, red_second))
        if d < bd:
            best, bd = name, d
    return (best, top)


# ---------------------------------------------------------------- 主入口
class ColorJudge(object):
    """深度掩膜 + IR 剔高光 + HSV 投票，一次给出判定与取证信息。"""

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.ranges = {}
        self.red_second = None
        self.chromatic = None
        self.disabled = frozenset()
        self.use_depth = True
        self.use_ir = True
        self.reload(cfg)

    def reload(self, cfg=None):
        cfg = cfg or self.cfg
        self.cfg = cfg
        if cfg is not None:
            disabled = frozenset(getattr(cfg, "COLOR_DISABLED", ()) or ())
            self.disabled = disabled
            # 被屏蔽的颜色不参评（如黑色夹爪原地空抓），与板端语义一致
            self.ranges = dict((n, r) for n, r in cfg.COLOR_RANGES_HSV.items()
                               if n not in disabled)
            self.red_second = getattr(cfg, "RED_HSV_LOWER2", None)
            self.chromatic = (getattr(cfg, "CHROMATIC_S_MIN", 40),
                              getattr(cfg, "CHROMATIC_V_MIN", 40),
                              getattr(cfg, "CHROMATIC_MIN_FRAC", 0.25))
            self.use_depth = bool(getattr(cfg, "USE_DEPTH_MASK", True))
            self.use_ir = bool(getattr(cfg, "USE_IR_HIGHLIGHT", True))

    def judge(self, rgb, box=None, depth=None, ir=None, min_conf=0.0):
        """返回 dict：color / conf / basis / votes / 各掩膜占比 / 用了哪些信息。"""
        if rgb is None or rgb.size == 0:
            return {"color": None, "conf": 0.0, "basis": "empty"}

        h, w = rgb.shape[:2]
        if box is None:
            box = (0, 0, w, h)
        x1, y1, x2, y2 = _inset_box(box, w, h)
        base = _fill_box(rgb.shape, (x1, y1, x2, y2))

        info = {"depth": None, "highlight": None, "mask_frac": 0.0}
        mask = base

        if self.use_depth and depth is not None:
            dm, dinfo = depth_plateau_mask(depth, (x1, y1, x2, y2))
            info["depth"] = dinfo
            if dm is not None:
                mask = cv2.bitwise_and(mask, dm)

        if self.use_ir:
            hm, hinfo = highlight_mask(rgb, ir, (x1, y1, x2, y2))
            info["highlight"] = hinfo
            if cv2.countNonZero(hm):
                keep = cv2.bitwise_and(mask, cv2.bitwise_not(hm))
                # 高光删多了（>85%）就退一步：只用减掉高光后的原掩膜，不比基础掩膜更小
                if cv2.countNonZero(keep) >= max(MIN_PIXELS, 0.15 * cv2.countNonZero(mask)):
                    mask = keep

        n = int(cv2.countNonZero(mask))
        info["mask_frac"] = n / float(max((x2 - x1) * (y2 - y1), 1))
        if n < MIN_PIXELS:
            return {"color": None, "conf": 0.0, "basis": "掩膜太小(%d px)" % n,
                    "votes": {}, "info": info}

        votes, n_used, meta = vote_hsv(rgb, mask, self.ranges, self.red_second, self.chromatic)
        total = float(max(n_used, 1))
        if not votes:
            return {"color": None, "conf": 0.0, "basis": "无阈值", "votes": {}, "info": info}
        best = _pick_color(cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV), mask, votes,
                           self.ranges, self.red_second)
        conf = best[1] / total
        basis = "mask %dpx%s%s" % (
            n,
            "+depth" if (info["depth"] and info["depth"]["used"]) else "",
            "+ir" if (info["highlight"] and info["highlight"]["source"] == "ir") else "")
        out = {"color": best[0] if best[1] > 0 else None, "conf": conf,
               "basis": basis, "votes": votes, "info": info}
        if out["color"] and conf < min_conf:
            out["rejected"] = "conf %.2f < %.2f" % (conf, min_conf)
        return out

    def diag(self, rgb, box=None, depth=None, ir=None):
        """一行取证，给 --hsv 之类诊断开关用。"""
        r = self.judge(rgb, box, depth, ir)
        d = r["info"].get("depth") or {}
        hl = r["info"].get("highlight") or {}
        top = sorted((r["votes"] or {}).items(), key=lambda kv: -kv[1])[:2]
        return ("色=%s(%.2f) 掩膜%.0f%% 深度[%s] 高光[%s %.0f%%] 票=%s"
                % (r["color"] or "-", r["conf"], r["info"].get("mask_frac", 0) * 100,
                   d.get("reason") or "off", hl.get("source", "off"),
                   (hl.get("frac") or 0) * 100,
                   " ".join("%s:%.0f%%" % (k, 100.0 * v / max(sum(r["votes"].values()), 1))
                            for k, v in top)))


class ColorVoter(object):
    """多帧投票：同一个物料在连续几帧里的判定取多数，压制偶发误判。

    现场会因为反光/阴影在某几帧判错，但不会每帧都错；按中心点就近归并同一物料。
    用法：voter.add(key_xy, color) -> 稳定色
    """

    def __init__(self, window=8, radius_px=25.0, min_votes=3):
        self.window = int(window)
        self.radius = float(radius_px)
        self.min_votes = int(min_votes)
        self.tracks = []          # [{'xy':(x,y), 'hist':[color,...]}]

    def _find(self, xy):
        best, bd = None, 1e9
        for t in self.tracks:
            d = ((t["xy"][0] - xy[0]) ** 2 + (t["xy"][1] - xy[1]) ** 2) ** 0.5
            if d < bd:
                best, bd = t, d
        return best if (best is not None and bd <= self.radius) else None

    def add(self, xy, color):
        t = self._find(xy)
        if t is None:
            t = {"xy": (float(xy[0]), float(xy[1])), "hist": []}
            self.tracks.append(t)
        t["xy"] = (0.7 * t["xy"][0] + 0.3 * float(xy[0]),
                   0.7 * t["xy"][1] + 0.3 * float(xy[1]))
        t["hist"].append(color)
        t["hist"] = t["hist"][-self.window:]
        return self.result(t)

    def result(self, track):
        hist = [c for c in track["hist"] if c]
        if len(hist) < self.min_votes:
            return hist[-1] if hist else None
        counts = {}
        for c in hist:
            counts[c] = counts.get(c, 0) + 1
        color, n = max(counts.items(), key=lambda kv: kv[1])
        return color if n * 2 >= len(hist) else hist[-1]

    def reset(self):
        self.tracks = []


# ---------------------------------------------------------------- 自测
def _synth_scene(color_hsv, bg_hsv=(0, 0, 210), size=(120, 120), obj=(20, 20, 100, 100)):
    """造一张合成 BGR 图：背景 bg_hsv，物体区域 color_hsv。"""
    h, w = size
    hsv = np.zeros((h, w, 3), np.uint8)
    hsv[:, :] = np.array(bg_hsv, np.uint8)
    x1, y1, x2, y2 = obj
    hsv[y1:y2, x1:x2] = np.array(color_hsv, np.uint8)
    cv2.rectangle(hsv, (x1, y1), (x2 - 1, y2 - 1), tuple(map(int, color_hsv)), -1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _cfg_stub():
    """与板端 config.py 的 HSV 区间逐字一致（2026-11-01 现场实测版）。"""
    class _C(object):
        COLOR_RANGES_HSV = {
            "red": [(0, 40, 50), (10, 255, 255)],
            "brown": [(5, 70, 40), (25, 255, 165)],
            "orange": [(11, 40, 166), (22, 255, 255)],
            "yellow": [(23, 40, 50), (35, 255, 255)],
            "green": [(66, 60, 50), (92, 255, 255)],
            "blue": [(86, 40, 40), (125, 255, 255)],
            "purple": [(126, 40, 40), (152, 255, 255)],
            "pink": [(153, 35, 90), (168, 255, 255)],
            "black": [(0, 0, 0), (179, 60, 60)],
            "white": [(0, 0, 170), (179, 35, 255)],
        }
        RED_HSV_LOWER2 = [(169, 40, 50), (179, 255, 255)]
        CHROMATIC_S_MIN = 40
        CHROMATIC_V_MIN = 50
        CHROMATIC_MIN_FRAC = 0.20
        USE_DEPTH_MASK = True
        USE_IR_HIGHLIGHT = True
        WHITE_OTSU = False
    return _C()


def selftest():
    cfg = _cfg_stub()
    j = ColorJudge(cfg)
    ok = 0
    total = 0
    fails = []

    def check(name, cond, note=""):
        nonlocal ok, total
        total += 1
        if cond:
            ok += 1
        else:
            fails.append("%s %s" % (name, note))

    # 框内物体：绿色（实测中位 H=72）位于 (20,20)-(100,100)，外面是白台面
    green = (72, 150, 130)
    rgb = _synth_scene(green)
    box = (10, 10, 110, 110)          # 框比物体大一圈，含白背景

    # 1) 无深度无 IR：靠 HSV 也能判绿（白背景不进彩色投票）
    r = j.judge(rgb, box)
    check("baseline-green", r["color"] == "green", str(r["votes"]))

    # 2) 深度掩膜：顶面 800mm，背景 1200mm → 掩膜只剩顶面
    depth = np.full(rgb.shape[:2], 1200.0, np.float32)
    depth[20:100, 20:100] = 800.0
    r = j.judge(rgb, box, depth=depth)
    check("depth-used", (r["info"]["depth"] or {}).get("used") is True,
          str((r["info"]["depth"] or {}).get("reason")))
    check("depth-green", r["color"] == "green", str(r["color"]))
    check("depth-frac", 0.5 <= (r["info"]["mask_frac"] or 0) <= 0.85,
          "%.2f" % (r["info"]["mask_frac"] or 0))

    # 3) 深度全无效（黑料/透明料/超距会这样）→ 退回不用深度，不能因此判失败
    bad = np.zeros(rgb.shape[:2], np.float32)
    r = j.judge(rgb, box, depth=bad)
    check("depth-fallback", (r["info"]["depth"] or {}).get("used") is False
          and r["color"] == "green",
          "%s / %s" % ((r["info"]["depth"] or {}).get("reason"), r["color"]))

    # 4) 纯白镜面（V=255,S=0）：现有逻辑已经能挡住——彩色门槛 + RGB 高光判据
    white_glare = rgb.copy()
    white_glare[20:90, 30:100] = (255, 255, 255)
    r = j.judge(white_glare, box)
    check("white-glare-ok", r["color"] == "green", str(r["votes"]))
    check("white-glare-detected", (r["info"]["highlight"] or {}).get("source") == "rgb")

    # 5) 彩色高光（真实反光不是纯白：S 还有 90、色相偏蓝）——这才是 IR 要解决的那类
    color_glare = rgb.copy()
    color_glare[20:90, 30:100] = cv2.cvtColor(
        np.uint8([[[100, 90, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    naive = j.judge(color_glare, box)          # 只有 RGB 判据
    ir = np.full(rgb.shape[:2], 40, np.uint8)
    ir[20:90, 30:100] = 255
    with_ir = j.judge(color_glare, box, ir=ir)
    check("colored-glare-rgb-misses",
          (naive["info"]["highlight"] or {}).get("frac", 0.0) < 0.05,
          "%.2f" % (naive["info"]["highlight"] or {}).get("frac", 0.0))
    check("colored-glare-naive-wrong", naive["color"] != "green",
          "%s %s" % (naive["color"], naive["votes"]))
    check("colored-glare-ir-fixed", with_ir["color"] == "green",
          "%s %s" % (with_ir["color"], with_ir["votes"]))
    check("ir-source", (with_ir["info"]["highlight"] or {}).get("source") == "ir")

    # 6) 高光面积过大时不把掩膜削没（保底逻辑）
    huge = rgb.copy()
    box_huge = (10, 10, 110, 110)
    ir_huge = np.full(rgb.shape[:2], 40, np.uint8)
    ir_huge[15:105, 15:105] = 255             # 整个框都亮
    r = j.judge(huge, box_huge, ir=ir_huge)
    check("ir-never-empty", r["info"]["mask_frac"] >= 0.15 or r["color"] == "green",
          "%.2f %s" % (r["info"]["mask_frac"], r["color"]))

    # 7) 多帧投票：5 帧里 3 帧绿 2 帧黑 → 出绿
    v = ColorVoter(window=8, radius_px=30, min_votes=3)
    seq = ["green", "black", "green", "black", "green"]
    out = None
    for c in seq:
        out = v.add((50, 50), c)
    check("vote-majority", out == "green", str(out))

    # 8) 投票窗口滑出：错误帧被稀释后不影响结果
    v = ColorVoter(window=4, radius_px=30, min_votes=2)
    for c in ["black", "green", "green", "green", "green", "green"]:
        out = v.add((50, 50), c)
    check("vote-window", out == "green", str(out))

    # 9) 深/浅背景各来一次，掩膜不应把物体切碎
    for bg_v in (210, 40):
        img = _synth_scene(green, bg_hsv=(0, 0, bg_v))
        r = j.judge(img, box)
        check("bg-robust-%d" % bg_v, r["color"] == "green", str(r["votes"]))

    # 10) 黑色物料 + 白台面：白台面被框吃进来时，深度掩膜应救回黑色
    black_rgb = _synth_scene((0, 0, 25), bg_hsv=(0, 0, 235))
    r0 = j.judge(black_rgb, box)
    dep = np.full(black_rgb.shape[:2], 1300.0, np.float32)
    dep[20:100, 20:100] = 900.0
    r1 = j.judge(black_rgb, box, depth=dep)
    check("black-with-depth", r1["color"] == "black",
          "naive=%s depth=%s" % (r0["color"], r1["color"]))

    # 11) 红色跨 0°：H=178 应判红（red 第二段），H=5 也应判红
    for h in (178, 5):
        img = _synth_scene((h, 200, 180))
        r = j.judge(img, box)
        check("red-wrap-%d" % h, r["color"] == "red", str(r["votes"]))

    # 12) 颜色被屏蔽（COLOR_DISABLED）时不参评
    cfg2 = _cfg_stub()
    cfg2.COLOR_DISABLED = frozenset(["green"])
    j2 = ColorJudge(cfg2)
    r = j2.judge(rgb, box)
    check("disabled-green", r["color"] != "green", str(r["color"]))

    print("color_backend 自测：%d/%d 通过" % (ok, total))
    for f in fails:
        print("  ✗", f)
    return ok == total


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="颜色判定后端（深度掩膜 + IR 剔高光）自测")
    ap.add_argument("--selftest", action="store_true", help="跑合成场景自测（不开相机）")
    args = ap.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())