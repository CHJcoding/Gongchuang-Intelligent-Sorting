#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PC 端相机内参标定（棋盘格）。

为什么要 PC 端重标：内参只跟"镜头 + 对焦 + 分辨率"有关，跟装在哪无关。
只要换了相机、改了对焦、换了分辨率，或者在别的电脑上换了另一只 C100，
就必须重标；否则边缘会有几 mm 系统性偏移（板子上那组旧内参就是因为
前向映射在 r≈1.1 处折叠，把直线掰弯了，被判定作废）。

用法：
  # 1) 对着相机拍 12~20 张棋盘格（不同角度/位置/距离），边拍边看提示
  python pc/calib_intrinsic.py --role near

  # 2) 拍完按 c 解算、s 保存 → camera_intrinsic_near.json
  #    同时会打印 H-mean（单应残余）与各半径档的残余，判断能不能用

  # 没有相机时：用现成图片目录
  python pc/calib_intrinsic.py --role near --replay D:/shots/board

  # 只做归一化：验证一套已标定参数
  python pc/calib_intrinsic.py --check camera_intrinsic_near.json

判据（和当初淘汰旧内参用的是同一套）：
  - reproj（重投影 RMS）< 0.5 px
  - H-mean（去畸变后平面单应的残余）< 1.5 px，越小越好
  - 可逆半径 > 1.6（画面四角半径约 1.56，超了就是靠外推）
  - 各向异性（等半径 8 方向的修正量 max/min）< 1.5，接近 1 才说明没被
    "手持打印纸不平"污染成切向项
"""

import argparse
import glob
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GC_ROOT, "rdk", "vision_sorter"))

import cv2  # noqa: E402

import pc_config as PC  # noqa: E402

# 变异模型：flags 决定放开哪些畸变系数
VARIANTS = {
    "free": 0,
    "no_tangent": cv2.CALIB_ZERO_TANGENT_DIST,
    "no_tangent_no_k3": cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    "radial_only": cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
                   | cv2.CALIB_FIX_PRINCIPAL_POINT,
}


# ============================ 棋盘 / 检测 ============================
def obj_points(cols, rows, square_mm):
    """棋盘内角点的三维坐标（z=0，单位 mm）。"""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return objp


def detect(gray, cols, rows):
    """返回 (N,2) 亚像素角点；失败返回 None。传彩色图也行，内部转灰度。"""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not ok:
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
        if not ok or corners is None:
            return None
        return corners.reshape(-1, 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return corners.reshape(-1, 2).astype(np.float32)


def pose_delta(c0, c1):
    """两张图之间棋盘"变了多少"：平移 px / 旋转 deg / 尺度比。"""
    if c0 is None or c1 is None:
        return 1e9, 1e9, 1e9
    m0, m1 = c0.mean(axis=0), c1.mean(axis=0)
    tr = float(np.linalg.norm(m0 - m1))
    s0 = float(np.linalg.norm(c0.std(axis=0)))
    s1 = float(np.linalg.norm(c1.std(axis=0)))
    scale = abs(s1 / s0 - 1.0) if s0 > 1e-6 else 1e9
    ang = 0.0
    try:
        h = cv2.getAffineTransform(c0[:3], c1[:3])
        ang = abs(np.degrees(np.arctan2(h[1, 0], h[0, 0])))
        ang = min(ang, 360 - ang)
    except Exception:
        ang = 0.0
    return tr, ang, scale


# ============================ 解算 ============================
def calibrate(samples, cols, rows, square_mm, flags=0, size=(640, 480)):
    objp = obj_points(cols, rows, square_mm)
    obj = [objp.copy() for _ in samples]
    img = [s.reshape(-1, 1, 2).astype(np.float32) for s in samples]
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj, img, (int(size[0]), int(size[1])), None, None, flags=flags)
    per_image = []
    for i, (o, p, rv, tv) in enumerate(zip(obj, img, rvecs, tvecs)):
        proj, _ = cv2.projectPoints(o, rv, tv, K, D)
        e = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - p.reshape(-1, 2),
                                         axis=1)))
        per_image.append(e)
    return K, D, float(rms), per_image


def undistort_pts(pts, K, D, size=(640, 480)):
    """去畸变（输出仍在像素坐标，P=K）。"""
    p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    out = cv2.undistortPoints(p, K, D, P=K)
    return out.reshape(-1, 2)


def homography_residual(samples, K, D, cols, rows, square_mm):
    """去畸变后，平面棋盘的角点应能被一个 2D 单应精确解释 → 平均残余 px。

    这个量不参与标定拟合，是独立判据：旧内参 2.498px、板上新解 1.262px、
    不去畸变 1.871px —— 旧内参比不去畸变更差，说明它在"把直线掰弯"。
    """
    objp = obj_points(cols, rows, square_mm)[:, :2]
    errs = []
    for s in samples:
        u = undistort_pts(s, K, D)
        H, _ = cv2.findHomography(objp, u, 0)
        if H is None:
            continue
        proj = cv2.perspectiveTransform(objp.reshape(-1, 1, 2), H).reshape(-1, 2)
        errs.append(float(np.mean(np.linalg.norm(proj - u, axis=1))))
    return float(np.mean(errs)) if errs else float("nan")


def invertible_radius(K, D, hi=3.0, step=0.005):
    """前向畸变半径随 r 单调增长的最大 r（超过就折叠，undistort 返回垃圾）。"""
    d = np.asarray(D, np.float64).ravel()
    k1, k2 = d[0], d[1]
    k3 = d[4] if d.size >= 5 else 0.0
    prev = -1.0
    r = 0.0
    while r < hi:
        rd = r * (1 + k1 * r ** 2 + k2 * r ** 4 + k3 * r ** 6)
        if rd <= prev:
            break
        prev = rd
        r += step
    return float(r), float(prev)          # (r_max, 对应像素半径)


def anisotropy(K, D, r=0.5, n=8):
    """等半径 n 个方向的修正量 max/min（各向同性 = 1.0）。"""
    cx, cy, fx, fy = K[0, 2], K[1, 2], K[0, 0], K[1, 1]
    mags = []
    for i in range(n):
        a = 2 * np.pi * i / n
        u = cx + fx * r * np.cos(a)
        v = cy + fy * r * np.sin(a)
        out = undistort_pts(np.array([[u, v]], np.float32), K, D)[0]
        mags.append(float(np.hypot(out[0] - u, out[1] - v)))
    return float(max(mags) / max(1e-6, min(mags))), mags


def coverage(samples, K):
    """样本覆盖到的归一化半径分布。"""
    cx, cy, fx, fy = K[0, 2], K[1, 2], K[0, 0], K[1, 1]
    rs = []
    for s in samples:
        rs.append(np.linalg.norm((s - np.array([cx, cy], np.float32))
                                 / np.array([fx, fy], np.float32), axis=1))
    allr = np.concatenate(rs)
    p50, p90 = np.percentile(allr, 50), np.percentile(allr, 90)
    return {"p50": float(p50), "p90": float(p90), "max": float(allr.max())}


# ============================ 保存 ============================
def build_json(K, D, rms, per_image, samples, cfg, model, extra):
    cov = coverage(samples, K)
    rmax, rpx = invertible_radius(K, D)
    aniso, _mags = anisotropy(K, D)
    hmean = homography_residual(samples, K, D, cfg["cols"], cfg["rows"],
                                cfg["square"])
    valid_radius = min(1.0, cov["p90"] + 0.08)
    data = {
        "fx": float(K[0, 0]), "fy": float(K[1, 1]),
        "cx": float(K[0, 2]), "cy": float(K[1, 2]),
        "mtx": [[float(v) for v in row] for row in K],
        "dist": [float(v) for v in np.asarray(D).ravel()],
        "reproj_error": rms,
        "size": [int(cfg["width"]), int(cfg["height"])],
        "chessboard": [int(cfg["cols"]), int(cfg["rows"]), float(cfg["square"])],
        "n_images": len(samples),
        "model": model,
        "per_image_err": [round(float(e), 4) for e in per_image],
        "radial_coverage": cov,
        "invertible_radius_px": rpx,
        "valid_radius": valid_radius,
        "metrics": {
            "homography_mean_px": hmean,
            "invertible_r": rmax,
            "anisotropy_at_r0.5": aniso,
        },
        "note": "PC 端标定；valid_radius 之外的像素属于外推，不建议用于定位",
    }
    data.update(extra or {})
    return data, hmean, aniso


def save_json(data, path):
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("[保存] %s" % path)


# ============================ 采集 ============================
class Collector(object):
    """边拍边看：只有"pose 变化足够大"的帧才收，避免 12 张都一样。"""

    def __init__(self, cfg, min_samples=12):
        self.cfg = cfg
        self.samples = []
        self.min_samples = min_samples
        self.rejected = 0

    def try_add(self, corners):
        if corners is None:
            return "没找到棋盘", False
        if not self.samples:
            self.samples.append(corners)
            return "已采集 #1", True
        best = min(pose_delta(c, corners) for c in self.samples)
        tr, ang, sc = best
        need = (tr > 30) or (ang > 8) or (sc > 0.05)
        if not need:
            self.rejected += 1
            return ("太像了（平移%.0fpx 转角%.1f° 缩放%.1f%%）"
                    % (tr, ang, sc * 100)), False
        self.samples.append(corners)
        return ("已采集 #%d（平移%.0fpx 转角%.1f°）"
                % (len(self.samples), tr, ang)), True


def grab_loop_get(frame, cfg):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return detect(gray, cfg["cols"], cfg["rows"])


def draw_overlay(frame, corners, msg, n, need):
    vis = frame.copy()
    if corners is not None:
        cv2.drawChessboardCorners(vis, (need["cols"], need["rows"]),
                                  corners.reshape(-1, 1, 2), True)
    bar = "样本 %d/%d  %s" % (n, need["min"], msg)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, bar, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, "SPACE=拍 c=解算 s=保存 d=删最后 q=退出",
                (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return vis


# ============================ 自测 ============================
def selftest():
    """不依赖相机：用已知内参把棋盘投到虚拟像平面，检验解算链路。"""
    rng = np.random.default_rng(0)
    cols, rows, sq = 9, 6, 24.0
    W, H = 640, 480
    K_true = np.array([[315.0, 0, 320.4], [0, 317.0, 255.4], [0, 0, 1]])
    D_true = np.array([0.239, -0.381, 0.0, 0.0, 0.239])

    objp = obj_points(cols, rows, sq)
    samples = []
    for _ in range(14):
        rv = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                       rng.uniform(-0.3, 0.3)])
        tv = np.array([rng.uniform(-60, 60), rng.uniform(-45, 45),
                       rng.uniform(330, 430)])
        imgp, _ = cv2.projectPoints(objp, rv, tv, K_true, D_true)
        pts = imgp.reshape(-1, 2) + rng.normal(0, 0.2, (len(objp), 2))  # 0.2px 噪声
        samples.append(pts.astype(np.float32))

    K, D, rms, per = calibrate(samples, cols, rows, sq,
                               flags=cv2.CALIB_ZERO_TANGENT_DIST, size=(W, H))
    fx_err = abs(K[0, 0] - K_true[0, 0]) / K_true[0, 0]
    fy_err = abs(K[1, 1] - K_true[1, 1]) / K_true[1, 1]
    hmean = homography_residual(samples, K, D, cols, rows, sq)
    rmax, _rpx = invertible_radius(K, D)
    aniso, _ = anisotropy(K, D)

    print("fx %.2f (真值 %.2f, 误差 %.2f%%)" % (K[0, 0], K_true[0, 0], fx_err * 100))
    print("fy %.2f (真值 %.2f, 误差 %.2f%%)" % (K[1, 1], K_true[1, 1], fy_err * 100))
    print("reproj %.3f px / H-mean %.3f px / 可逆 r %.2f / 各向异性 %.3f"
          % (rms, hmean, rmax, aniso))

    fails = []
    if fx_err > 0.01:
        fails.append("fx 误差 %.2f%% > 1%%" % (fx_err * 100))
    if fy_err > 0.01:
        fails.append("fy 误差 %.2f%% > 1%%" % (fy_err * 100))
    if hmean > 1.5:
        fails.append("H-mean %.2f > 1.5" % hmean)
    if rmax < 1.6:
        fails.append("可逆半径 %.2f < 1.6" % rmax)
    if aniso > 1.5:
        fails.append("各向异性 %.2f > 1.5" % aniso)

    # 检测器自测：画一张合成棋盘，看能不能检出来
    board = _render_board(cols, rows, 40, 640, 480)
    got = detect(board, cols, rows)  # 传彩色图，内部转灰度
    if got is None or len(got) != cols * rows:
        fails.append("合成棋盘检测失败")
    else:
        print("合成棋盘检出 %d 个角点" % len(got))

    print("\n自测%s" % ("通过" if not fails else "失败：" + "; ".join(fails)))
    return 0 if not fails else 1


def _render_board(cols, rows, cell, W, H):
    """画一张干净的黑白棋盘（用于检测器自测）。"""
    img = np.full((H, W), 255, np.uint8)
    x0 = (W - cols * cell) // 2
    y0 = (H - rows * cell) // 2
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x, y = x0 + c * cell, y0 + r * cell
                cv2.rectangle(img, (x, y), (x + cell, y + cell), 0, -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ============================ 校验已有参数 ============================
def check_existing(path):
    if not os.path.isfile(path):
        print("文件不存在：%s" % path)
        return 2
    d = json.load(io.open(path, encoding="utf-8"))
    K = np.array(d["mtx"], np.float64)
    D = np.array(d["dist"], np.float64)
    rmax, rpx = invertible_radius(K, D)
    aniso, mags = anisotropy(K, D)
    print("文件      %s" % path)
    print("fx/fy/cx/cy %.2f %.2f %.2f %.2f"
          % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("dist      %s" % np.round(D, 5).tolist())
    print("可逆半径  r=%.3f（像素半径 %.1f）" % (rmax, rpx))
    print("各向异性  %.3f  8 方向修正量 %s"
          % (aniso, np.round(mags, 2).tolist()))
    print("valid_radius %s" % d.get("valid_radius"))
    ok = (rmax > 1.6) and (aniso < 1.5)
    print("\n结论：%s" % ("可用于定位" if ok else "不建议用于定位（折叠/各向异性）"))
    return 0 if ok else 1


# ============================ 入口 ============================
def build_parser():
    p = argparse.ArgumentParser(description="PC 端相机内参标定")
    p.add_argument("--role", default="near", choices=["near", "top"])
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--square", type=float, default=20.0, help="格子边长 mm")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--camera-index", type=int, default=None)
    p.add_argument("--replay", default=None, help="用图片目录代替相机")
    p.add_argument("--min-samples", type=int, default=12)
    p.add_argument("--variant", default="no_tangent", choices=list(VARIANTS))
    p.add_argument("--try-variants", action="store_true",
                   help="四种畸变模型都跑一遍，给出对比表")
    p.add_argument("--out", default=None)
    p.add_argument("--check", default=None, help="校验已有内参 json")
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    sys.path.insert(0, HERE)
    from pc_sort import setup_console
    setup_console()

    if args.selftest:
        return selftest()
    if args.check:
        return check_existing(args.check)

    cfg = {"cols": args.cols, "rows": args.rows, "square": args.square,
           "width": args.width, "height": args.height}
    out = args.out or os.path.join(GC_ROOT, "camera_intrinsic_%s.json" % args.role)
    print("[目标] %s（%dx%d，棋盘 %dx%d，格 %0.1fmm）"
          % (out, args.width, args.height, args.cols, args.rows, args.square))

    if args.replay:
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            files += glob.glob(os.path.join(args.replay, ext))
        files = sorted(files)
        if not files:
            print("目录里没有图片：%s" % args.replay)
            return 2
        col = Collector(cfg, args.min_samples)
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            c = grab_loop_get(img, cfg)
            msg, _ok = col.try_add(c)
            print("%-28s %s" % (os.path.basename(f), msg))
        return _finish(col, cfg, args, out)

    from pc_sort import GeminiCamera, UvcCamera
    import cameras
    cfg_role = PC.CAMERAS[args.role]
    if (cfg_role.get("kind") or "uvc").lower() == "gemini":
        cam = GeminiCamera(cfg_role)
        print("[相机] 使用 Orbbec SDK：Gemini RGB 流（不需要 COM 或 UVC index）")
    else:
        idx, why = cameras.resolve_index(
            name=cfg_role.get("name"),
            index=args.camera_index if args.camera_index is not None else cfg_role.get("index"))
        cfg_role["index"] = idx
        print("[相机] %s" % why)
        cam = UvcCamera(idx, args.width, args.height, 30)
    try:
        cam.open()
    except Exception as e:
        print("[相机] 打不开：%s" % e)
        return 2
    print("[相机] %s" % cam.note())

    col = Collector(cfg, args.min_samples)
    need = {"cols": cfg["cols"], "rows": cfg["rows"], "min": args.min_samples}
    win = "calib_intrinsic"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 900, 700)
    msg = "把棋盘格摆进画面，SPACE 拍"
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                continue
            # SDK/设备可能只接受默认 profile；以实际帧尺寸作为解算尺寸。
            if (cfg["width"], cfg["height"]) != (frame.shape[1], frame.shape[0]):
                cfg["width"], cfg["height"] = frame.shape[1], frame.shape[0]
                print("[分辨率] 使用实际帧尺寸 %dx%d" % (cfg["width"], cfg["height"]))
            corners = grab_loop_get(frame, cfg)
            vis = draw_overlay(frame, corners, msg, len(col.samples), need)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                msg, _added = col.try_add(corners)
            elif key == ord("d"):
                if col.samples:
                    col.samples.pop()
                    msg = "删掉一张，剩 %d 张" % len(col.samples)
            elif key == ord("s"):
                rc, msg = _finish(col, cfg, args, out, quiet=True)
                if rc == 0:
                    break
            elif key == ord("c"):
                rc, msg = _preview_calib(col, cfg)
            elif key == ord("q"):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
    return 0


def _preview_calib(col, cfg):
    """只解算不落盘，把数字打出来看看。"""
    if len(col.samples) < 6:
        return 1, "样本太少（%d 张）" % len(col.samples)
    K, D, rms, per = calibrate(col.samples, cfg["cols"], cfg["rows"],
                               cfg["square"], flags=VARIANTS["no_tangent"],
                               size=(cfg["width"], cfg["height"]))
    hmean = homography_residual(col.samples, K, D, cfg["cols"], cfg["rows"],
                                cfg["square"])
    rmax, _ = invertible_radius(K, D)
    aniso, _ = anisotropy(K, D)
    print("\n[试算] fx=%.2f fy=%.2f cx=%.2f cy=%.2f"
          % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("       reproj=%.3f  H-mean=%.3f  可逆r=%.2f  各向异性=%.3f"
          % (rms, hmean, rmax, aniso))
    print("       逐图误差 %s" % np.round(per, 3).tolist())
    return 0, "试算 reproj=%.2f H=%.2f" % (rms, hmean)


def _finish(col, cfg, args, out, quiet=False):
    if len(col.samples) < 6:
        return 1, "样本太少（%d 张）" % len(col.samples)
    rows = []
    variants = list(VARIANTS) if args.try_variants else [args.variant]
    best = None
    for name in variants:
        try:
            K, D, rms, per = calibrate(col.samples, cfg["cols"], cfg["rows"],
                                       cfg["square"], flags=VARIANTS[name],
                                       size=(cfg["width"], cfg["height"]))
        except cv2.error as e:
            print("[%s] 解算失败：%s" % (name, e))
            continue
        hmean = homography_residual(col.samples, K, D, cfg["cols"], cfg["rows"],
                                    cfg["square"])
        rmax, _ = invertible_radius(K, D)
        aniso, _ = anisotropy(K, D)
        rows.append((name, K[0, 0], hmean, rmax, aniso, K, D, rms, per))
        print("[%-18s] fx=%7.2f  reproj=%.3f  H-mean=%.3f  可逆r=%6.2f  各向异=%.3f"
              % (name, K[0, 0], rms, hmean, rmax, aniso))
    if not rows:
        return 1, "全部模型解算失败"
    if args.try_variants:
        # 选：各向异性合格前提下 H-mean 最小
        cand = [r for r in rows if r[4] <= 1.5 and r[3] > 1.6] or rows
        best = min(cand, key=lambda r: r[2])
        print("[选择] %s（H-mean 最小，且各向异性/可逆半径合格）" % best[0])
    else:
        best = rows[0]

    name, _fx, hmean, rmax, aniso, K, D, rms, per = best
    data, hmean, aniso = build_json(K, D, rms, per, col.samples, cfg, name,
                                    {"checked_at_hmean": hmean})
    ok = (rms < 0.5) and (hmean < 1.5) and (rmax > 1.6) and (aniso < 1.5)
    print("\n=== 结论 ===")
    print("reproj %.3f px（<0.5 好）" % rms)
    print("H-mean %.3f px（<1.5 可用）" % hmean)
    print("可逆 r %.2f（>1.6 才能覆盖四角）" % rmax)
    print("各向异性 %.3f（<1.5 才算没被切向项污染）" % aniso)
    print("判定：%s" % ("可以用于定位" if ok else "不建议用（重拍或换更平的棋盘）"))
    if not quiet or ok:
        save_json(data, out)
    return (0 if ok else 1), ("解算完成 H=%.2f r=%.2f" % (hmean, rmax))


if __name__ == "__main__":
    sys.exit(main())
