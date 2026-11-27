#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Windows PC 双目标定：两个 UVC 流或一个左右拼接（SBS）流均可。

这项标定不经过串口；COM 口仅用于 H7。棋盘参数默认沿用单目标定：
9x9 个内角、每格 20 mm。采 15~25 组，两目必须同时看到完整棋盘。

示例：
  # 一个 UVC 流中左、右画面左右拼接（常见于双目相机）
  python calib_stereo.py --layout sbs --camera-index 1
  # 两个 DirectShow 视频设备分别是左右目
  python calib_stereo.py --layout separate --left-index 1 --right-index 2

按 SPACE 收一组，c 试算，s 解算并保存，d 删除最后一组，q 退出。
输出 camera_stereo_near.json；其中含左右内参、R/T、校正矩阵和 Q。
"""

import argparse
import io
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import calib_intrinsic as CI


def _console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _object_points(cols, rows, square):
    return CI.obj_points(cols, rows, square).astype(np.float32)


def _corner_order(corners, cols, rows, mode):
    """只重排物理棋盘角点的对应关系，不翻转原始图像坐标。"""
    grid = corners.reshape(rows, cols, 2)
    if mode == "flip_h":
        grid = grid[:, ::-1]
    elif mode == "flip_v":
        grid = grid[::-1, :]
    elif mode == "rotate180":
        grid = grid[::-1, ::-1]
    return grid.reshape(-1, 2).copy()


def _calibrate(samples, cfg):
    if len(samples) < 6:
        raise ValueError("至少需要 6 组有效棋盘图")
    obj = [_object_points(cfg["cols"], cfg["rows"], cfg["square"])
           for _ in samples]
    left = [a.reshape(-1, 1, 2).astype(np.float32) for a, _b in samples]
    right = [b.reshape(-1, 1, 2).astype(np.float32) for _a, b in samples]
    size = tuple(cfg["size"])
    mono_flags = cv2.CALIB_ZERO_TANGENT_DIST
    rms_l, K1, D1, _rv1, _tv1 = cv2.calibrateCamera(obj, left, size, None, None,
                                                      flags=mono_flags)
    rms_r, K2, D2, _rv2, _tv2 = cv2.calibrateCamera(obj, right, size, None, None,
                                                      flags=mono_flags)
    flags = cv2.CALIB_FIX_INTRINSIC
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj, left, right, K1, D1, K2, D2, size, criteria=term, flags=flags)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    rect_err = _rectified_y_error(left, right, K1, D1, K2, D2, R1, R2, P1, P2)
    return {
        "K1": K1, "D1": D1, "K2": K2, "D2": D2, "R": R, "T": T,
        "E": E, "F": F, "R1": R1, "R2": R2, "P1": P1, "P2": P2,
        "Q": Q, "roi1": roi1, "roi2": roi2,
        "mono_rms_left": float(rms_l), "mono_rms_right": float(rms_r),
        "stereo_rms": float(stereo_rms), "rectified_y_error_px": rect_err,
    }


def _rectified_y_error(left, right, K1, D1, K2, D2, R1, R2, P1, P2):
    errs = []
    for a, b in zip(left, right):
        ua = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ub = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
        errs.extend(np.abs(ua[:, 1] - ub[:, 1]).tolist())
    return float(np.mean(errs)) if errs else float("inf")


def _tolist(value):
    return np.asarray(value).astype(float).tolist()


def _save(result, cfg, args, path):
    T = result["T"].reshape(-1)
    data = {
        "format": "opencv_stereo_calibration_v1",
        "layout": args.layout,
        "size": list(cfg["size"]),
        "chessboard": [cfg["cols"], cfg["rows"], cfg["square"]],
        "n_pairs": len(cfg["samples"]),
        "right_corner_order": args.right_corner_order,
        "baseline_mm": float(np.linalg.norm(T)),
        "left": {"mtx": _tolist(result["K1"]), "dist": _tolist(result["D1"]),
                 "reproj_error": result["mono_rms_left"]},
        "right": {"mtx": _tolist(result["K2"]), "dist": _tolist(result["D2"]),
                  "reproj_error": result["mono_rms_right"]},
        "R": _tolist(result["R"]), "T": _tolist(result["T"]),
        "E": _tolist(result["E"]), "F": _tolist(result["F"]),
        "R1": _tolist(result["R1"]), "R2": _tolist(result["R2"]),
        "P1": _tolist(result["P1"]), "P2": _tolist(result["P2"]),
        "Q": _tolist(result["Q"]),
        "roi_left": [int(v) for v in result["roi1"]],
        "roi_right": [int(v) for v in result["roi2"]],
        "stereo_rms": result["stereo_rms"],
        "rectified_y_error_px": result["rectified_y_error_px"],
        "note": "T 的单位与棋盘格 square 相同；本工具默认 mm。",
    }
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("[保存] %s" % path)


class StereoSource(object):
    def __init__(self, args):
        self.args = args
        self.left = None
        self.right = None

    def open(self):
        from pc_sort import UvcCamera
        if self.args.layout == "sbs":
            self.left = UvcCamera(self.args.camera_index, self.args.width, self.args.height,
                                  self.args.fps)
            self.left.open()
            print("[相机] SBS 单流：%s" % self.left.note())
        else:
            if self.args.left_index is None or self.args.right_index is None:
                raise ValueError("separate 模式必须给 --left-index 和 --right-index")
            self.left = UvcCamera(self.args.left_index, self.args.width, self.args.height,
                                  self.args.fps)
            self.right = UvcCamera(self.args.right_index, self.args.width, self.args.height,
                                   self.args.fps)
            self.left.open()
            try:
                self.right.open()
            except Exception:
                self.left.close()
                raise
            print("[相机] 左目：%s；右目：%s" % (self.left.note(), self.right.note()))

    def read(self):
        if self.args.layout == "sbs":
            ok, frame = self.left.read()
            if not ok:
                return False, None, None
            h, w = frame.shape[:2]
            if w < 2 or w % 2:
                raise RuntimeError("SBS 图宽必须是偶数，实际 %dx%d" % (w, h))
            half = w // 2
            return True, frame[:, :half].copy(), frame[:, half:].copy()
        ok1, a = self.left.read()
        ok2, b = self.right.read()
        if not ok1 or not ok2:
            return False, None, None
        if a.shape[:2] != b.shape[:2]:
            raise RuntimeError("左右分辨率不同：左 %s，右 %s" % (a.shape[:2], b.shape[:2]))
        return True, a, b

    def close(self):
        if self.left:
            self.left.close()
        if self.right:
            self.right.close()


def _draw(frame, corners, cols, rows, color):
    out = frame.copy()
    if corners is not None:
        cv2.drawChessboardCorners(out, (cols, rows), corners.reshape(-1, 1, 2), True)
        x, y = corners[0].astype(int)
        cv2.circle(out, (int(x), int(y)), 7, color, 2)
    return out


def _overlay(left, right, cl, cr, cfg, msg, count, min_samples, order):
    a = _draw(left, cl, cfg["cols"], cfg["rows"], (0, 255, 0))
    b = _draw(right, cr, cfg["cols"], cfg["rows"], (0, 255, 0))
    view = np.hstack([a, b])
    cv2.rectangle(view, (0, 0), (view.shape[1], 49), (0, 0, 0), -1)
    cv2.putText(view, "pairs %d/%d  %s" % (count, min_samples, msg), (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(view, "SPACE=capture c=solve s=save d=delete o=right order:%s q=quit" % order,
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1, cv2.LINE_AA)
    return view


def _add_pair(samples, left, right):
    if left is None or right is None:
        return "两目都必须检出完整棋盘", False
    if not samples:
        samples.append((left, right))
        return "已采集第 1 组", True
    tr, angle, scale = min(CI.pose_delta(old_l, left) for old_l, _old_r in samples)
    if tr <= 30 and angle <= 8 and scale <= .05:
        return "太像了（平移%.0fpx 转角%.1f° 缩放%.1f%%）" % (tr, angle, scale * 100), False
    samples.append((left, right))
    return "已采集第 %d 组" % len(samples), True


def _report(result):
    print("\n=== 双目标定结果 ===")
    print("左/右单目 RMS：%.3f / %.3f px" %
          (result["mono_rms_left"], result["mono_rms_right"]))
    print("双目 RMS：%.3f px（< 1.0 较好）" % result["stereo_rms"])
    print("校正后同名角点 Y 误差：%.3f px（< 0.5 较好，< 1.0 可用）" %
          result["rectified_y_error_px"])
    print("基线：%.2f mm" % float(np.linalg.norm(result["T"])))


def _selftest():
    rng = np.random.default_rng(7)
    cfg = {"cols": 9, "rows": 6, "square": 20.0, "size": (640, 480)}
    K1 = np.array([[600., 0, 318.], [0, 602., 241.], [0, 0, 1.]])
    K2 = np.array([[605., 0, 322.], [0, 603., 239.], [0, 0, 1.]])
    D1 = np.array([.02, -.01, 0., 0., 0.])
    D2 = np.array([.01, -.005, 0., 0., 0.])
    R = cv2.Rodrigues(np.array([.004, -.007, .002]))[0]
    T = np.array([[-75.], [.2], [1.]])
    obj = _object_points(cfg["cols"], cfg["rows"], cfg["square"])
    samples = []
    for _ in range(18):
        rv = rng.uniform([-.35, -.35, -.2], [.35, .35, .2]).reshape(3, 1)
        tv = rng.uniform([-60, -45, 430], [60, 45, 700]).reshape(3, 1)
        pl, _ = cv2.projectPoints(obj, rv, tv, K1, D1)
        Rb, _ = cv2.Rodrigues(rv)
        rr, _ = cv2.Rodrigues(R @ Rb)
        pr, _ = cv2.projectPoints(obj, rr, R @ tv + T, K2, D2)
        samples.append((pl.reshape(-1, 2).astype(np.float32) + rng.normal(0, .08, pl.shape[1:]),
                        pr.reshape(-1, 2).astype(np.float32) + rng.normal(0, .08, pr.shape[1:])))
    result = _calibrate(samples, cfg)
    _report(result)
    ok = result["stereo_rms"] < .5 and result["rectified_y_error_px"] < .5
    print("自测%s" % ("通过" if ok else "失败"))
    return 0 if ok else 1


def _parser():
    p = argparse.ArgumentParser(description="双目标定（无需 COM 串口）")
    p.add_argument("--layout", choices=("sbs", "separate"), default="sbs",
                   help="sbs=一个流左右拼接；separate=两个视频设备")
    p.add_argument("--camera-index", type=int, default=1, help="SBS 相机 DirectShow index")
    p.add_argument("--left-index", type=int, default=None)
    p.add_argument("--right-index", type=int, default=None)
    p.add_argument("--width", type=int, default=1280,
                   help="SBS 为总宽；separate 为每目宽")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--cols", type=int, default=9, help="棋盘内角列数")
    p.add_argument("--rows", type=int, default=9, help="棋盘内角行数")
    p.add_argument("--square", type=float, default=20.0, help="格子边长 mm")
    p.add_argument("--min-samples", type=int, default=15)
    p.add_argument("--right-corner-order", choices=("normal", "flip_h", "flip_v", "rotate180"),
                   default="normal", help="右目棋盘角点顺序不一致时才调整")
    p.add_argument("--out", default=None)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv=None):
    _console()
    args = _parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    src = StereoSource(args)
    try:
        src.open()
    except Exception as e:
        print("[相机] 打不开：%s" % e)
        return 2
    samples = []
    cfg = {"cols": args.cols, "rows": args.rows, "square": args.square, "size": None,
           "samples": samples}
    win = "calib_stereo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1200, 600)
    msg = "双目都对准棋盘，按 SPACE 采集"
    orders = ("normal", "flip_h", "flip_v", "rotate180")
    try:
        while True:
            ok, left, right = src.read()
            if not ok:
                continue
            if cfg["size"] is None:
                cfg["size"] = (left.shape[1], left.shape[0])
                print("[分辨率] 每目 %dx%d" % cfg["size"])
            cl = CI.detect(left, args.cols, args.rows)
            cr_raw = CI.detect(right, args.cols, args.rows)
            cr = _corner_order(cr_raw, args.cols, args.rows, args.right_corner_order) if cr_raw is not None else None
            view = _overlay(left, right, cl, cr, cfg, msg, len(samples), args.min_samples,
                            args.right_corner_order)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xff
            if key == ord(" "):
                msg, _added = _add_pair(samples, cl, cr)
            elif key == ord("d") and samples:
                samples.pop()
                msg = "删掉最后一组，剩 %d 组" % len(samples)
            elif key == ord("o"):
                pos = (orders.index(args.right_corner_order) + 1) % len(orders)
                args.right_corner_order = orders[pos]
                msg = "右目角点顺序 -> %s（切换后请重新采集）" % args.right_corner_order
                samples[:] = []
            elif key in (ord("c"), ord("s")):
                try:
                    result = _calibrate(samples, cfg)
                    _report(result)
                    msg = "试算完成：双目 RMS %.3f" % result["stereo_rms"]
                    if key == ord("s"):
                        out = args.out or os.path.join(GC_ROOT, "camera_stereo_near.json")
                        _save(result, cfg, args, out)
                        break
                except (ValueError, cv2.error) as e:
                    msg = "解算失败：%s" % e
                    print("[解算] %s" % e)
            elif key == ord("q"):
                break
    finally:
        src.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
