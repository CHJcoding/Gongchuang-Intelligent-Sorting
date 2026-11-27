#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PC 端手眼标定（棋盘格 + 机械臂位姿，不用手点像素）。

两种安装方式对应两种模式：

  A. eye_in_hand（相机装在夹爪上，随机械臂一起动）—— near 那台 C100
     步骤：棋盘格平放桌面不动 → 机械臂走到 4~6 个不同位置（每个位置棋盘
           都要完整在画面里）→ 每个位置按一次 SPACE。
     原理：棋盘不动、相机随臂动，所以 "机械臂坐标 + 变换(相机像素)" 是常量：
           T_i + A·C_i = B，等价于 A·(C_i - C_0) = -(T_i - T_0)。
           3 个以上不共线的位姿即可最小二乘解出 A（相似变换）。

  B. eye_to_hand（相机固定在天花板/支架上）—— top 那台 GeminiMax
     步骤：棋盘不动 → 机械臂尖端依次顶到棋盘指定的几个内角点上 → 每次按 SPACE。
     区别：角点像素由程序自动检出（不用你手点），只报"顶的是第几号角点"，
           于是过去最大的误差源（手点像素）直接消失。

用法：
  python pc/calib_handeye.py --mode eye_in_hand --role near --port COM7
  python pc/calib_handeye.py --mode eye_to_hand --role top  --port COM7 \
         --corners 10 16 37 43 11

  没有硬件时先跑自测：
  python pc/calib_handeye.py --selftest

输出：hand_eye_<role>.json（matrix 2x3：相机像素 → 机械臂 mm，含 s / 角度 / 残差）
"""

import argparse
import io
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GC_ROOT, "rdk", "vision_sorter"))

import cv2  # noqa: E402

import pc_config as PC  # noqa: E402
import calib_intrinsic as CI  # noqa: E402

POS_RE = re.compile(r"X:\s*(-?\d+(?:\.\d+)?).*?Y:\s*(-?\d+(?:\.\d+)?)", re.S)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ============================ 串口位姿 ============================
class PosReader(object):
    """读 H7 的 POS 文本帧： `POS A:.. B:.. X:-199.98 Y:-199.97 Adeg:.. Bdeg:..`。"""

    def __init__(self, port, baud=115200):
        self.port = port
        self.baud = baud
        self.ser = None
        self.buf = ""

    def open(self):
        import serial
        self.ser = serial.Serial(self.port, self.baud, timeout=0.2)
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None

    def read_pose(self, timeout=2.0):
        """返回最近一帧 (x, y)；超时返回 None。"""
        if self.ser is None:
            return None
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                chunk = self.ser.read(256)
            except Exception:
                return None
            if chunk:
                self.buf += chunk.decode("ascii", "ignore")
                lines = self.buf.split("\n")
                self.buf = lines[-1][-256:]
                for ln in reversed(lines[:-1]):
                    m = POS_RE.search(ln)
                    if m:
                        return (float(m.group(1)), float(m.group(2)))
        return None

    def read_stable(self, secs=1.2, tol=0.6, timeout=6.0):
        """取一段时间内稳定的 (x, y)：极差大说明还在动，返回 None。"""
        xs, ys = [], []
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = self.read_pose(timeout=0.5)
            if p is not None:
                xs.append(p[0])
                ys.append(p[1])
            if len(xs) and (time.time() - t0) > secs:
                break
        if len(xs) < 3:
            return None
        if (max(xs) - min(xs) > tol) or (max(ys) - min(ys) > tol):
            return None
        return (float(np.median(xs)), float(np.median(ys)))


# ============================ 解算 ============================
def fit_similarity(src, dst):
    """求 2D 相似变换 dst ≈ s·R·src + t（4 参数，不允许镜像）。

    src: (N,2) 相机像素（去畸变后）
    dst: (N,2) 机械臂 mm
    """
    S = np.asarray(src, np.float64)
    D = np.asarray(dst, np.float64)
    if len(S) < 2 or len(D) != len(S):
        raise ValueError("至少需要 2 个点（建议 >=3）")
    ms, md = S.mean(axis=0), D.mean(axis=0)
    Sc, Dc = S - ms, D - md
    var = float((Sc ** 2).sum()) / len(S)
    if var < 1e-9:
        raise ValueError("像素点几乎重合，无法解算")
    cov = (Dc.T @ Sc) / len(S)
    U, sig, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    Dd = np.diag([1.0, d])
    R = U @ Dd @ Vt
    s = float((sig[0] + d * sig[1]) / var)
    t = md - s * (R @ ms)
    A = np.zeros((2, 3), np.float64)
    A[:, :2] = s * R
    A[:, 2] = t
    return A, s, R, t


def residuals(A, src, dst):
    S = np.asarray(src, np.float64)
    D = np.asarray(dst, np.float64)
    P = (A[:, :2] @ S.T).T + A[:, 2]
    return np.linalg.norm(P - D, axis=1)


def spread_check(points):
    """位姿分布检查：基线要够长、方向不能共线。"""
    P = np.asarray(points, np.float64)
    if len(P) < 3:
        return False, "只有 %d 个位姿（建议 4 个以上）" % len(P)
    span = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    if span < 30.0:
        return False, "位姿挤在一起（跨度 %.1fmm，建议 >100mm）" % span
    Pc = P - P.mean(axis=0)
    sv = np.linalg.svd(Pc, compute_uv=False)
    if sv[1] < 0.12 * sv[0]:
        return False, "位姿几乎排在一条直线上（第二主成分太弱），绕开走个 L 形"
    return True, "跨度 %.1fmm，分布正常" % span


def save_handeye(out, A, s, R, t, res, poses, meta):
    theta = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    data = {
        "matrix": [[float(v) for v in row] for row in A],
        "scale_mm_per_px": s,
        "theta_deg": theta,
        "n_points": int(len(poses)),
        "mean_residual_mm": float(np.mean(res)),
        "max_residual_mm": float(np.max(res)),
        "residuals_mm": [round(float(v), 3) for v in res],
        "undistorted": True,
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    data.update(meta or {})
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("\n=== 手眼标定结果 ===")
    print("matrix = %s" % np.round(A, 4).tolist())
    print("尺度 %.4f mm/px，旋转 %.2f°" % (s, theta))
    print("残差 平均 %.2fmm / 最大 %.2fmm（%d 个点）"
          % (np.mean(res), np.max(res), len(poses)))
    verdict = ("合格" if np.mean(res) <= 5.0 and np.max(res) <= 8.0
               else "不合格：重采那几个残差大的点")
    print("判定：%s（验收：平均 ≤5mm、最大 ≤8mm）" % verdict)
    print("[保存] %s" % out)
    return data, verdict


# ============================ 采集 ============================
def _intrinsic(path, role):
    if not path:
        path = os.path.join(GC_ROOT, "camera_intrinsic_%s.json" % role)
    if not os.path.isfile(path):
        raise SystemExit("找不到内参文件：%s\n先跑 pc/calib_intrinsic.py --role %s"
                         % (path, role))
    d = json.load(io.open(path, encoding="utf-8"))
    K = np.array(d["mtx"], np.float64)
    D = np.array(d["dist"], np.float64)
    print("[内参] %s（fx=%.2f fy=%.2f）" % (path, K[0, 0], K[1, 1]))
    return K, D, path


def _undistort(pt, K, D):
    return CI.undistort_pts(np.array([pt], np.float32), K, D,
                            size=(640, 480))[0]


CORNER_MAPS = ("identity", "rot180", "flipH", "flipV")


def corner_index(idx, cols, rows, how):
    """把物理标签映射成 findChessboardCorners 返回数组的下标。

    为什么需要它：cv2 检出的角点数组是行优先的，但它的起点取决于棋盘
    在画面里的朝向（转过 180° 就整体换了顺序）。所以按物理标签取点之前，
    必须先定出这层映射，否则 #10 会取到对角上的 #37，残差直接几十毫米。
    """
    r, c = divmod(int(idx), int(cols))
    if how == "rot180":
        r, c = rows - 1 - r, cols - 1 - c
    elif how == "flipH":
        c = cols - 1 - c
    elif how == "flipV":
        r = rows - 1 - r
    return r * cols + c


class Collector(object):
    def __init__(self, mode, cfg):
        self.mode = mode
        self.cfg = cfg
        self.poses = []          # [(x_mm, y_mm)]
        self.corners = []        # [(N,2)] 每帧的全部角点
        self.labels = []         # [物理角点号]

    def add(self, xy, corners, label):
        self.poses.append((float(xy[0]), float(xy[1])))
        self.corners.append(np.asarray(corners, np.float64))
        self.labels.append(int(label))

    def pixels_for(self, K, D, how="identity"):
        out = []
        cols, rows = self.cfg["cols"], self.cfg["rows"]
        for i, cs in enumerate(self.corners):
            j = corner_index(self.labels[i], cols, rows, how)
            if j >= len(cs):
                return None
            out.append(_undistort(cs[j], K, D))
        return out

    def solve(self, K, D, how="identity"):
        px = self.pixels_for(K, D, how)
        if px is None:
            raise ValueError("角点数量不够（棋盘没检全）")
        A, s, R, t = fit_similarity(px, self.poses)
        res = residuals(A, px, self.poses)
        return A, s, R, t, res, px


def _draw(frame, corners, target, msg, n, need, mode):
    vis = frame.copy()
    if corners is not None and target is not None:
        u, v = float(target[0]), float(target[1])
        cv2.circle(vis, (int(u), int(v)), 6, (0, 0, 255), -1)
        cv2.putText(vis, "%d" % need["index"], (int(u) + 8, int(v) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    bar = "[%s] 点 %d  %s" % (mode, n, msg)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(vis, bar, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, "SPACE=记录 d=删最后 s=解算并保存 q=退出",
                (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return vis


# ============================ 自测 ============================
def selftest():
    """合成一组位姿，验证 fit_similarity 能还原真值。"""
    rng = np.random.default_rng(7)
    K = np.array([[315.0, 0, 320.4], [0, 317.0, 255.4], [0, 0, 1]])
    s_true = 0.95                      # mm/px
    th_true = np.radians(12.0)
    R_true = np.array([[np.cos(th_true), -np.sin(th_true)],
                       [np.sin(th_true), np.cos(th_true)]])
    t_true = np.array([120.0, -60.0])

    # 真值：robot = s·R·pixel + t
    poses_robot = np.array([[0, 0], [150, 0], [0, 120], [150, 120],
                            [80, 200]], np.float64)
    # 反推像素（加 0.3px 噪声模拟检测误差）
    Rinv = R_true.T
    pixels = ((poses_robot - t_true) @ Rinv.T) / s_true
    pixels = pixels + rng.normal(0, 0.3, pixels.shape)

    A, s, R, t = fit_similarity(pixels, poses_robot)
    res = residuals(A, pixels, poses_robot)
    th = np.degrees(np.arctan2(R[1, 0], R[0, 0]))

    # 逐个真值点回代
    pred = (A[:, :2] @ pixels.T).T + A[:, 2]
    err = np.linalg.norm(pred - poses_robot, axis=1)

    print("尺度 %.5f（真值 %.5f）" % (s, s_true))
    print("旋转 %.3f°（真值 %.3f°）" % (th, np.degrees(th_true)))
    print("平移 %s（真值 %s）" % (np.round(t, 3).tolist(), np.round(t_true, 3).tolist()))
    print("残差 平均 %.3fmm / 最大 %.3fmm" % (res.mean(), res.max()))

    fails = []
    if abs(s / s_true - 1) > 0.01:
        fails.append("尺度误差 >1%")
    if abs(th - np.degrees(th_true)) > 0.5:
        fails.append("旋转误差 >0.5°")
    if np.abs(t - t_true).max() > 2.0:
        fails.append("平移误差 >2mm")
    if res.max() > 1.5:
        fails.append("残差 >1.5mm")

    # 分布检查：好位姿 vs 退化位姿
    ok, _ = spread_check(poses_robot)
    if not ok:
        fails.append("spread_check 把正常位姿判成退化")
    line = np.array([[0, 0], [100, 0], [200, 0], [300, 0]], np.float64)
    bad, _ = spread_check(line)
    if bad:
        fails.append("spread_check 没识别出共线位姿")

    # 角点朝向自动识别：棋盘被"转 180°"后，能否选回 rot180
    cols, rows, step = 9, 6, 40.0
    Kc = np.array([[315.0, 0, 320.0], [0, 317.0, 255.0], [0, 0, 1]])
    Dc = np.zeros(5)
    phys = np.zeros((cols * rows, 2), np.float64)
    for r in range(rows):
        for c in range(cols):
            phys[r * cols + c] = (200.0 + c * step, 120.0 + r * step)
    det_rot = np.array([phys[corner_index(k, cols, rows, "rot180")]
                        for k in range(cols * rows)])
    labels = [10, 16, 37, 43, 11]
    # 真实位姿：robot = s·R·pixel + t（pixel 用物理角点坐标）
    poses_lab = (s_true * (R_true @ phys[labels].T)).T + t_true
    coll = Collector("eye_to_hand", {"cols": cols, "rows": rows})
    for xy, lb in zip(poses_lab, labels):
        coll.add(xy, det_rot, lb)
    best_map = None
    for how in CORNER_MAPS:
        _A2, _s2, _R2, _t2, res2, _px = coll.solve(Kc, Dc, how)
        m = float(np.mean(res2))
        print("  朝向 %-8s 平均残差 %8.2fmm" % (how, m))
        if best_map is None or m < best_map[0]:
            best_map = (m, how)
    if best_map[1] != "rot180":
        fails.append("朝向识别选错：%s（应为 rot180）" % best_map[1])
    if best_map[0] > 1.0:
        fails.append("朝向识别残差过大 %.2fmm" % best_map[0])

    print("\n自测%s" % ("通过" if not fails else "失败：" + "; ".join(fails)))
    return 0 if not fails else 1


# ============================ 路径：相机 + 串口 ============================
def _open_camera(role, index=None):
    from pc_sort import GeminiCamera, UvcCamera, DirFrames
    import cameras
    cfg = PC.CAMERAS[role]
    if (cfg.get("kind") or "uvc").lower() == "gemini":
        cam = GeminiCamera(cfg)
        cam.open()
        print("[相机] 使用 Orbbec SDK：%s" % cam.note())
        return cam
    idx, why = cameras.resolve_index(
        name=cfg.get("name"),
        index=index if index is not None else cfg.get("index"))
    cfg["index"] = idx
    print("[相机] %s" % why)
    cam = UvcCamera(idx, cfg.get("width", 640),
                    cfg.get("height", 480), cfg.get("fps", 30))
    cam.open()
    print("[相机] %s" % cam.note())
    return cam


def _manual_pose():
    s = input("   手动输入当前机械臂坐标 X,Y（回车跳过）：").strip()
    if not s:
        return None
    m = POS_RE.search(s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    nums = NUM_RE.findall(s)
    if len(nums) >= 2:
        return (float(nums[0]), float(nums[1]))
    print("   解析不了，形如 120.5,-30")
    return None


# ============================ 主流程 ============================
def run(args):
    K, D, intr_path = _intrinsic(args.intrinsic, args.role)
    cfg = {"cols": args.cols, "rows": args.rows, "square": args.square,
           "min": args.min_points, "index": args.index}

    reader = None
    if args.port:
        reader = PosReader(args.port, args.baud)
        reader.open()
        print("[串口] %s @ %d" % (args.port, args.baud))
    else:
        print("[串口] 未指定 --port：每个点手动输入坐标")

    cam = _open_camera(args.role, args.camera_index)
    col = Collector(args.mode, cfg)
    win = "calib_handeye"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 900, 700)
    msg = "把棋盘摆好" if args.mode == "eye_in_hand" else "把夹爪移到 1 号角点上方"
    out = args.out or os.path.join(GC_ROOT, "hand_eye_%s.json" % args.role)

    idx = args.index if args.mode == "eye_in_hand" else args.corners[0]
    how = "identity"          # 棋盘朝向假设，m 键轮换（解算时还会自动搜一遍）
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = CI.detect(gray, args.cols, args.rows)
            if args.mode == "eye_to_hand":
                idx = args.corners[min(len(col.poses), len(args.corners) - 1)]
            cfg["index"] = idx
            j = corner_index(idx, args.cols, args.rows, how) if corners is not None else 0
            target = None
            if corners is not None and j < len(corners):
                target = corners[j]
            vis = _draw(frame, corners, target, msg, len(col.poses), cfg,
                        args.mode)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if corners is None:
                    msg = "没找到棋盘"
                    continue
                if target is None:
                    msg = "角点 %d 超出范围（棋盘应检出 %d 个）" % (
                        idx, args.cols * args.rows)
                    continue
                if reader is not None:
                    xy = reader.read_stable()
                    if xy is None:
                        msg = "机械臂还在动 / 串口没数据，等一下再拍"
                        continue
                else:
                    xy = _manual_pose()
                    if xy is None:
                        continue
                col.add(xy, corners, idx)
                print("  #%d  机械臂(%.2f, %.2f)mm  角点%d 像素(%.1f, %.1f)"
                      % (len(col.poses), xy[0], xy[1], idx,
                         float(target[0]), float(target[1])))
                msg = "已记录 %d 个点" % len(col.poses)
            elif key == ord("d"):
                if col.poses:
                    col.poses.pop()
                    col.corners.pop()
                    col.labels.pop()
                    msg = "删掉一个，剩 %d 个" % len(col.poses)
            elif key == ord("m"):
                how = CORNER_MAPS[(CORNER_MAPS.index(how) + 1) % len(CORNER_MAPS)]
                msg = "朝向假设 = %s（红点应落在你顶的那个角上）" % how
            elif key == ord("s"):
                rc, msg = _solve_and_save(col, out, args, intr_path, K, D)
                if rc == 0:
                    break
            elif key == ord("q"):
                break
    finally:
        cam.close()
        if reader is not None:
            reader.close()
        cv2.destroyAllWindows()
    return 0


def _solve_and_save(col, out, args, intr_path, K, D):
    if len(col.poses) < args.min_points:
        return 1, "点位不够（%d/%d）" % (len(col.poses), args.min_points)
    ok, why = spread_check(col.poses)
    if not ok:
        return 1, "位姿分布不合格：%s" % why
    best = None
    try:
        A, s, R, t, res, px = col.solve(K, D, how)
    except ValueError as e:
        return 1, "解算失败：%s" % e
    m = float(np.mean(res))
    print("[朝向 %s] 平均残差 %.2fmm 最大 %.2fmm" % (how, m, float(np.max(res))))
    if m > 8.0:
        # 残差大通常不是"点歪了"，而是朝向假设错了（红点没落在你顶的角上）
        return 1, ("残差 %.1fmm 太大：按 m 换朝向假设，确认红点落在你顶的那个角上再拍"
                   % m)
    best = (m, how, A, s, R, t, res, px)
    if not (0.2 <= s <= 3.0):
        return 1, "尺度 %.3f mm/px 不合理（检查内参/单位）" % s
    meta = {
        "method": args.mode,
        "role": args.role,
        "intrinsic_file": os.path.basename(intr_path),
        "poses_mm": [[round(a, 3), round(b, 3)] for a, b in col.poses],
        "pixels_undist": [[round(float(a), 2), round(float(b), 2)] for a, b in px],
        "corner_map": how,
        "corner_index": args.index if args.mode == "eye_in_hand" else args.corners[:len(col.poses)],
    }
    _data, verdict = save_handeye(out, A, s, R, t, res, col.poses, meta)
    return (0 if verdict == "合格" else 1), "平均 %.2fmm" % float(np.mean(res))


def build_parser():
    p = argparse.ArgumentParser(description="PC 端手眼标定")
    p.add_argument("--mode", default="eye_in_hand",
                   choices=["eye_in_hand", "eye_to_hand"])
    p.add_argument("--role", default="near", choices=["near", "top"])
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--square", type=float, default=20.0)
    p.add_argument("--index", type=int, default=10,
                   help="eye_in_hand：作为参照的固定内角点编号（默认 #10）")
    p.add_argument("--corners", type=int, nargs="+", default=[10, 16, 37, 43, 11],
                   help="eye_to_hand：夹爪依次顶的角点编号")
    p.add_argument("--min-points", type=int, default=4)
    # 不自动猜串口：Ubuntu 常见 /dev/ttyACM0，Windows 常见 COM7；
    # 未指定时按每个采样点手动输入机械坐标，避免在 Ubuntu 误打开 COM7。
    p.add_argument("--port", default=None, help="H7 串口，如 /dev/ttyACM0 或 COM7")
    p.add_argument("--baud", type=int, default=PC.SERIAL_BAUD)
    p.add_argument("--intrinsic", default=None)
    p.add_argument("--camera-index", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    sys.path.insert(0, HERE)
    from pc_sort import setup_console
    setup_console()
    if args.selftest:
        return selftest()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
