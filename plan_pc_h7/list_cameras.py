# -*- coding: utf-8 -*-
"""列出电脑上能用的相机，并把每个相机的一帧画上序号存成图片，方便肉眼确认是哪一个。

用法：
    python plan_pc_h7/list_cameras.py              # 扫描 0~4 号
    python plan_pc_h7/list_cameras.py --max 6

输出：
    屏幕上一张表（序号 / 分辨率 / 是否支持 MJPG）
    _scan/cam_0.jpg、cam_1.jpg ...  每张图左上角写着序号，看一眼就知道哪个是哪个
确认后标定时带上序号，例如：
    python plan_pc_h7/calib_intrinsic.py --role near --camera-index 1
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.dirname(HERE)
OUT = os.path.join(GC, "_scan")


def setup_console():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def try_open(index, use_mjpg=True):
    """打开并抓一帧；成功返回 (frame, (w,h), mjpg_ok)，失败返回 None。"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame = None
        for _ in range(12):            # 前几帧常常是黑的，丢一丢
            ok, f = cap.read()
            if ok and f is not None and f.size:
                frame = f
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if frame is not None:
            name = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
            return frame, (w, h), name.strip("\x00") or "?"
    return None


def label(frame, text):
    img = frame.copy()
    h = img.shape[0]
    scale = max(1.0, h / 240.0)
    cv2.putText(img, text, (12, int(40 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                1.2 * scale, (0, 0, 0), int(6 * scale), cv2.LINE_AA)
    cv2.putText(img, text, (12, int(40 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                1.2 * scale, (0, 255, 255), int(2 * scale), cv2.LINE_AA)
    return img


def main():
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=5, help="最多试到几号（0~max-1）")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    import cameras
    names = cameras.list_devices()
    print("=" * 66)
    if names:
        print("DirectShow 设备顺序（这个顺序 = cv2 的 index）：")
        for i, n in enumerate(names):
            print("   %d = %s" % (i, n))
    else:
        print("（pygrabber 不可用，无法显示设备名）")
    print("-" * 66)
    print("扫描相机 index 0 ~ %d ..." % (args.max - 1))
    print("=" * 66)
    found = []
    for i in range(args.max):
        got = try_open(i)
        if got is None:
            print("  index %d : 打不开" % i)
            continue
        frame, (w, h), fourcc = got
        path = os.path.join(OUT, "cam_%d.jpg" % i)
        dev = names[i] if i < len(names) else "?"
        cv2.imwrite(path, label(frame, "CAM %d" % i))
        mean = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        print("  index %d : %-18s %dx%d  %s  亮度 %3.0f  -> %s" % (
            i, dev, w, h, fourcc, mean, path))
        found.append((i, w, h, dev))

    print("-" * 66)
    if not found:
        print("一个相机都没打开：检查 USB / 是不是被别的程序（微信、QQ、Zoom）占着")
        return 2
    hit = cameras.find_index("USB Camera")
    if hit is not None:
        print("'USB Camera' 当前是 index %d —— 默认就用它（pc_config.CAMERAS['near']['name']）" % hit)
    if len(found) == 1:
        print("只有一个可用相机：index %d" % found[0][0])
    else:
        print("可用相机：%s" % ", ".join("%d(%s)" % (f[0], f[3]) for f in found))
        print("确认后加参数 --camera-index <序号>，或者改 pc_config 里的 name/index")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
