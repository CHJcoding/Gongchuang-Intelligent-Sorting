# -*- coding: utf-8 -*-
"""生成棋盘格标定图（可直接打印，尺寸精确到毫米）。

用法：
    python tools/gen_chessboard.py                    # 默认 9x9 内角点、20mm 格子、300dpi
    python tools/gen_chessboard.py --cols 9 --rows 9 --square 20 --dpi 300 --out tools/chessboard_9x9_20mm.png

注意：“9x9”指**内角点**个数，对应实际格子是 10x10 个。
打印时务必选“实际大小 / 100% / 不缩放”，打完用卡尺量一个格子确认 20.0mm。
"""
import argparse
import sys

import cv2
import numpy as np


def build(inp_cols=9, inp_rows=9, square_mm=20.0, dpi=300, border_mm=10.0, white_mm=10.0):
    px_per_mm = dpi / 25.4
    sq = int(round(square_mm * px_per_mm))
    n_c, n_r = inp_cols + 1, inp_rows + 1          # 格子数 = 内角点 + 1
    w = n_c * sq
    h = n_r * sq
    img = np.full((h, w), 255, np.uint8)
    # 左上角第一个格子留白（OpenCV 约定：内角点是黑白交界）
    for r in range(n_r):
        for c in range(n_c):
            if (r + c) % 2 == 1:
                img[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = 0
    b = int(round(border_mm * px_per_mm))
    img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    return img, sq, px_per_mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="内角点列数")
    ap.add_argument("--rows", type=int, default=9, help="内角点行数")
    ap.add_argument("--square", type=float, default=20.0, help="格子边长 mm")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default=r"C:\Users\34559\Desktop\GC\tools\chessboard_9x9_20mm.png")
    args = ap.parse_args()

    img, sq, ppm = build(args.cols, args.rows, args.square, args.dpi)
    cv2.imwrite(args.out, img)

    print("已生成 %s" % args.out)
    print("  图像 %dx%d px，%d dpi" % (img.shape[1], img.shape[0], args.dpi))
    print("  内角点 %dx%d，格子 %d px = %.2f mm" % (args.cols, args.rows, sq, sq / ppm))
    print("  打印尺寸 %.1f x %.1f mm（%s）" % (
        img.shape[1] / ppm, img.shape[0] / ppm,
        "A4 内可放" if img.shape[1] / ppm <= 210 and img.shape[0] / ppm <= 297 else "超出 A4，需要缩到 A4 或换更大纸"))

    # 自检：OpenCV 能否检出这些内角点
    found, corners = cv2.findChessboardCorners(
        img, (args.cols, args.rows),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    print("  自检：findChessboardCorners(%d,%d) -> %s" % (
        args.cols, args.rows, "检出 %d 个角点" % len(corners) if found else "✗ 没检出"))
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())