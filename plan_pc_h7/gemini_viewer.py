#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gemini viewer: opens RGB/Depth and, when exposed by firmware, both IR eyes.

This is deliberately separate from the sorter. It proves whether the camera
really exposes LEFT_IR and RIGHT_IR through Orbbec SDK; RGB is never split in
half. Press s to save the currently displayed frames and q/Esc to quit.
"""
import os
import sys
import time

import cv2
import numpy as np


def _frame_image(frame):
    if frame is None:
        return None
    h, w = int(frame.get_height()), int(frame.get_width())
    raw = np.frombuffer(frame.get_data(), np.uint8)
    fmt = frame.get_format().name
    if fmt == "MJPG":
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解码 MJPEG")
        return img
    if fmt == "BGR":
        return raw.reshape(h, w, 3).copy()
    if fmt == "RGB":
        return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt in ("BGRA", "RGBA"):
        return cv2.cvtColor(raw.reshape(h, w, 4), getattr(cv2, "COLOR_" + fmt + "2BGR"))
    if fmt in ("YUYV", "YUY2", "UYVY"):
        return cv2.cvtColor(raw.reshape(h, w, 2), getattr(cv2, "COLOR_YUV2BGR_" + fmt))
    if fmt in ("I420", "YV12", "NV12", "NV21"):
        return cv2.cvtColor(raw.reshape(3 * h // 2, w), getattr(cv2, "COLOR_YUV2BGR_" + fmt))
    if fmt in ("Y8", "GRAY"):
        img = raw.reshape(h, w)
    elif fmt in ("Y10", "Y11", "Y12", "Y14", "Y16", "Z16"):
        img = raw.view("<u2").reshape(h, w)
    else:
        raise ValueError("预览尚不支持像素格式 %s（%dx%d）" % (fmt, w, h))
    if img.dtype != np.uint8:
        valid = img[img > 0]
        hi = float(np.percentile(valid, 99)) if valid.size else 1.0
        img = np.clip(img.astype(np.float32) * 255.0 / max(hi, 1.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _tile(images):
    if not images:
        return None
    cell_w, cell_h = 560, 340
    columns = min(2, len(images))
    rows = (len(images) + columns - 1) // columns
    canvas = np.zeros((rows * cell_h, columns * cell_w, 3), np.uint8)
    for i, (name, img) in enumerate(images):
        row, col = divmod(i, columns)
        cell = canvas[row*cell_h:(row+1)*cell_h, col*cell_w:(col+1)*cell_w]
        if img is not None:
            h, w = img.shape[:2]
            scale = min(cell_w / w, (cell_h - 28) / h)
            width, height = max(1, int(w * scale)), max(1, int(h * scale))
            x, y = (cell_w - width) // 2, 28 + (cell_h - 28 - height) // 2
            cell[y:y+height, x:x+width] = cv2.resize(img, (width, height))
        else:
            name += " (waiting)"
        cv2.putText(cell, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    try:
        from pyorbbecsdk import Config, Context, OBFrameType, OBSensorType, Pipeline
    except Exception as e:
        print("未找到 pyorbbecsdk：%s" % e)
        return 2
    ctx = Context()
    devices = ctx.query_devices()
    if devices.get_count() == 0:
        print("SDK 未发现设备；请在 VMware 的 Removable Devices 中把 Gemini USB 连接到 Ubuntu。")
        return 2
    pipe = Pipeline(devices.get_device_by_index(0))
    print("预览设备：%s" % pipe.get_device().get_device_info().get_name())
    config = Config()
    enabled = []
    streams = [("RGB", "COLOR"), ("Depth", "DEPTH"), ("IR-L", "LEFT_IR"),
               ("IR-R", "RIGHT_IR"), ("IR", "IR")]
    for label, kind in streams:
        if kind == "IR" and any(k in ("LEFT_IR", "RIGHT_IR") for _, k in enabled):
            continue
        try:
            sensor = getattr(OBSensorType, kind + "_SENSOR")
            plist = pipe.get_stream_profile_list(sensor)
            profile = plist.get_default_video_stream_profile()
            config.enable_stream(profile)
            enabled.append((label, kind))
            print("[%s] %s" % (label, profile))
        except Exception as e:
            print("[%s] 不支持/无法打开：%s" % (label, str(e).split("\n")[0]))
    if not enabled:
        print("没有可打开的流")
        return 2
    try:
        pipe.start(config)
    except Exception as e:
        print("无法同时启动所选视频流：%s" % e)
        return 2
    try:
        print("已打开：%s（RGB 不做左右切分）" % ", ".join(x[0] for x in enabled))
        out_dir = os.path.join(os.getcwd(), "_scan", "gemini")
        reported = set()
        while True:
            fs = pipe.wait_for_frames(1000)
            imgs = []
            for label, kind in enabled:
                img = None
                try:
                    if fs:
                        getter = getattr(fs, "get_" + kind.lower() + "_frame", None)
                        if getter is not None:
                            frame = getter()
                        else:
                            frame = fs.get_frame(getattr(OBFrameType, kind + "_FRAME"))
                            if frame:
                                frame = frame.as_video_frame()
                        img = _frame_image(frame)
                except Exception as e:
                    if label not in reported:
                        print("[%s] 帧转换失败：%s" % (label, e))
                        reported.add(label)
                imgs.append((label, img))
            view = _tile(imgs)
            if view is not None:
                cv2.imshow("Gemini RGB / Depth / IR", view)
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                os.makedirs(out_dir, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                for label, img in imgs:
                    if img is not None:
                        path = os.path.join(out_dir, "%s_%s.png" % (stamp, label))
                        if cv2.imwrite(path, img):
                            print("[保存] %s" % path)
    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
