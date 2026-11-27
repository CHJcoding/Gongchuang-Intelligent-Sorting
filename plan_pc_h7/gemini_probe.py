#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""列出 Orbbec/Gemini 实际公开的传感器和视频 profile（不改设备设置）。"""
import sys


def main():
    try:
        from pyorbbecsdk import Context, Pipeline, OBSensorType
    except Exception as e:
        print("未找到 pyorbbecsdk：%s" % e)
        return 2
    ctx = Context()
    devices = ctx.query_devices()
    if devices.get_count() == 0:
        print("SDK 枚举为 0。若 lsusb 已显示 2bc5:0614，请检查 USB 权限、设备占用和 SDK/固件兼容性。")
        return 2
    print("发现 %d 台 Orbbec 设备" % devices.get_count())
    pipe = Pipeline()
    info = pipe.get_device().get_device_info()
    for name in ("get_name", "get_serial_number", "get_firmware_version", "get_uid"):
        try:
            print("%s: %s" % (name[4:], getattr(info, name)()))
        except Exception:
            pass
    for name in ("COLOR_SENSOR", "DEPTH_SENSOR", "IR_SENSOR", "LEFT_IR_SENSOR", "RIGHT_IR_SENSOR"):
        try:
            profiles = pipe.get_stream_profile_list(getattr(OBSensorType, name))
            rows = []
            for i in range(len(profiles)):
                p = profiles[i].as_video_stream_profile()
                rows.append("%dx%d@%s %s" % (p.get_width(), p.get_height(), p.get_fps(), p.get_format()))
            print("%s: %s" % (name, "; ".join(rows) if rows else "无 profile"))
        except Exception as e:
            print("%s: 不支持（%s）" % (name, str(e).split("\n")[0]))
    print("\nDepth + Color 是分拣主通路；若出现 LEFT_IR_SENSOR 与 RIGHT_IR_SENSOR，设备也开放原始左右 IR。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
