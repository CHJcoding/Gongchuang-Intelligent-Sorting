# -*- coding: utf-8 -*-
"""按“相机名字”找序号，而不是靠 index 猜。

Windows 上 cv2.VideoCapture(index) 的序号与 DirectShow 枚举顺序一致，
但插拔 USB 顺序会变（笔记本自带摄像头、虚拟摄像头、IR 摄像头都会挤进来），
所以这里用 pygrabber 读 DirectShow 设备名，把名字翻译成当前序号。

用法：
    from cameras import resolve_index, list_devices
    idx = resolve_index(name="USB Camera", index=0)   # 名字找不到时退回 index
"""
from __future__ import annotations

import re

_cache = {"names": None}


def list_devices(refresh=False):
    """返回 DirectShow 设备名列表（顺序即 cv2 的 index 顺序）。取不到返回 []。"""
    if _cache["names"] is not None and not refresh:
        return _cache["names"]
    names = []
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = list(FilterGraph().get_input_devices())
    except Exception:
        names = []
    _cache["names"] = names
    return names


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def find_index(name, refresh=False):
    """按名字找序号；支持子串与大小写不敏感。找不到返回 None。"""
    if not name:
        return None
    want = _norm(name)
    for i, dev in enumerate(list_devices(refresh)):
        got = _norm(dev)
        if want and (want in got or got in want):
            return i
    return None


def resolve_index(name=None, index=None, verbose=True):
    """名字优先，其次显式 index，最后 0。返回 (index, 说明文字)。"""
    devs = list_devices()
    if name:
        hit = find_index(name)
        if hit is not None:
            return hit, "按名字 '%s' 找到 index %d（%s）" % (name, hit, devs[hit])
        if verbose:
            print("[相机] 警告：设备列表里没有 '%s'，当前可用：%s" % (name, devs or "取不到"))
    if index is not None:
        dev = devs[index] if 0 <= index < len(devs) else "?"
        return index, "按序号 index %d（%s）" % (index, dev)
    return 0, "默认 index 0"


def describe():
    devs = list_devices()
    if not devs:
        return "（pygrabber 不可用，无法按名字找相机）"
    return "；".join("%d=%s" % (i, d) for i, d in enumerate(devs))


if __name__ == "__main__":
    print("DirectShow 设备：")
    for i, d in enumerate(list_devices()):
        print("  index %d : %s" % (i, d))
    idx, why = resolve_index(name="USB Camera")
    print("\n'USB Camera' -> index %d（%s）" % (idx, why))