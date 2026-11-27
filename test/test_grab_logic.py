# -*- coding: utf-8 -*-
"""抓取策略单元测试：优先级排序 + 抓完校验/永久放弃（不碰相机、不碰串口）。

跑法：
    D:/yolo/envs/yolo/python.exe test/test_grab_logic.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(GC, "plan_pc_h7"))
sys.path.insert(0, os.path.join(GC, "rdk", "vision_sorter"))

import pc_sort as P  # noqa: E402

_N = [0, 0]


def chk(name, cond):
    _N[1] += 1
    if cond:
        _N[0] += 1
    print(("PASS " if cond else "FAIL ") + name)


def test_priority():
    chk("五棱柱=1", P.grasp_priority("pentagonal_prism") == 1)
    chk("圆柱=2", P.grasp_priority("cylinder") == 2)
    chk("圆锥=2", P.grasp_priority("cone") == 2)
    chk("长方体=2", P.grasp_priority("cuboid") == 2)
    chk("球=默认 5", P.grasp_priority("sphere") == P.PC.GRASP_DEFAULT_PRIORITY)

    cands = [("sphere", 0.9), ("cuboid", 0.5), ("pentagonal_prism", 0.4),
             ("cylinder", 0.8)]
    cands.sort(key=lambda t: (P.grasp_priority(t[0]), -t[1]))
    chk("排序首项=五棱柱", cands[0][0] == "pentagonal_prism")
    chk("同优先级按置信度降序", [c[0] for c in cands[1:]] == ["cylinder", "cuboid", "sphere"])


def test_abandon():
    tr = P.GrabTracker()
    obj = {"shape": "cuboid", "x": 100.0, "y": 200.0, "px": 300.0, "py": 220.0}
    chk("初始未放弃", not tr.is_abandoned("cuboid", 100, 200))
    tr.note_fail(obj)
    chk("判定失败后已放弃", tr.is_abandoned("cuboid", 100, 200))
    chk("同位置被拦下", tr.blocked("cuboid", 105, 205)[0] is True)
    chk("挪 20mm 仍拦下", tr.blocked("cuboid", 118, 214)[0] is True)
    r = float(P.PC.GRAB_ABANDON_RADIUS_MM)
    chk("超出放弃半径不拦", tr.blocked("cuboid", 100 + r + 15, 200)[0] is False)
    chk("别的形状不被误伤", tr.blocked("cylinder", 100, 200)[0] is False)
    chk("放弃计数=1", tr.n_abandon == 1)


def test_attempts():
    tr = P.GrabTracker()
    tr.note_sent("cone", 0, 0)
    chk("试满次数后被拦", tr.blocked("cone", 0, 0)[0] is True)
    chk("成功前 OK 计数=0", tr.n_ok == 0)
    tr.note_ok("cone", 0, 0)
    chk("抓走成功计数=1", tr.n_ok == 1)


def test_skip():
    old = P.PC.GRASP_SKIP_SHAPES
    try:
        P.PC.GRASP_SKIP_SHAPES = ["sphere"]
        chk("跳过名单生效（返回 None）", P.grasp_priority("sphere") is None)
        chk("其它形状不受影响", P.grasp_priority("cuboid") == 2)
    finally:
        P.PC.GRASP_SKIP_SHAPES = old


def main():
    for fn in (test_priority, test_abandon, test_attempts, test_skip):
        fn()
    print("-" * 40)
    print("抓取策略测试：%d/%d 通过" % (_N[0], _N[1]))
    return 0 if _N[0] == _N[1] else 1


if __name__ == "__main__":
    sys.exit(main())