"""重新导出 BPU 版 ONNX（6 输出：每层 cls 在前、box 在后，NHWC）。

板端 vision_sorter/yolov8_bpu.py 的解码器要求：
  out0 (1,80,80,8) cls   out1 (1,80,80,64) box
  out2 (1,40,40,8) cls   out3 (1,40,40,64) box
  out4 (1,20,20,8) cls   out5 (1,20,20,64) box
即 ultralytics Detect.forward 要按「cls 先、box 后 + 转成 NHWC」打补丁后再 export。
不改动已安装的 ultralytics 源码，只在导出进程里 monkeypatch。

--sigmoid：把 cls 分支的 sigmoid 也烧进图里（输出恒在 0~1）。
  int8 量化对大动态范围的 logits 很敏感，现场实测同一模型 int8 后置信度普遍掉
  0.2（0.87→0.62、LK 直接从 0.87 掉到 0.11）；sigmoid 之后输出范围被钉死在
  0~1，量化刻度不再被极端 logit 拉偏，通常能保住精度。
  板端 decode_outputs 用「有负数或 >1 就按 logits 再 sigmoid」自动判别，
  所以这样导出的模型它能直接认。

用法：
  python tools/export_bpu_onnx.py <best.pt> <out.onnx> [--sigmoid]
"""
import os, shutil, sys

import torch
from ultralytics.nn.modules.head import Detect

GC = "C:/Users/34559/Desktop/GC"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SIGMOID = "--sigmoid" in sys.argv
PT = ARGS[0] if len(ARGS) > 0 else GC + "/runs/v8s_1032b/weights/best.pt"
DST = ARGS[1] if len(ARGS) > 1 else GC + "/x5_project/onnx/best.onnx"


def bpu_forward(self, x):
    """cls 在前、box 在后，且转成 NHWC —— 板端解码器的输入约定。"""
    results = []
    for i in range(self.nl):
        box = self.cv2[i](x[i]).permute(0, 2, 3, 1).contiguous()
        cls = self.cv3[i](x[i])
        if SIGMOID:
            cls = cls.sigmoid()
        cls = cls.permute(0, 2, 3, 1).contiguous()
        results.append(cls)
        results.append(box)
    return tuple(results)


def main():
    Detect.forward = bpu_forward
    from ultralytics import YOLO
    p = YOLO(PT).export(format="onnx", imgsz=640, opset=11, simplify=True)
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    shutil.copy2(p, DST)
    print("导出:", p)
    print("拷贝:", DST, os.path.getsize(DST), "字节", "sigmoid_cls=" + str(SIGMOID))

    import onnx
    m = onnx.load(DST)
    want = [(80, 8), (80, 64), (40, 8), (40, 64), (20, 8), (20, 64)]
    got = []
    for o in m.graph.output:
        d = [x.dim_value for x in o.type.tensor_type.shape.dim]
        got.append((d[1], d[3]))
    print("实际输出:", got)
    print("符合板端布局:", got == want)
    return 0 if got == want else 1


if __name__ == "__main__":
    sys.exit(main())
