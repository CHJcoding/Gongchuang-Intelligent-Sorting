"""用 ds_1032（含 LK）微调。必须带 __main__ 守卫，否则 Windows 下 DataLoader
多进程会把本脚本再启动一次，出现「一次启动跑出多个训练目录」。"""
import sys
from ultralytics import YOLO

GC = "C:/Users/34559/Desktop/GC"


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else GC + "/ds_1032/data.yaml"
    name = sys.argv[2] if len(sys.argv) > 2 else "v8s_1032"
    YOLO(GC + "/runs/v8s_1031b/weights/best.pt").train(
        data=data, epochs=60, imgsz=640, batch=16, device=0,
        close_mosaic=10, lr0=0.01, project=GC + "/runs", name=name)


if __name__ == "__main__":
    main()