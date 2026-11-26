# -*- coding: utf-8 -*-
"""在 PC 上训练 YOLOv8，并导出成 RDK X5 能用的 ONNX（再转 .bin）。

为什么不能直接用原来那段脚本：
  1. `data=` 指的 new_data 已被挪到 process/new_data（原来的 yaml 里 path 也指错了）；
     新建的 10 类数据集还没拼成 images/labels/train|val 结构。
  2. `model.val(... mydata/data.yaml, split="test")` 拿旧数据集验证新模型，指标没意义。
  3. 默认没有任何旋转/翻转增强，物料换个摆向就掉点。
  4. RDK 不能直接吃 .pt / 原始 onnx：要过 OpenExplorer 的 hb_mapper 编成 .bin，
     而且导出参数（opset / 不带 NMS / 固定 640）和工具链版本必须对上。

用法：
    python train_rdk.py                 # 训练 + 验证 + 导出 onnx
    python train_rdk.py --check-only    # 只校验数据集与类别顺序，不训练
    python train_rdk.py --data <yaml>   # 指定数据集

板端约束（改这些之前先看 rdks/vision_sorter/config.py）：
    * 模型输出布局要与 `yolov8_bpu.py` 的解码一致：6 个输出（4 个 DFL reg + 2 个 cls，reg_max=16）
    * 类别顺序必须与 config.YOLO_CLASS_NAMES / SHAPE_NAMES 完全一致，错了会全部分错
    * 板上 hbrt 版本 3.15.54.0 → 编译要用 OpenExplorer 3.15.54 的 docker，版本不匹配会报
      "Inconsistency between the hbrt library version ... and the model build version"
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# 候选数据集（按优先级），第一个存在且结构完整的会被用
CANDIDATES = [
    os.path.join(HERE, "new_data", "data.yaml"),
    os.path.join(HERE, "process", "new_data", "data.yaml"),
    os.path.join(HERE, "process", "new_data_bal", "data.yaml"),
    os.path.join(HERE, "process", "ds_1032", "data.yaml"),
]

CLASS_HINT = ("类别顺序必须和板端一致：0 六棱柱 1 五棱柱 2 三棱柱 3 圆柱 4 正方体 "
              "5 四面体 6 长方体 7 五面体 8 圆台 9 球")


def _load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_dataset(yaml_path):
    """检查 yaml 里的 path 是否存在、train/val 有多少张图、类别表长什么样。"""
    cfg = _load_yaml(yaml_path)
    root = cfg.get("path") or os.path.dirname(os.path.abspath(yaml_path))
    names = cfg.get("names") or {}
    print("数据集 yaml : %s" % yaml_path)
    print("数据根目录 : %s%s" % (root, "" if os.path.isdir(root) else "   << 不存在！"))
    ok = os.path.isdir(root)
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        d = os.path.join(root, rel)
        n = len(os.listdir(d)) if os.path.isdir(d) else 0
        print("  %-5s %-24s %6d 张" % (split, rel, n))
        ok = ok and n > 0
    if isinstance(names, dict):
        print("类别 (%d 类): %s" % (len(names),
                                   ", ".join("%s=%s" % (k, v) for k, v in sorted(names.items()))))
    else:
        print("类别 (%d 类): %s" % (len(names), list(names)))
    return ok, cfg


def check_class_order(cfg):
    """把 data.yaml 的 names 和板端 config 的期望顺序对一遍。"""
    try:
        sys.path.insert(0, os.path.join(HERE, "rdk", "vision_sorter"))
        import config as C  # noqa: E402
    except Exception as exc:  # noqa: BLE001
        print("跳过板端类别校验（导入 config 失败: %s）" % exc)
        return True
    names = cfg.get("names") or {}
    seq = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    bad = []
    for i, raw in enumerate(seq):
        shape, _color = C.parse_yolo_class(raw)
        want = C.SHAPE_NAMES[i] if i < len(C.SHAPE_NAMES) else None
        if shape != want:
            bad.append("  %d: 数据集=%s → 解析成 %s，板端第 %d 类应为 %s"
                       % (i, raw, shape, i, want))
    if bad:
        print("！类别顺序与板端不一致（会让识别结果整体错位）：")
        print("\n".join(bad))
        print("  改法：要么改数据集 names 顺序，要么改板端 config.SHAPE_NAMES / YOLO_CLASS_NAMES")
        return False
    print("板端类别顺序校验通过（%d 类）" % len(seq))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="", help="data.yaml 路径，默认自动找")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--name", default="v8s_10cls")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    yaml_path = args.data
    if not yaml_path:
        for cand in CANDIDATES:
            if os.path.isfile(cand):
                yaml_path = cand
                break
    if not yaml_path or not os.path.isfile(yaml_path):
        print("找不到 data.yaml，试过：")
        for cand in CANDIDATES:
            print("  %s" % cand)
        print("\n当前仓库里实际有的数据集：")
        for base, dirs, files in os.walk(HERE):
            if "data.yaml" in files and base.count(os.sep) - HERE.count(os.sep) <= 2:
                print("  %s" % os.path.join(base, "data.yaml"))
        return 2

    ok, cfg = check_dataset(yaml_path)
    order_ok = check_class_order(cfg)
    if args.check_only:
        return 0 if (ok and order_ok) else 1
    if not ok:
        print("数据集结构不完整，先拼好 images/labels/train|val 再训练")
        return 1

    from ultralytics import YOLO

    weights = args.model
    if not os.path.isfile(weights) and not os.path.basename(weights).startswith(("yolo", "rtdetr", "sam")):
        pass
    if weights == "yolov8s.pt" and not os.path.isfile(weights):
        # 没网下不了官方权重时，退回本地同架构权重（8 类合成图训出来的 yolov8s，
        # 主干/颈部权重可迁移，检测头会因为类别数不同被重建，属正常）
        local = os.path.join(HERE, "runs", "v8s_1031b", "weights", "best.pt")
        if os.path.isfile(local):
            print("!! 找不到 yolov8s.pt（大概率没网），改用本地权重初始化：%s" % local)
            weights = local
    model = YOLO(weights)
    model.train(
        data=yaml_path,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        cache="ram",
        workers=8,
        device=0,
        amp=True,
        patience=30,
        project=os.path.join(HERE, "runs"),
        name=args.name,
        exist_ok=True,
        seed=0,
        # 关键：物料是任意朝向摆的，必须开旋转/翻转，否则换个角度就掉点
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        scale=0.5,
        translate=0.1,
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        erasing=0.2,
        plots=True,
    )
    # 注意：验证用同一个数据集（原来那行用 mydata 验新模型，指标没意义）
    metrics = model.val(data=yaml_path, split="val", imgsz=args.imgsz)
    print("mAP50=%.4f  mAP50-95=%.4f" % (metrics.box.map50, metrics.box.map))

    if args.no_export:
        return 0
    best = os.path.join(HERE, "runs", args.name, "weights", "best.pt")
    if not os.path.isfile(best):
        print("没找到 best.pt：%s" % best)
        return 1
    # RDK 用的 onnx：固定 640、opset 11、不带 NMS、batch=1（hb_mapper 只吃这种）
    try:
        onnx_path = YOLO(best).export(
            format="onnx", imgsz=args.imgsz, opset=11, simplify=True,
            dynamic=False, nms=False, half=False, batch=1,
        )
    except Exception as exc:  # noqa: BLE001
        print("ONNX 导出失败（不影响 .pt，可稍后单独导）：%s" % exc)
        return 0
    print("\nONNX 已导出：%s" % onnx_path)
    print("下一步（必须在 OpenExplorer 3.15.54 的 docker 里做，与板上 hbrt 3.15.54.0 对齐）：")
    print("  1) hb_mapper checker --model-type onnx --march bayes-e --model %s" % onnx_path)
    print("  2) 用 yaml 配置（input_type: nv12, input_shape: 1x3x640x640，mean/std 按训练时的归一化）")
    print("  3) hb_mapper makertbin --config xxx.yaml --model-type onnx")
    print("  4) 上线前用 tools/smoke_yolov8.py / validate_decode.py 在板上过一遍，确认 6 个输出、"
          "reg_max=16、类别数=%d" % len(cfg.get('names') or []))
    return 0


if __name__ == "__main__":      # Windows 上必须有这行，否则多进程递归启动直接崩
    sys.exit(main())