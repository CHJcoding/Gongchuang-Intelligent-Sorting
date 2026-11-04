# test/ —— 离线测试与评估

这里放**跑完就能给结论、不改变现场状态**的脚本。共同点：不需要改板端、不需要 32、
大多不需要相机（少数如 `smoke_yolov8.py` 要在板子上跑，但只读话题、不发指令）。

## 怎么跑

```bash
# 全量离线单测（262 项，最常用的一条）
python test/test_protocol.py

# 板端冒烟（板子上跑，需检测链路在跑）
python3 test/smoke_yolov8.py

# 解码正确性（本地，需要训练集与标注）
python test/validate_decode.py --weights best.pt --images new_data/images/val
```

## 脚本清单

| 文件 | 判什么 |
|---|---|
| `test_protocol.py` | ★ 协议 + 标定数学 + 去畸变 + 内参闸 + 安全闸 + 精修（**262 项**） |
| `test_offline.py` | 推理链路：真实物料图跑一遍检测是否正常 |
| `test_pick_gate.py` | 工作空间限位 + 稳定性选点的离线自检 |
| `test_err_ack.py` | 32 越界保护 `ERR` 解析 |
| `test_color_disable.py` | 只认红/绿之后，其它颜色是否一律判失败 |
| `test_serial_watchdog.py` | 串口看门狗（pty 模拟，不碰真板） |
| `test_load.py` / `test_load_v5.py` | 权重能否被 ultralytics 加载 |
| `validate_decode.py` | Python 解码 vs 标注真值（IoU 统计） |
| `validate_postprocess.py` | NHWC 后处理 vs torch |
| `verify_frame_bytes.py` | 真正发出去的 10 字节逐字节核对 |
| `smoke_yolov8.py` | 板端冒烟：抓帧 → 推理 → 解码 → 颜色自检 → 存图 |
| `eval_1032.py` / `class_accuracy.py` | 逐类识别正确率 |
| `box_stats.py` | 标注框几何分布是否符合 24mm 物料的物理预期 |
| `qa_boxes.py` | 模型框 vs HSV 前景框交叉校验（IoU） |
| `burst_stability.py` | 连拍框稳定性（稳=真目标，乱抖=误检） |
| `fp_check.py` | 空盘背景误检体检 |

## 约定

- 新写的测试脚本一律放这里，命名 `test_*.py` / `validate_*.py`，并在本文件加一行说明。
- 路径处理要兼容两种布局：仓库内（`test/` + `tools/` + `rdk/vision_sorter/`）与板端
  （`/root/vision_ws/tools/` + `/root/vision_ws/vision_sorter/`）—— 直接抄
  `test_protocol.py` 顶部的 `sys.path` 写法即可。
- 板端部署时这些脚本拷到 `/root/vision_ws/tools/`（与原来一致），命令里的
  `python3 tools/xxx.py` 保持可用。