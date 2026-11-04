# GC 目录清单（按作用分类）

> 更新日期：2026-11-04（已执行一轮整理：测试脚本归 `test/`、中间产物归 `process/`、无用产物已删）
> 扫描位置：`C:\Users\34559\Desktop\GC`

---

## 0. 一眼看懂

| 目录 | 大小 | 一句话 |
|---|---|---|
| `rdk/` | 496 K | **板端生产代码**（真正跑在 RDK X5 上的只有 `rdk/vision_sorter/`） |
| `tools/` | 512 K | 标定 / 抓帧 / 预览 / 训练转换等**常用工具** |
| `test/` | 161 K | **离线测试与评估**（跑完给结论，不改现场） |
| `process/` | 3.8 M | **排查过程与一次性中间产物**（可随时整个删掉，不影响运行） |
| `docs/` | 89 K | 计划书、手眼说明、清单 |
| 数据与模型 | 约 2.8 G | `mydata/`、`yolo/`、`runs/`、`ds_*`、`new_data*`、`lk_raw/`、`x5_project/`、`工训分拣/` |

---

## 1. 板端生产代码 `rdk/`

`rdk/vision_sorter/` 整个目录会被拷到板上 `/root/vision_ws/vision_sorter/`，是**唯一在实际运行**的业务程序。

| 文件 | 作用 |
|---|---|
| `sort_vision_node.py` | **主节点**（72 KB）：订阅 `/image` + `/hobot_dnn_detection`，颜色判定、抓取点精修、手眼换算、下行帧、预览标注、统计日志 |
| `config.py` | 全部参数：HSV 区间、下发阈值、串口、抓取节拍、标注开关、物料编号表 |
| `comm.py` | 串口协议：10 字节下行帧 + CRC-8、上行 `0x06`/`0x07` + ASCII `POS A:.. X:..` 解析、串口自适应与看门狗 |
| `hand_eye.py` | 手眼矩阵加载/校验（与去畸变状态一致性、残差门槛） |
| `camera_model.py` | 内参加载与去畸变，含自检（可逆性、正逆一致、修正场各向异性） |
| `grasp_refine.py` | 抓取点精修：颜色掩膜质心 + 自适应收窄 + Otsu 兜底 + 硬门槛回退 |
| `annotate.py` | 预览标注：贴合旋转框（minAreaRect）、抓取点、文字 |
| `safety.py` | 安全闸：未标定 / 串口断开一律拒发 |
| `detector.py`、`yolov8_bpu.py`、`yolo_postprocess.py` | 板端推理与后处理（自建，替代官方 dnn_node_example） |
| `color_classifier.py`、`color_tuner.py` | HSV 判定 + 在线调参 |
| `state_machine.py`、`camera.py` | 放置位选择、相机封装（旧流程保留） |
| `cam_watchdog.sh`、`stop_all.sh` | 守护（flock 单实例 + 优雅重启）、一键停机清理 |
| `run_sort.sh`、`run_det.sh`、`run_sort_demo.sh` | 启动脚本 |
| `BOARD_README.md` | **板端操作手册**（41 KB：流程、坑、排查都在这里） |
| `README.md`、`启动说明.txt` | 简明说明 |

`rdk/` 其余：

| 文件 | 作用 |
|---|---|
| `run_det.sh`、`cam_only.sh`、`cam_only.launch.py` | 板端 camera-only 链路（只出图，不跑官方检测） |
| `udev/60-gc-camera.rules` | udev 规则：按 `idVendor 0c45` 固定出 `/dev/cam0` |
| `协议说明_串口帧.md` | 给 STM32 侧的协议规范 |
| `chassis_driver.py` | 底盘/舵机驱动（项目早期，未使用） |
| `RDKX5_N10.txt`、`bin模型导入RDK.txt`、`模型转换全流程（YOLOv8 → RDK X5）.txt`、`下位机数据接收.txt` | 环境与模型导入笔记 |

## 2. 标定结果

| 文件 | 作用 |
|---|---|
| `camera_intrinsic.json` | **当前生产内参**（2026-10-26 重标，no_tangent，fx=314.9，valid_radius=0.635） |
| `hand_eye.json` | 手眼结果（当前为占位/旧值，正式标定会覆盖；不入库） |
| `calib_corners.png` | 标定角点检出图（证据） |

## 3. 常用工具 `tools/`

### 3.1 相机内参
`camera_intrinsic_calib.py`（本地标定）、`board_calib_server.py`（板端网页标定）、
`eval_intrinsic.py`（内参裁判：单应残余/正逆一致/模型变体）、`chessboard_9x6.png`（A4 棋盘）

### 3.2 手眼标定
`planar_calib.py`（★ 主程序：棋盘照 + 2~4 锚点 → 像素到毫米）、`collect_anchors.py`（★ 采锚点：串口读 32 坐标自动 / `--manual` / `--replay`）、
`record_pose.py`、`handeye_chess.py`（备选：棋盘格 + 两点）、`xy_fit.py`（手量 XY 直接解）、
`gantry_monitor.py`（32 坐标流监视）、`mark_board.py`（角点标号图）、`snap_image.py`（从话题抓帧，不占相机）

### 3.3 颜色与抓取点
`hsv_calib.py`（照片算区间）、`hsv_tuner.py`（板端调参页 :8002）、`refine_diag.py`（精修诊断）、`tight_box_demo.py`（框贴合对比）

### 3.4 数据集与标注
`capture_server.py`（★ 板端抓帧网页 :8003）、`make_dataset.py`、`label_session.py`、`import_labeled.py`、
`merge_dataset.py`、`preview_labels.py`

### 3.5 训练与转换
`train_1032.py`、`export_bpu_onnx.py`

### 3.6 调试与预览
`send_grab.py`（手动下发，绕过安全闸）、`ascii_view.py`（串口原文/图片转字符）、
`mjpeg_view.py`（本地看板端 :8001 预览）、`grab_annotated.py`、`preview_cam.py`、`detect_webcam.py`、`list_cameras.py`

## 4. 测试与评估 `test/`

一条命令跑全量：`python test/test_protocol.py`（262 项）。

`test_protocol.py`（★ 协议+标定+去畸变+内参闸+安全闸+精修）、`test_offline.py`、`test_pick_gate.py`、
`test_err_ack.py`、`test_color_disable.py`、`test_serial_watchdog.py`、`test_load.py`、`test_load_v5.py`、
`validate_decode.py`、`validate_postprocess.py`、`verify_frame_bytes.py`、`smoke_yolov8.py`（板端冒烟）、
`eval_1032.py`、`class_accuracy.py`（逐类准确率）、`box_stats.py`、`qa_boxes.py`、`burst_stability.py`、`fp_check.py`（标注与误检质检）

详见 `test/README.md`。

## 5. 排查过程 `process/`（可整个删）

| 子目录 | 内容 |
|---|---|
| `probes/` | 8 个推理链路探针（输入布局 / 输出是否随输入变 / 6 个输出形状 / 分数 / DFL 距离 / 旧模型 A/B） |
| `diag_tools/` | 12 个板端一次性脚本（三种 bin 对比、通道顺序、掩膜与 HSV 统计） |
| `scan/` | 现场截图与证据图：`board_marked_1031.png` + `board_corners_1031.csv`、`tight_box_demo*`、`labeled*`、`annotate_style*` |

详见 `process/README.md`。`process/scan/` 不入库。

## 6. 数据与模型产物（体积大头，多数不入库）

| 目录/文件 | 大小 | 作用 |
|---|---|---|
| `mydata/` | 1.2 G | 最早 8000 张数据集，已不用于训练（**建议外移**） |
| `yolo/` | 775 M | 独立 YOLO 训练工作区（自带 git、artifacts 导出包，**建议外移**） |
| `runs/` | 331 M | 5 次训练输出；`runs/v8s_mydata/weights/best_1029.pt` 是现役模型来源 |
| `工训分拣/` | 194 M | 另一套上位机（camera_calib GUI + 分拣），**与当前方案无关，建议外移或删除** |
| `x5_project/` | 113 M | 模型转换工程（ONNX + convert.yaml + 步骤说明） |
| `lk_raw/` | 94 M | LK 类手工标注原图 |
| `ds_1032/`、`ds_1031/` | 90 M / 79 M | 10-31、10-32 数据集（train/val 已划分） |
| `new_data_bal/`、`new_data/` | 85 M / 41 M | 上一轮训练集与平衡版 |
| `20261031_1126/` | 34 M | 现场采集会话 + 自动标注 + 负样本 + 生成的 `ds/` |
| `dataset/` | 9.6 M | 采集原始帧归档 |
| `dist/` | 9.9 M | **新板复刻包**（`gc_deploy.tar.gz` + INSTALL） |
| `photo/` | 7.3 M | 素材图（HSV/HLS 示例、接口图）+ 无关权重 `fire_best.pt` + 个人文档 |
| `best.pt` / `best.onnx` | 14 M / 28 M | 早期模型权重与 ONNX（旧 7 类） |
| `新建文件夹/` | 6.7 M | 说明书草稿多版、查重稿、示意图 |
| `作品说明书_智能分拣_按模板修改版(1).pdf` | — | 作品说明书提交版 |

## 7. 文档

| 文件 | 作用 |
|---|---|
| `docs/任务流程总纲_v1.md` | **主计划书**（阶段、验收标准、待办、风险） |
| `docs/HANDEYE.md` | 手眼方案说明（4 锚点 vs 棋盘格两点） |
| `docs/GC目录清单.md` | 本文件 |
| `docs/YOLOv5转RDK全流程.md` | 模型转换全流程 |
| `docs/启动顺序速查.txt` | 现场启动三步 |
| `docs/task.txt` | 早期任务记录 |
| `tools/READme.txt` | 工具清单与用法（含 test/ process/ 说明） |
| `GC_rdk_2组.txt`、`hand_to_eye_1.txt`、`hand_to_eye_2.txt` | 现场命令备忘（建议移入 `docs/`） |
| `yolo_learning.txt` | YOLO 学习笔记（非项目文档） |

## 8. git 现状

- 分支 `VISION_YTM`，远端 `ORIGIN`；`.gitignore` 已屏蔽数据目录、模型权重、标定产物、`process/scan/`。
- 历史提交里吃过 `mydata/`（20008 文件）、`工训分拣/`（1821）、`best.pt`、`best.onnx`、`debug/` 等大文件，
  git 跟踪过万文件 —— 这是 `git status` 慢、推送慢的主因，不是网络问题。
- 彻底解决：`git filter-repo` 摘掉这些路径，或另起干净仓库只留 `rdk/`、`tools/`、`test/`、`docs/`、`camera_intrinsic.json`。

## 9. 本轮已经做过的整理（2026-11-04）

1. ✅ 18 个测试/评估脚本 → `tools/` 移到 `test/`，并加 `test/README.md`。
2. ✅ 8 个推理探针 + 12 个板端一次性脚本 → `process/probes/`、`process/diag_tools/`。
3. ✅ `_scan/` → `process/scan/`，并加 `process/README.md`。
4. ✅ 删除无参照价值产物：`tmp/`（64 M）、`debug/`（1.2 M）、`_diag/`、`ds_1031_preview/`、
   全部 `__pycache__/`、`*.bak.*`、`desktop.ini`、空的 `docs/最终版本.txt`。
5. ✅ 文档引用同步更新：`BOARD_README.md`、`协议说明_串口帧.md`、`dist/INSTALL_新板复刻.md`、`tools/READme.txt`。

## 10. 还可以做的（等你点头）

1. **减肥**：`mydata/`、`yolo/`、`runs/`、`工训分拣/` 外移到 `D:\` 或移动硬盘（约 2.5 G）。
2. **归位**：`GC_rdk_2组.txt`、`hand_to_eye_*.txt` → `docs/`；`新建文件夹/` → `docs/草稿/`。
3. **收尾**：`photo/fire_best.pt`（别的项目的权重 6.3 M）与个人文档确认是否移走；`best.pt`/`best.onnx` 若不再做 A/B 可删。
4. **仓库减肥**：`git filter-repo`（会改写历史，需你确认）。