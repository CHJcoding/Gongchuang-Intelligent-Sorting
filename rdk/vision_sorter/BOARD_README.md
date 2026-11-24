# RDK X5 板端部署说明（D1 架构：订阅官方检测节点）

> 现状基准：2026-10-21 板端实测 + 2026-10-24 目录整理 / 抓取流控改造。
> 板子 IP：**10.161.15.50**（固定，历史曾用 10.132.154.122）
> 本地源码位置：`GC/rdk/vision_sorter/`
> 板端部署位置：`/root/vision_ws/vision_sorter/`

## 一、架构：检测归官方，颜色/坐标/串口归我们

```
C100 USB相机
   │
   ├── /hbmem_img (NV12 零拷贝) ──► dnn_node_example (BPU, yolov5_best.bin 672)
   │                                      │
   │                                      └── /hobot_dnn_detection (ai_msgs)
   │                                                  │
   └── /image (CompressedImage jpeg) ─────────────┐   │
                                                  ▼   ▼
                                        sort_vision_node.py
                                         ① 形状/位置（来自检测）
                                         ② 颜色（同帧 ROI 做纯 HSV 投票）
                                         ③ 像素→机械臂毫米（HAND_EYE_M）
                                          ├── /vision/result (JSON)
                                          └── 串口 AA55+CRC8 ──► STM32
```

**关键点**：检测和图像是两条独立话题，必须按时间戳配对同一帧（节点内 20 帧缓存 + 取最近 stamp）。

## 二、板端只需要这 8 个 .py + 4 个 .sh

| 文件 | 作用 |
|---|---|
| `sort_vision_node.py` | 主节点：订阅检测+图像、判色、去畸变、坐标变换、串口下发 |
| `config.py` | 全部参数：HSV 阈值、手眼矩阵、话题名、串口、触发策略、去畸变开关 |
| `color_classifier.py` | 纯 HSV 阈值投票（无 RGB、无中性色分支） |
| `comm.py` | 串口协议：下行 `AA 55 … CRC8 0D`；上行 `0x06`/`0x07` 统一解析 |
| `hand_eye.py` | `pixel_to_robot()`；优先读 `hand_eye.json`（标定结果），读不到用占位值并告警 |
| `safety.py` | 下发前的两道闸：没标定 / 串口掉了 → 拒绝下发（纯逻辑，可离线测） |
| `camera_model.py` | 去畸变（`undistortPoints`）+ 内参自检；料盘边缘修正 ~14px，必须在像素→毫米之前做 |
| `annotate.py` | 可视化：画「贴合旋转框 + 抓取点」写 `preview/last.jpg`（纯 cv2，可离线测） |
| `stop_all.sh` | 无脑清场：screen、launch、相机节点、孤儿 websocket、nginx、端口 8000 |
| `cam_watchdog.sh` | 检测节点守护（v2）：温和重启、等相机就绪、退避、自动解析相机设备 |
| `run_det.sh` | 检测 launch 入口（设备号走 `GC_CAM_DEV`，默认 `/dev/cam0`） |
| `run_sort.sh` | 业务节点入口 |

另需一次性安装 `rdk/udev/60-gc-camera.rules`（把 C100 固定成 `/dev/cam0`），见第三节 2.5。
看抓取点要额外拷 `tools/mjpeg_view.py`（纯标准库，见第三节 3.5）。

标定产物 `hand_eye.json` **不是代码文件**，由 `tools/planar_calib.py`（4 锚点法，现场主用）
或 `tools/handeye_chess.py`（棋盘格 + 夹爪点两次，备选）生成后
再传到板端（放 `/root/vision_ws/vision_sorter/hand_eye.json` 或 `/root/vision_ws/hand_eye.json` 都会被自动找到）。

内参 `camera_intrinsic.json` 同理：放 `/root/vision_ws/` 或 `vision_sorter/` 都会被自动找到。
**它和 `hand_eye.json` 是一对**——标定时用没用去畸变，推理时就必须一样，节点启动会比对并报错。
**内参一改，旧手眼矩阵立刻作废**（像素坐标系变了），必须重标。

以下模块**是旧的「自己跑 BPU」架构，新节点不 import，不必上板**：
`camera.py`、`detector.py`、`state_machine.py`、`color_tuner.py`、`yolo_postprocess.py`

## 三、上板步骤

### 1. 依赖
```bash
pip3 install pyserial numpy opencv-python   # hobot_dnn 系统自带
```

### 2. 传文件
```bash
# 本地 GC 根目录执行
scp -r rdk/vision_sorter/ root@<板子IP>:/root/vision_ws/
# 内参（标定产物，必须和这一版代码配套）
scp camera_intrinsic.json root@<板子IP>:/root/vision_ws/
```

### 2.5 装 udev 规则（**一次性，别跳过**）
```bash
# 让 C100 固定成 /dev/cam0。不做这步，USB 一弹节点号就漂，
# /dev/video0 消失后所有写死它的启动脚本都会失败。
scp rdk/udev/60-gc-camera.rules root@<板子IP>:/etc/udev/rules.d/
ssh root@<板子IP> 'udevadm control --reload-rules && udevadm trigger --subsystem-match=video4linux'
ssh root@<板子IP> 'ls -l /dev/cam0'    # 应指向 videoN（index 0 那个）
```

### 3. 启动顺序（两个终端）

> 板端已放好整套脚本（仓库里 `rdk/vision_sorter/` 下同名文件）：
> `stop_all.sh` 清场、`cam_watchdog.sh` 托管检测节点、`run_det.sh` / `run_sort.sh` 两个入口。
> **推荐直接用守护脚本，别手动起第二份 launch**（一个相机只能被一个进程打开）。
> 四个脚本都已进仓库，直接在本地改、scp 覆盖，不要再在板子上手改（改了会漂）。

```bash
bash /root/vision_ws/stop_all.sh                       # 先清场（含孤儿 websocket）
screen -dmS det /root/vision_ws/cam_watchdog.sh        # 检测节点交给守护托管
screen -r det                                          # 看日志（Ctrl+A 再 D 退出，不停止）
# 等 det.log 出现 30fps 之后，再起业务节点：
screen -dmS sort /root/vision_ws/run_sort.sh
```

**终端 A：官方检测节点**（`run_det.sh` 里就是这段）
```bash
source /opt/tros/humble/setup.bash
export CAM_TYPE=usb
ros2 launch dnn_node_example dnn_node_example.launch.py \
  dnn_example_config_file:=/root/vision_ws/yolov5_best_config.json \
  dnn_example_image_width:=640 dnn_example_image_height:=480 \
  device:=/dev/cam0
```

**终端 B：视觉分拣节点**（`run_sort.sh` 里就是这段）
```bash
source /opt/tros/humble/setup.bash
cd /root/vision_ws/vision_sorter
python3 sort_vision_node.py            # 默认 auto_trigger=true
# 无 STM32 时台架演示（两道安全闸都要显式放开，见第十节「安全闸」）：
#   python3 sort_vision_node.py --ros-args -p serial_sim:=true -p allow_uncalibrated:=true
# 真机触发模式：          python3 sort_vision_node.py --ros-args -p auto_trigger:=false
# 现场实测完节拍直接覆盖：  ... -p grab_cycle_s:=4.5
```

预览：`http://<板子IP>:8000`（websocket 在 8080，nginx 代理到 8000）

### 3.5 看抓取点：贴合旋转框 + 抓取点在哪儿（2026-10-28 加）

`:8000` 那个预览是**官方检测节点**的原始画面，只画 YOLO 框。要看我们**真正下发的
抓取点**落在物料哪儿，用这个：

```bash
# 板子上（业务节点已按 ANNOTATE_ENABLE=True 在写图，默认每秒 6 张）
scp tools/mjpeg_view.py root@10.161.15.50:/root/vision_ws/tools/
ssh root@10.161.15.50
python3 /root/vision_ws/tools/mjpeg_view.py          # 前台跑也行，screen 里跑也行
# 浏览器打开 http://10.161.15.50:8001
```

画的东西（截图/汇报都用这个配色）：

| 颜色 | 含义 |
|---|---|
| 🟡 黄框 | **贴合旋转框**：颜色掩膜 → `minAreaRect`，斜放的物料也贴着边 |
| 🔵 青点 | **抓取点**：真正下发给 STM32 的 (x,y)（默认质心，可切 `rect`/`bbox`） |
| 🟢 绿细框 | 贴合正框（`boundingRect`，轴对齐），`ANNOTATE_VERBOSE=True` 时才画 |
| 🔴 红虚线 | **回退**：掩膜不可信（糊到背景/只覆盖半个料），已退回 YOLO 框中心，框上方写着原因 |

为什么分成两个进程：节点里再开 socket 线程，写错一行会把分拣节点带崩；而
`mjpeg_view.py` 只读文件，挂了不影响分拣。**它不占用相机**（读的是节点写的 jpg）。

```bash
# 不想看的时候
pkill -f mjpeg_view.py
# 彻底关掉写图（省点 CPU/IO）
# config.py: ANNOTATE_ENABLE = False
```

想离线先看一眼效果（不占板子、不要相机，用存下来的实拍帧）：

```bash
python tools/tight_box_demo.py --image _scan/frame.jpg --boxes _scan/boxes.json \
       --style annotate --out _scan/annotate_style.jpg --scale 2
```

## 四、两个「config」别搞混

| 文件 | 管什么 |
|---|---|
| `/root/vision_ws/yolov5_best_config.json` | **官方检测节点**配置：模型路径、anchors、`score_threshold=0.80`、7 类 |
| `/root/vision_ws/vision_sorter/config.py` | **我们的节点**配置：HSV 阈值、手眼矩阵、话题、串口、触发 |

调**颜色**改后者；调**检测置信度**改前者。

## 五、抓取流控：一发一抓，RDK 怎么知道「抓完了」

**问题**：串口是单向的（RDK→STM32），帧发出去 RDK 并不知道机械臂抓完没有。更麻烦的是——**抓取时机械臂会进入相机视野，YOLO 会把夹具/手臂误检成物料**，所以抓取期间必须屏蔽检测，否则会立刻发出一帧错误坐标。

所以「抓取窗口」是硬需求，不只是为了节拍。窗口何时结束，两种模式二选一（`config.py: GRAB_DONE_MODE`）：

| 模式 | STM32 要做什么 | RDK 怎么解锁 | 特点 |
|---|---|---|---|
| `"byte"`（**当前默认**） | 抓取动作**结束时**发 1 字节 `0x06`，或直接 `printf("OK")` | 收到完成信号立即解锁，`GRAB_TIMEOUT_S` 兜底 | 自适应、节拍最快（现场 32 就是发 OK）|
| `"timer"` | **什么都不用做** | 发帧后等 `GRAB_CYCLE_S`（默认 6s）定时解锁 | 最省事，时间是估的 |

**`0x06` 的两种语义别混**：
- **帧级 ACK** = 收到帧就回 → "我收到这条指令了"（需要重试握手）→ 你说不要的是这个
- **动作级 DONE** = 抓取做完才回 → "我抓完了"（不需要重试）→ 只需一行 `Serial_SendByte(0x06)`

```
发出帧 → busy=True，进入屏蔽期（忽略所有检测）
   ├─ byte 模式：收到 0x06 → 解锁（最快）
   ├─ timer 模式：到 GRAB_CYCLE_S → 解锁
   └─ 超时 GRAB_TIMEOUT_S → 强制解锁 + 告警（防永卡）
解锁后再屏蔽 BLANK_AFTER_DONE_S(0.8s)，等机械臂收回、离开视野
```

相关参数（全在 `config.py`）：
```python
GRAB_DONE_MODE   = "byte"   # "byte"(默认，32 发 0x06 或 "OK") | "timer"
GRAB_CYCLE_S     = 6.0      # timer：一次完整抓取循环时长（实测后调准）
GRAB_DONE_BYTE   = 0x06     # byte：完成字节
GRAB_DONE_ACCEPT_ASCII = True   # byte：文本 "OK"/"ok" 也认（32 用 printf 发也行）
GRAB_TIMEOUT_S   = 20.0     # 兜底强制解锁（一个完整搬运周期留足）
BLANK_AFTER_DONE_S = 0.8    # 抓完后的收臂屏蔽
GRAB_BLANK_DETECT  = True   # 抓取期间屏蔽检测
SEND_WAIT_ACK      = False  # 不等帧级 ACK
```

**怎么标定 `GRAB_CYCLE_S`**：手动触发一次抓取，掐表从「帧发出」到「机械臂回到待命位」，取实测值 + 20% 余量。

### 可选：2 字节协议（代码已实现，但**暂未启用**）

1 字节只表示「抓完了」；2 字节还能带回「抓成功没有」：

```
STM32 → RDK:   0x06  +  status
                       0x00 = 成功
                       0x01 = 空抓/失败
                       0x02 = 急停
                       0x03 = 其它错误
```

前提是机械臂有**限位开关 / 夹持检测 / 真空压力开关**之类，否则压根拿不到成功与否。

启用方法（`config.py`）：

```python
GRAB_STATUS_ENABLE = True      # 现在是 False（注释着不启用）
GRAB_DONE_MODE     = "byte"
```

启用后 RDK 会打印 `抓取结束[DONE] 用时 4.3s 下位机回报=成功`，并把 `/sort/state` 发成
`GRAB_OK` / `GRAB_FAIL`，方便上层做「失败重试」或「报警」。启用前请确认 STM32 固件
**真的会发 2 字节**，否则会一直等到 `GRAB_TIMEOUT_S` 才解锁。

### 下行帧格式（comm.py，10 字节）

| 字节 | 内容 | 说明 |
|---|---|---|
| 0-1 | `AA 55` | 帧头 |
| 2 | **material_id** | **物料编号 = 形状×10 + 颜色**（0~99；旧形状 10/11 用 100~119），未知=255 |
| 3 | color_id | 0=red 1=orange 2=yellow 3=green **4=brown** 5=blue 6=purple 7=pink 8=black 9=white（= 编号%10） |
| 4-5 | x int16 小端 | 机械臂 X(mm) |
| 6-7 | y int16 小端 | 机械臂 Y(mm) |
| 8 | crc8 | 对字节 0~7，poly 0x07 |
| 9 | `0x0D` | 帧尾 |

物料编号表（行=形状号，列=颜色号，**2026-11-24 按新数据集改表**）：
`长方体0 / 五面体1 / 球2 / 三棱柱3 / 圆台4 / 正方体5 / 圆柱6 / 五棱柱7 / 六棱柱8 / 四面体9`，
另保留旧形状 **`圆锥10` / `镂空正方体11`**（现场还有实物，新数据集只是没训它们）。
完整表格与「class_id ≠ shape_id」对照见 `rdk/协议说明_串口帧.md` 2.1 节；
代码里的唯一口径是 `config.MATERIAL_SHAPE_TABLE`，
`config.SHAPE_IDS_ALL` 是「可下发的全部形状」，`config.SHAPE_IDS_MISSING = {10: "圆锥", 11: "镂空正方体"}`
表示当前 10 类模型识别不到它们。

示例（圆台/绿，x=-12，y=407）：`AA 55 04 03 F4 FF 97 01 AC 0D`
（`04` = 圆台形状号，`03` = 绿）
示例（正方体/白，x=100，y=-50）：`AA 55 05 09 64 00 CE FF 60 0D`
示例（圆锥/绿，x=-12，y=407）：`AA 55 0A 03 F4 FF 97 01 15 0D`（`0A` = 10 = 圆锥）

> 2026-10-30 起下行默认走 **split** 口径：`[2]` = 形状号、`[3]` = 颜色号
> （`config.FRAME_ID_MODE = "split"`）；置成 `"combined"` 时 `[2]` 退回旧的
> 「整体物料编号 = 形状×10+颜色」（0~99；旧形状 10/11 = 100~119），仅为兼容老固件保留。
> **2026-11-24 改表注意**：新数据集删掉了「镂空正方体」「圆锥」，
> 1 号行改指五面体、4 号行改指圆台；旧形状保留为 10/11，
> 旧形状两种口径都能下发：split 直接发形状号 10/11，combined 发 100~119
> （`id = 100 + (形状-10)*10 + 颜色`）。**H7 固件需要同步 1、4 两行，并加 10/11 两个分支。**
> 颜色第 4 列由 cyan 改成 **brown 棕**（对齐 32 的表）。

> **z 轴已移除**（2026-10-24）：抓取高度由 STM32 自己决定，帧长 11 → 10 字节，CRC 位置 9 → 8。
> 改前后务必确认 STM32 固件已按 10 字节解析，否则会错位。
>
> ⚠️ `color_id` 由 `config.py` 的 **`COLOR_IDS`** 显式固定，**不再**跟随 `COLOR_RANGES_HSV` 的
> 字典顺序。所以增删/重排 HSV 区间**不会**让编号漂移——这是 2026-10-24 删掉 magenta 时
> 特意解耦的（7 号保留不用，避免 black/white 从 8/9 前移）。改编号只改 `COLOR_IDS`。

#### 换新 YOLO 模型后补齐缺失的 0 / 5 / 8（长方体 / 正方体 / 六棱柱）

十个形状现场都有实物，但当前 7 类模型缺这 3 类。换了新模型（类别覆盖 10 个形状）后
**只改 `config.py`，五个地方**，改完 import 就会自检：

| 改哪里 | 怎么改 |
|---|---|
| `SHAPE_NAMES` | 按新模型 `model.names` 的**顺序**补齐，顺序即 class_id，不能乱 |
| `SHAPE_NAMES_CN` | 给新类别加中文名 |
| `SHAPE_IDS` | 新类别 -> 32 形状号（`0=BQ之外的类`…，见上面权威表） |
| `SHAPE_IDS_MISSING` | 删掉已补齐的号（现在 `{0,5,8}`，补完应为 `{}`） |
| `YOLO_NUM_CLASSES` | 新模型的类别数（`detector.py` 按它 reshape 输出，不改会报维度错） |

改完立刻有两条 assert 帮你兜底（`config.py` 内）：
`SHAPE_IDS` 不许指向表外、`SHAPE_IDS_MISSING` 必须与"表里有但模型没有"完全一致。
再跑 `python3 test/test_protocol.py`（板端是 `/root/vision_ws/tools/test_protocol.py`），
`test_material_shape_table` 会逐字核对十行口径。

模型文件侧还要同步：重新导出 `.bin`（`YOLO_IMGSZ` 必须等于导出尺寸）、更新
`/root/vision_ws/yolov5_best_config.json` 的类别名、必要时重定 `YOLO_CONF_THRES`。

### 上行帧格式（RDK 侧统一解析，三个包可以混流）

STM32 → RDK 的所有上行包走**同一条串口**，由 `comm.py` 的 `_pump()` 统一拆分。
三个 `poll_*` 可以任意顺序、任意频率调用，不会互相吃掉字节。

| 包 | 字节 | 用途 | 启用开关 |
|---|---|---|---|
| 抓取完成 | `0x06` | 「抓完了」动作级信号 | `GRAB_DONE_MODE="byte"` |
| 完成+结果 | `0x06` + `status` | 抓成功/失败/急停/其它 | `GRAB_STATUS_ENABLE=True`（当前 False） |
| **夹爪坐标** | `0x07` + x int16 + y int16 + crc8 | 回传当前坐标（手眼标定取真值） | `POS_ENABLE=True`（当前 False） |

坐标帧细节：

| 字节 | 内容 | 说明 |
|---|---|---|
| 0 | `0x07` | 帧头 |
| 1-2 | x int16 小端 | 当前 X(mm)，有符号 |
| 3-4 | y int16 小端 | 当前 Y(mm)，有符号 |
| 5 | crc8 | 对字节 0~4，poly 0x07 / init 0x00（与下行同一算法） |

参考实现：`comm.build_pos_frame(x, y)`（本地可离线生成测试帧），
PC 侧实时查看：`python3 tools/gantry_monitor.py --port /dev/ttyACM0 --window 10`
（或 `python tools/handeye_chess.py point --corner 10 --port COMx --window 10`）。

> **坐标必须是和下行帧同一个坐标系**，否则标定结果会整体平移。
> 固件没做好之前 `POS_ENABLE` 必须保持 `False`，否则收不到 0x07 会让标定工具超时。

## 六、板端实测数据（2026-10-21）

| 指标 | 值 |
|---|---|
| 相机 | 640×480 MJPG（C100） |
| 模型输入 | (1,3,672,672) NV12 |
| 模型输出 | 3 个尺度 NHWC F32：`(1,84,84,36)` / `(1,42,42,36)` / `(1,21,21,36)` |
| 推理耗时 | pre 3ms + infer 10ms + post 11~14ms |
| 帧率 | 相机输入 30~60fps，Smart fps 约 37 |
| 检测框坐标空间 | **原图 640×480**，与本地 torch 误差 1~3px，无需缩放 |
| 稳定性 | 阈值 0.80 时每帧 1 个框，连续 60 帧零空帧 |

## 七、已知坑（都已踩过，别再踩）

1. **`ai_msgs/Target` 字段是 `rois`，不是 `tracks`** —— 用 `tracks` 会在回调里抛 `AttributeError`。
2. **`score_threshold` 别低于 0.50**：0.25 时一帧能吐 45 个重叠误检，下游完全没法用。
3. **官方前处理是硬件 VPS 直接拉伸，没有 letterbox**：640×480 → 672×672 纵向拉 1.4 倍，形状失真。根治方案是把 bin 重建为 640×480（待定）。
4. **`/image` 是 `sensor_msgs/CompressedImage`**（jpeg），不是 `sensor_msgs/Image`。
5. ~~**串口 color_id 依赖 `COLOR_RANGES_HSV` 的 dict 插入顺序**~~ → **已修**：编号改由 `COLOR_IDS` 显式固定，增删/重排 HSV 区间不会再让 STM32 侧编号漂移。
6. **`HAND_EYE_M` 仍是占位值**：`hand_eye.json` 不存在时节点启动会打 `ERROR` 并反复告警，此时坐标是假的。别拿假坐标驱动龙门实动。
7. **棋盘格不铺平 = 标定白做**：A4 纸翘 2mm，坐标就偏几毫米。必须贴死或用亚克力压平，且**铺在物料所在的那一层高度**上。
8. **棋盘格的 180° 歧义在旧方案里只能靠 `--rot/--mirror` 手动校正**：棋盘对 180° 旋转是对称的，正序/反向配对的残差完全一样。新方案（`handeye_chess.py`）用「夹爪点两个**指名的**角点」定方向，歧义不再存在；但代价是点错了也不会被残差发现——所以必须采那个**验算点**。
9. **去畸变开关和手眼标定必须同口径**：`hand_eye.json` 记了标定时有没有去畸变，节点启动会比对，不一致直接 `ERROR`。表现为"稳定地偏十几毫米"，现场极难定位。
10. **`undistortPoints` 只能用在"像素→毫米"之前**：检测框来自带畸变的原图，颜色统计用带畸变 ROI 没关系（判色不看几何），但**坐标计算必须先去畸变**。
11. **去畸变会让画面边缘"收"进来**：这组内参四角修正 79.6px（旧的可笑内参报的是 202px），等于四周内容整体往中心缩。物料贴在画面最边上时，去畸变前后位置差很多，别拿旧截图对像素。
12. **未标定时节点不再"只警告照发"了**：现在直接拒绝下发（`safety.py`），日志会打 `BLOCKED_UNCALIBRATED`，`下发=` 计数不涨。这是刻意的——台架演示要加 `-p allow_uncalibrated:=true`，详见第十节。别把它当 bug 去查。
13. **重投影误差小 ≠ 内参对**：旧内参重投影 0.289px（比新的 0.257px 还漂亮），但它把直线掰弯了（单应残余 2.5px、边缘折叠）。判内参要用「去畸变后平面棋盘的单应残余」，不是 `calibrateCamera` 自己报的残差——那个是拟合残差，模型过拟合时反而更小。
14. **切向项 p1/p2 在手持标定里基本是假的**：纸一弯，切向项就被喂成 p1≈-0.02，修正量变得方向相关，边缘还会不可逆。本项目固定 p1=p2=0（`--recalib-flags no_tangent`），牺牲 0.05px 单应残余换各向同性和全幅可逆。
15. **`cv2.undistortPoints` 在画面极角不收敛**：5 次固定点迭代，归一化半径 >1.1 处误差能到几十 px（牛顿法解同一模型是 0）。所以别拿画面最角上的像素验证内参，也别在那里摆物料。
16. **`/dev/video0` 是独占的，且 USB 掉线后会变成 `/dev/video1`**：第二条 launch 会报 `Cannot open device`；USB 弹一下重枚举后 `/dev/video0` 直接消失（这时 `hobot_usb_cam` 报的是 `Invalid v4l2 format`，极容易误判成相机坏了）。**已根治**：装 `rdk/udev/60-gc-camera.rules` 建固定链接 `/dev/cam0`，`run_det.sh` / `cam_watchdog.sh` 一律用 `/dev/cam0`；链接缺失时守护会自动扫 `/dev/video*` 挑能出 MJPG 的那个兜底。
17. **别在非交互 shell 里跑 ROS2**：`.bashrc` 只在交互 shell 里 source TROS，`bash -c "ros2 ..."` 会报 `ModuleNotFoundError: No module named 'rclpy'`。任何脚本里跑 ROS2 之前必须显式 `source /opt/tros/humble/setup.bash`。
18. **`--square` 一定是量出来的，不是印出来的**：A4 打印会被驱动缩放 96%~100%，本项目实测按 24mm 用；格子边长错 4%，平移量就整体错 4%。

## 八、手眼标定：用棋盘格，不看夹爪

**核心认识**：夹爪/针尖在画面里只有 1~2 像素宽，人眼读数误差就有几毫米；
而且**相机不可能自己知道龙门坐标**——它只看得见像素，坐标真值只能在 STM32 里。
所以：让棋盘格提供「像素↔毫米」的比例和方向（不需要龙门参与），
龙门坐标只用来做最后一步对齐（1 个锚点，或干脆抓一次量偏差）。

### 8.1 前置：相机内参（去畸变）——**已重标，2026-10-26**

内参文件：`camera_intrinsic.json`（C100，640×480）。**推理链路已经接上**
（`camera_model.py` + `sort_vision_node._fire()`），文件在位就自动启用。启动打印：

```
[camera] 去畸变已启用 | 内参=/root/vision_ws/camera_intrinsic.json | fx=314.9 fy=317.0
         cx=320.4 cy=255.4 | 模型=no_tangent | 标定重投影误差=0.257px
         | 可信半径=0.64(画面归一化) | 边缘最大修正=79.6px
  ⚠ 画面四角往返误差 40px：那里归一化半径 >1.1，cv2 迭代不收敛 + 内参外推，别信画面角上的毫米值
```

**旧内参是坏的，已经换掉**。判断依据不是重投影误差（旧的 0.289px 也很漂亮），
而是「去畸变后平面棋盘的单应残余」——正确去畸变后，网格角点必须能被一个 2D 单应
精确解释，不会掰弯：

| 内参 | 单应残余（12 张） | 正逆一致性 | 结论 |
|---|---|---|---|
| 旧（fx=394.6，含切向项） | **2.498 px** | r=1.0 差 **379 px**（模型折叠） | 把直线掰弯了，丢掉 |
| 新 no_tangent（fx=314.9） | **1.315 px** | 全幅 ≤0.22 px | 采用 |
| 干脆不去畸变 | 1.871 px | — | 旧内参比它更差 |

**这组内参的修正量**（用来判断"要不要去畸变"）：

| 归一化半径 r | 旧 vs 新坐标差 | 说明 |
|---|---|---|
| 0.20 | 2.7 px | 正中间，可忽略 |
| 0.40 | 6.6~7.4 px | 料盘内圈，约 1mm |
| 0.50 | 9.1~14.1 px | 料盘边缘，1.5~2mm |
| 0.64 | 14.8~26.2 px | 再往外，3~4mm |

手眼矩阵是 2×3 仿射，吸收不了非线性畸变 → 边缘物料会稳定地偏出去，
这就是当初「边缘有几 mm 系统误差」的来源。

**两条硬约束（别踩）**：

1. **`valid_radius = 0.64`**：样本角点只覆盖到这里（p90=0.555 + 余量）。
   超出部分是外推，节点会打 `目标在去畸变覆盖区之外…毫米值不可靠`，
   统计行 `边缘外推=N`。料盘在工作区内，所以正常；**别把物料摆到画面最边上**。
2. **只有一个径向模型，切向项 p1=p2=0**：手持打印纸不平会把切向项喂成假值
   （拟合出来 p1≈-0.02，真实镜头 <0.005），导致修正量方向相关（实测 5.3 倍各向异性）、
   边缘不可逆。纯径向模型各向同性（r=0.5 处 8 个方向极差 0.05px）、全幅可逆。
   代价只是单应残余多 0.05px，值得。

关于「画面四角往返误差 40px」：这不是内参坏了。`cv2.undistortPoints` 是 5 次固定点
迭代，在归一化半径 >1.1 的极角上本来就不收敛（牛顿法解同一模型误差是 0）。
那里也超出 `valid_radius`，所以只作提示，不会关掉去畸变。

**内参自检（防"折叠模型"）**：节点启动（`camera_model.py`）会检查
「画面内径向单调 + 工作区正逆一致 ≤0.5px」，不通过就**拒绝启用**（`camera_model`
报 `畸变模型不合理` 并拒绝启用；`handeye_chess.py snap` 也会拒跑）。因为折叠的模型会让
`undistortPoints` 返回垃圾坐标，用它算毫米/标手眼必然是错的，而且表现是"稳定地偏"。

**重标内参**（换镜头、动过对焦、或者怀疑不准时）：

```bash
# 板子上：起采集页，按提示把棋盘推到画面各处，够了会自动解算
python3 tools/board_calib_server.py --square 24        # 浏览器开 http://<板子IP>:8080
# 本地：判据 + 选模型（no_tangent 是本项目选定的模型）
python tools/eval_intrinsic.py --captures <图目录> --square 24 --try-variants
python tools/eval_intrinsic.py --captures <图目录> --square 24 \
       --recalib-flags no_tangent --recalib-out camera_intrinsic.json
```

`--square` 只影响棋盘位姿的平移量，不影响 fx/fy/cx/cy 和畸变系数；
但**打印出来的格子真实边长要量一下**（这次按 24mm 算，打印版标的是 25mm，差 4%，
对 K、D 无影响，写进 json 的 `square_mm_note` 了）。

> ⚠ **一致性铁律**：`hand_eye.json` 里记了标定时到底有没有去畸变。
> 节点启动会拿它和当前开关比对，不一致直接 `ERROR`。
> **换内参 ≠ 换开关**：内参一变，像素坐标系就变了，**旧的手眼矩阵立刻作废**，必须重标。
> 这条也适用于本次重标——之前如果已经用旧内参标过手眼，那份矩阵不能再用。

> **两套手眼方案并存（2026-10-31 恢复 4 锚点方案）**
>
> | 方案 | 工具 | 现场需要做什么 | 冗余 |
> |---|---|---|---|
> | **4 锚点（主用）** | `tools/collect_anchors.py` + `tools/planar_calib.py` | 采 4 个角点（人把夹爪挪过去 / 32 自己走位，串口读坐标） | 4 点超定，残差能查出哪点采歪 |
> | 棋盘格 + 夹爪点两次（备选） | `tools/handeye_chess.py` | 只点 2 个指名角点 | 无冗余，必须多采 1 个验算点 |
>
> 4 锚点主流程：`collect_anchors.py --auto`（或 `--replay` 离线帧）采 4 点 → `planar_calib.py --anchors-file anchors.json` 解算 → 看残差 → 生效（§8.5）。
> 下面 §8.3 / §8.4 是**备选方案**的手工流程。

### 8.2 拍一张标定图

1. 棋盘格**平铺在物料所在平面**（和物料同高，不是夹爪抬起的高度）
2. 贴死压平，不能有翘曲
3. 拍一张，确认棋盘**完整入镜**（不出画面、不过曝）
4. 存成 `board.jpg`

### 8.3 一步得到「像素 → 料盘毫米」

```bash
# 用现成照片（检测节点正占着相机时用这条）
python3 tools/handeye_chess.py snap --image /root/vision_ws/board.jpg --square 24

# 或者现场现拍（先 bash /root/vision_ws/stop_all.sh 停掉检测，相机是独占的）
python3 tools/handeye_chess.py snap --device /dev/cam0 --square 24
```

看三行就够了：

- **检出 54 个角点**（缺了就重拍：棋盘四角都要在画面内、别贴边、别反光）
- **去畸变修正量**（边缘角点会被拉回几十像素——这就是不做去畸变时的系统误差来源）
- **`1mm = X.XXX px` + 拟合残差**（平均 ≤0.5px、最大 ≤1.5px 才算合格）

同时落盘 `handeye/board.json`：54 个角点的像素坐标 + 各自对应的料盘毫米坐标
（`#0` 为原点，x 向右、y 向下，编号 = `row*9 + col`）。

`--square` 只影响尺度自检（格长量准了才能核对龙门单位是不是 mm）；
棋盘格不是 9×6 就加 `--pattern 列 行`。

### 8.4 夹爪点两次（+ 建议一次验算）

挑两个**离得远**的内角点（建议 `#10` 与 `#43`，相距 161mm）。把夹爪移到该角点
正上方、贴近桌面停稳，然后：

```bash
python3 tools/handeye_chess.py point --corner 10 --port /dev/ttyACM0
python3 tools/handeye_chess.py point --corner 43 --port /dev/ttyACM0
```

工具会读 3 秒 32 的坐标，要求波动 <0.8mm（还在动就报错让你重来）；
没有串口时也可以手输 `--gantry X Y`。

**为什么只要两次点触**：2 个点严格确定 4 个自由度（平移 2 + 旋转 1 + 尺度 1）。
棋盘格已经把「像素 → 毫米」包了，人只需要提供料盘 → 龙门的一次相似变换。
夹爪不在正上方也没关系——**固定方向的系统性偏移会被整体吸收**，
只有"每次偏得不一样"才会变成误差（约 σ/2）。

代价是 2 点没有冗余，点错了不会自己暴露。所以**再点一个验算点**（不参与解算）：

```bash
python3 tools/handeye_chess.py point --corner 16 --verify --port /dev/ttyACM0
```

然后解算：

```bash
python3 tools/handeye_chess.py solve
```

`solve` 会打印并检查四项：

| 检查 | 达标 | 不达标说明什么 |
|---|---|---|
| 料盘→龙门尺度 | 1.000000 ±2% | `--square` 填错，或 32 的单位不是 mm |
| 两 anchor 间距 | ≥100mm | 两点太近，角度误差被放大 |
| 验算点误差 | ≤5mm | 有一次点错角点了，或棋盘格不在抓取平面高度上 |
| 四角预测坐标 | 人工核对方向/正负号 | 轴方向或原点口径不对 |

任何一项不过就**拒绝写文件**（确认无误可加 `--force`）。

产物 `/root/vision_ws/hand_eye.json`，字段与旧版兼容
（`matrix` 2×3 / `undistorted` / `mean_residual` / `max_residual` / `n_points`），
另外多了 `verified` / `verify_error_mm` / `scale_board_to_gantry` / `anchors` 便于追责。

### 8.5 生效

`hand_eye.json` 已经写在节点会去找的路径上，重启业务节点即可：

```bash
bash /root/vision_ws/restart_vision.sh
```

节点启动时会打印：

```
[hand_eye] 已标定 | 来源=/root/vision_ws/hand_eye.json | 残差 平均0.31mm 最大0.31mm | 点数=3
```

没标定则是 `ERROR` 告警 + 每次下发前 `WARN`，防止拿假坐标动龙门。

### 8.6 STM32 坐标回传（已实测，2026-10-28）

固件实际发的是 **ASCII 文本帧**，不是协议文档里的 6 字节二进制：

```text
POS A:655279 B:3 X:-199.98 Y:-199.97 Adeg:-3599.56 Bdeg:-0.02 valid:3
```

- 约 **8 Hz**；`valid:0` = 未归零/不可信，解析器直接丢弃
- 抓取完成回 **`OK` 文本**（也兼容 `0x06` 字节），两种都认
- RDK 侧已完成：`comm.py` 统一解析泵、`/gantry/pos` 话题、`POS_ENABLE=True`、
  串口设备名自适配（`/dev/ttyACM0` 漂移也能找到）

自查串口通不通（不用起整条链路）：

```bash
python3 tools/handeye_chess.py point --corner 10 --port /dev/ttyACM0
# 会打印「收到 N 帧，中位 (x, y)，波动 0.xx mm」，收不到帧就是没回传
```

### 8.7 自检（不需要相机 / 不需要板子 / 不需要 STM32）

```bash
python3 tools/handeye_chess.py selftest   # 7 组：相似变换/两点解算/尺度异常/点错/镜像/compose
python3 tools/test_protocol.py            # 板端路径；本地是 test/test_protocol.py
                                          # 协议 + 标定 + 内参闸 + 安全闸 + 精修 + 新手眼，262 项
python3 tools/hsv_calib.py --data 标定图片 # HSV 阈值标定（见第九节）
```

## 九、颜色阈值标定：别手调，用照片算

现场物料打印出来后，**每种颜色拍一叠照片**，用工具算出建议阈值——手调阈值没有客观
依据，也说不清"到底会不会和别的颜色混"。

### 9.1 拍照要求

```
标定图片/
  green/  1.jpg  2.jpg ...      # 目录名 = config.py 里的英文色名
  red/    1.jpg  2.jpg ...
  blue/   ...
```

* 物料放在画面**正中间**，占画面 1/3 以上（工具只取中心 40% 区域统计）
* 用**最终现场的光照**（补光灯开着），不要用手机闪光灯
* 每种颜色 **≥8 张**，覆盖不同摆放角度
* 格式 jpg/png 都行

### 9.2 出报告

```bash
python tools/hsv_calib.py --data 标定图片 --report hsv_report.md
```

报告里有四块：

| 块 | 内容 | 怎么用 |
|---|---|---|
| 一、H/S/V 分布 | 每种颜色的 H 区间、S/V 的 p1/p50/p99 | 看实测值，别猜 |
| 二、冲突检查 | 哪两种颜色的 H 区间重叠、重叠几度 | 重叠就得靠 S/V 再分，或物料本身太接近 |
| 三、当前阈值表现 | 每种颜色的**召回率**、被别的颜色抢走多少 | 召回 <60% 说明现在根本判不出来 |
| 四、建议阈值 | 可直接粘贴进 `config.py` 的代码 | 复制替换 `COLOR_RANGES_HSV` |

只看建议片段：`python tools/hsv_calib.py --data 标定图片 --apply`

### 9.3 两个已知教训

1. **S 下限不能拍脑袋抬到 70**：现场实测绿色物料的 S 中位数只有 **39**，
   而 `config.py` 现在是 70 → 一上手就全判失败。工具给的建议是"实测 1% 分位数再留余量"。
2. **红色的 H 跨 0°**（H≈178 和 H≈2 是同一个红）：工具用圆统计自动识别，
   建议区间会拆成 `[0, hi]` + `RED_HSV_LOWER2` 两段，别自己拍一段 `[0,10]` 就完事。

## 十、安全闸与故障处理（上线前必读）

### 10.1 两道闸：默认都是"关着"的

`sort_vision_node` 下发改坐标之前会过两道检查（`safety.py`），任何一道不过就**拒绝下发**，
只打 ERROR 日志 + 发状态，不会偷偷把坐标发出去：

| 闸 | 什么时候关 | 原因 |
|---|---|---|
| **标定闸** | `hand_eye.json` 不存在 | 此时坐标来自 `config.HAND_EYE_M` 占位值，是**假的**。龙门装好后一旦忘了标定就会满场乱走 |
| **串口闸** | `/dev/ttyACM0` 打不开或写失败 | 此时字节根本没发给 STM32，日志里却"看起来在抓" |

启动时会连打两行横幅，一眼看出现在能不能动：

```
安全闸[标定]: 🔒 关闭中（未标定，拒绝下发；要演示请加 -p allow_uncalibrated:=true）
安全闸[串口]: 🔒 故障（打不开，拒绝下发并周期性重试）
```

状态同时发到 `/sort/state`：`BLOCKED_UNCALIBRATED` / `BLOCKED_SERIAL_DOWN` /
`SERIAL_ERROR` / `SERIAL_OK`。统计行里有 `安全闸拦截=` 和 `串口失败=` 两个计数。

**台架演示要显式放开**（两道都要）：

```bash
python3 sort_vision_node.py --ros-args -p serial_sim:=true -p allow_uncalibrated:=true
```

> 也可以改 `config.py` 的 `SAFETY_REQUIRE_CALIB=False` / `ALLOW_UNCALIBRATED=True` /
> `SERIAL_SIM_ON_FAIL=True`，但**上线前务必改回来**。

### 10.2 串口掉了会自愈

USB 转串口会掉（热插拔、供电、驱动）。节点行为：

1. 写失败 → 立刻解除抓取窗口、`serial_ok=False`、状态 `SEND_FAIL`
2. 每 `SERIAL_REOPEN_S`（默认 5s）重试打开一次
3. 打开成功 → 状态 `SERIAL_OK`，继续正常下发

`SERIAL_SIM_ON_FAIL=False`（默认）时**不会**静默退化成模拟模式——这条很重要，
否则现场会出现"日志里抓得很欢、实际一个字节没发"的假象。

### 10.3 标定热加载：不用重启节点

```bash
ros2 service call /sort/reload_calib std_srvs/srv/Trigger
```

重读 `hand_eye.json` 和 `camera_intrinsic.json`，并重新做一致性检查。
标定完直接在终端跑这一句就行，节点和 `screen` 会话都不用动。

### 10.4 节拍参数不用改代码

```bash
python3 sort_vision_node.py --ros-args -p grab_cycle_s:=4.5 -p grab_timeout_s:=10.0
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `grab_cycle_s` | 6.0 | timer 模式下一次抓取循环多长。**实测办法**：放下料 → 手动发一条 `/sort/start` → 秒表记到机械臂完全退出视野，重复 5 次取中位数 +10% 余量 |
| `grab_timeout_s` | 12.0 | byte 模式的兜底超时 |
| `grab_done_mode` | timer | 改 `byte` 就走 STM32 的 `0x06` 完成字节 |

### 10.5 抓取点贴合：用轮廓质心，不用框中心

YOLO 的框天生比实物大一圈（回归误差 + 阴影 + stride 8 网格取整），框中心跟着偏，
而 **1px ≈ 0.27mm**，偏 8px 就是 2mm。物料是单色塑料件，颜色边界能到亚像素，比模型回归准，
所以默认在框内做颜色分割，用**轮廓质心**当抓取点：

| 参数 | 默认 | 说明 |
|---|---|---|
| `grasp_refine` | True | 关掉退回旧的框中心 |
| `grasp_point_mode` | centroid | `centroid` 质心 / `rect` 最小外接矩形中心（长条料更稳，还给出长宽和角度）/ `bbox` 旧行为 |
| `grasp_min_fill` | 0.10 | 框内着色像素占比下限，低于它说明颜色分割不可信 → 回退框中心 |
| `grasp_min_px` | 60 | 着色像素太少（太远/糊）不精修 |
| `grasp_margin` | 8 | 框外扩多少像素找轮廓（补 YOLO 框偏小的情况） |
| `grasp_min_coverage` | 0.40 | 掩膜面积 / **框面积** 下限（原来的 `min_fill` 只除以「扩展后的小图」，框一小就虚高，实测把绿三棱柱误杀过） |
| `grasp_max_center_off` | 0.35 | 质心距框中心的最大距离（占框短边比例），超了说明掩膜只框到物体的一半 → 回退 |
| `grasp_adaptive` | True | 粗掩膜铺满整个框（掩膜长宽 ≥ 框的 1.15 倍）时，用框内**中位色**再收窄一次 |
| `grasp_achromatic_otus` | True | 白/黑物料用**明度 Otsu** 兜底（见下） |

```bash
# 临时对比：老行为 vs 新行为，同一盘料各跑一轮
ros2 run ... 或  python3 sort_vision_node.py --ros-args -p grasp_point_mode:=bbox
```

**白/黑物料为什么要 Otsu 兜底**：白色物料的 HSV 是「任意色相 + 低饱和 + 高亮」，
而白台面/白纸**也是**——颜色区间必然把背景一起框进来，实测白色圆柱的掩膜是"围着
物体的一圈背景"，实心度只有 0.37，调阈值救不回来。但物体和台面之间总有一条明暗边，
于是对框内明度做 Otsu 二分，二分后**丢掉连着画面边缘的那一类**（台面连边、物料不连），
就是物料。这个方法只在颜色掩膜不可信时启用，彩色物料仍走颜色。

**三道闸（宁可回退也别下发错点）**
1. 掩膜没铺满框（覆盖率 < 0.40）→ 回退
2. 掩膜不是一坨（实心度 < 0.60）→ 回退（比如只框到边缘一圈）
3. 质心离框中心太远（> 0.35 短边）→ 回退（掩膜只覆盖了物体半边）

**怎么看效果**
- 统计行 `抓取点精修=成功/回退`，日志里带方法和全部指标：
  `抓取点精修[color_adaptive/centroid] 抓取点=(x,y) 贴合框=(...) 覆盖率=54% 实心=0.91 尺寸=48x46 角度=10° 框中心=(...) 偏移=8.3px`
- `偏移` 稳定在 5~10px 说明**模型框确实比实物大一圈**（实测绿料均值 7.9px ≈ 2.4mm），
  此时质心比框中心更贴；质心抖动 ≈ 2.3px 反而小于框中心抖动 3.0px。
- `回退(框中心) 原因=...` 会写清哪道闸拦的；`tools/refine_diag.py` 可以把现场
  帧存成 crop/mask 图（`_diag/`），直接看掩膜长什么样。
- 精修点仍是**像素**，之后才走去畸变 → 单应 → mm，口径没变。

## 十一、还没闭环的事

- [ ] 手眼标定（棋盘格铺平 → `handeye_chess.py snap` → 夹爪点 #10/#43 + 验算点 → `solve`，验收验算误差 ≤5mm）
- [ ] **确认 STM32 固件已按 10 字节（无 z）解析**，CRC 在索引 8、帧尾在索引 9
- [ ] 若采用方案 B：STM32 固件增加 `0x07` 坐标回传帧，然后 `POS_ENABLE=True` + `GRAB_DONE_MODE="byte"`
- [ ] 实机确认去畸变后落点精度（中心 vs 边缘各抓一次，对比偏差）
- [x] 相机去畸变接入 live 管线（`camera_model.py` + `_fire()`，含标定/推理口径一致性检查）
- [x] RDK 侧坐标回传接收（解析 + `/gantry/pos` 话题 + 锚点采集工具）
- [ ] 抓取循环时长标定：实测后调 `grab_cycle_s`（或改 `GRAB_DONE_MODE="byte"`）
- [ ] 串口协议与 STM32 固件对齐（视觉侧 AA55+CRC8 vs 控制侧 `chassis_driver.py` 的 0x6C 帧）
- [ ] 决定是否重建 640×480 的 bin 以消除拉伸失真
- [x] 安全闸：未标定 / 串口掉线一律拒绝下发（`safety.py`，含启动横幅与状态上报）
- [x] 串口掉线自愈（周期性重连，不再静默退化成模拟模式）
- [x] `/sort/reload_calib` 标定热加载服务
- [x] 节拍参数命令行覆盖（`grab_cycle_s` / `grab_timeout_s` / `grab_done_mode`）
- [x] HSV 阈值标定工具（`tools/hsv_calib.py`，照片 → 分位数 → 建议阈值 + 冲突检查）
- [x] 抓取点改用颜色轮廓质心（`grasp_refine.py`，框中心偏移可观测，可一键退回）
- [x] 实机验证精修有效性：绿料 50/50 成功，偏移均值 7.9px（≈2.4mm），质心抖动 2.3px < 框中心 3.0px
- [ ] 白/黑物料的 Otsu 兜底还没在现场白料上实测过（代码 + 合成单测已过）
- [ ] 实机对比 `grasp_point_mode=bbox` 与 `centroid` 各抓 5 次，确认质心更准
- [ ] 各颜色实物拍照片跑 `hsv_calib.py`，替换 `COLOR_RANGES_HSV`（等物料打印）