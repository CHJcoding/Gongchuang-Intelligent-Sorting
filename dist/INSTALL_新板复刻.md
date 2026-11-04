# 复刻到另一块 RDK X5 —— 安装说明

> 目标：在一块**全新的 RDK X5** 上把「相机 → YOLOv8 BPU 识别 → 判色/编号 → 串口下发 → 网页预览」整条链路跑起来。
> 生成时间以包内文件为准；代码与配置直接取自现在这台已跑通的板子。

---

## 一、硬件清单（缺一不可）

| 项 | 规格 | 说明 |
|---|---|---|
| RDK X5 开发板 | 与原板同型号 | 官方镜像 3.1.0（Ubuntu 22.04 / kernel 6.1.83 / TROS Humble 2.3.1） |
| USB 相机 | `0c45:636b`（HJ USB 2.0 Camera） | udev 规则同时兼容 `2ce3:c670`；其他型号要改规则 |
| 相机线 | 短、粗的 USB 线，**直插板子**，尽量别过 hub | 实测过 hub + 长线会偶发掉线重枚举 |
| 棋盘格 | 9×6 内角点、方格 24mm 打印图 | 内参标定用，包内带 `tools/chessboard_9x6.png` |
| STM32 控制板 | VID `0483` PID `5740`（虚拟串口） | 用 udev 固定成 `/dev/ttyGC`，避免 ttyACM 编号漂移 |
| 12V 电源 / 网线 | — | 网线接同一网段，方便 SSH 与网页预览 |

## 二、软件依赖（官方镜像已自带，仅需核对）

```bash
. /etc/os-release && echo $PRETTY_NAME     # Ubuntu 22.04.5 LTS
cat /etc/version                           # 3.1.0
ls /opt/tros/humble                        # TROS Humble 2.3.1
dpkg -l | grep -i hobot-dnn                # hobot-dnn 3.0.1
python3 -V                                 # 3.10.12
python3 -c "import cv2, numpy, serial; print(cv2.__version__, numpy.__version__, serial.VERSION)"
# 期望: 4.10.0 1.26.4 3.5
```

缺 `pyserial` 时装：`apt install -y python3-serial`
缺 `opencv` 时装：`pip3 install opencv-python==4.10.0.84 numpy==1.26.4`

> ⚠ 模型 `gc_best_1029.bin` 是用 OpenExplorer 3.15.55 工具链导出的，本板 hbrt 是 3.15.54，
> 加载时会打一条 `Inconsistency between the hbrt library version ...` 警告。
> **本板实测可正常输出（8/8 张训练图全中，IoU 0.96~0.99）**，可以忽略；
> 若新板是别的版本、出现「输出与输入无关」，先用 `test/smoke_yolov8.py` 复测，再考虑用同版本工具链重导。

## 三、安装（3 条命令）

```bash
# 1) 把 gc_deploy.tar.gz 拷到新板（在你电脑上执行）
scp gc_deploy.tar.gz root@<新板IP>:/root/

# 2) 在新板上解压并安装
ssh root@<新板IP>
tar xzf /root/gc_deploy.tar.gz -C /root
bash /root/install_on_new_board.sh

# 3) 重启 udev 后重插相机与 STM32（或直接重启板子）
reboot
```

安装脚本会做：拷文件到 `/root/vision_ws`、装两条 udev 规则、`udevadm reload+trigger`、补权限、检查依赖、给脚本加执行位。

## 四、逐台必须重做的三件事（不能拷）

### 1. 内参标定（相机是个体，内参必须重标）

```bash
# 网页点选式（推荐，30 fps 推流，手点 12 张）
bash /root/vision_ws/tools/board_calib_server.py --port 8080 --square 24
# 浏览器打开 http://<板子IP>:8080/ ，按提示把棋盘格摆到中央/四边/四角，各拍一张，凑满 12 张自动解算
# 结果写到 /root/vision_ws/camera_intrinsic.json
```

判定标准：`reproj error < 0.4 px`、`valid_radius > 0.6`。解算完可用下面的自检：

```bash
python3 /root/vision_ws/tools/eval_intrinsic.py --try-variants
# 看 H-mean（越小越好）、可逆半径（要大）、各向异性（要接近 1.00x）
```

> 不做内参也能跑，但**画面边缘会有几毫米系统误差**（本板实测旧内参在 r=0.64 处差了 15~26 px）。

### 2. 手眼标定（安装位置每台都不一样，必须重标）

```bash
# 先删旧值，避免安全闸放行错矩阵
rm -f /root/vision_ws/hand_eye.json /root/vision_ws/vision_sorter/hand_eye.json

# ① 棋盘格平铺在料盘上（和物料同高），拍/读一张，得到像素->料盘的换算
python3 /root/vision_ws/tools/handeye_chess.py snap --image /root/vision_ws/board.jpg --square 24

# ② 夹爪移到 #10 正上方停稳，记一次；再到 #43 记一次；最后 #16 做验算
python3 /root/vision_ws/tools/handeye_chess.py point --corner 10 --port /dev/ttyACM0
python3 /root/vision_ws/tools/handeye_chess.py point --corner 43 --port /dev/ttyACM0
python3 /root/vision_ws/tools/handeye_chess.py point --corner 16 --verify --port /dev/ttyACM0

# ③ 解算（尺度/间距/验算/四角方向四项检查，不过就拒写）
python3 /root/vision_ws/tools/handeye_chess.py solve
# 结果写 /root/vision_ws/hand_eye.json
```

验收：`verify_error_mm ≤ 5mm`（尺度必须 ≈1.000000），并且 `hand_eye.json` 里
`undistorted` 与当前内参开关一致。

> 采点要点：夹爪**不必完全在正上方**，只要每次偏的方向/大小一致，固定偏移会被矩阵整体吸收；
> 每次偏得不一样才是真误差（误差 ≈ 抖动 σ / 2）。

### 3. HSV 阈值现场复核（光照每台不同）

```bash
python3 /root/vision_ws/tools/hsv_calib.py --image 现场照片.jpg
# 或直接在 /root/vision_ws/vision_sorter/config.py 里改 COLOR_RANGES_HSV
```

**注意**：先确认相机 `brightness=50 / saturation=60`（驱动默认值），阈值是在这个前提下调的。
改了亮度饱和度必须重调阈值，否则颜色全线判失败。

## 五、启动与验收

```bash
bash /root/vision_ws/restart_vision.sh
# 期望输出：
#   相机 OK，/image = 30.0 fps
#   相机节点/识别节点/预览服务 都「运行中」
#   预览地址: http://<板子IP>:8001/
```

浏览器打开 `http://<板子IP>:8001/` 应看到实时画面，物料上有：
黄细线 = 原始 YOLO 框，绿框 = OpenCV 贴合旋转框，红点 = 抓取点。

跑一遍离线单测（不需要相机）：

```bash
cd /root/vision_ws/tools && python3 test_protocol.py    # 本地仓库里是 test/test_protocol.py
```

## 六、常见坑（都是这台板子上踩过的）

| 现象 | 真因 | 处理 |
|---|---|---|
| `hobot_usb_cam: Cannot open device` | 已有进程占着 `/dev/cam0` | 先 `bash stop_all.sh`，再启动 |
| 每 10 秒重启一次 | 两个 watchdog 同时跑 | 守护脚本有 flock 单实例锁，别手工再起一个 |
| 预览空白页 | 8000 被孤儿 nginx 静态页占用 | 用 `:8001`；或 `stop_all.sh` 清掉 nginx |
| `Cannot open device /dev/video0` | USB 掉线重枚举，节点号漂了 | 必须用 `/dev/cam0`（udev 固定），不要写死 video0 |
| 颜色全判失败 | 相机 brightness/saturation 被改过 | 恢复默认值再复核 HSV |
| 坐标全被拦 | 未标定 / 串口没插 | 看日志里的 `安全闸` 行；插好 `/dev/ttyGC` |