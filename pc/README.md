# PC 端分拣（用电脑代替 RDK X5）

板子上那套链路（ROS2 取图 → BPU 推理 → 串口下发）在电脑上重新拼了一遍，
**算法代码一份不复制**：`config / comm / camera_model / hand_eye / grasp_refine /
color_classifier` 全部直接从 `rdk/vision_sorter/` 导入。

```
USB 相机 → YOLO(best.pt, 10 类形状) → HSV 判颜色 → OpenCV 贴合框求抓取点
        → 去畸变 → 手眼矩阵 → 龙门架 mm → 串口 10 字节帧 → H7 → 等 OK
```

## 一、跑起来（当前电脑）

```bash
# 0) 依赖（已装好，换机器时再跑）
D:/yolo/envs/yolo/python.exe -m pip install pyserial

# 1) 不开相机、不开串口：用验证集图片把整条链路走一遍
D:/yolo/envs/yolo/python.exe pc/pc_sort.py --selftest

# 2) 看电脑上有哪些串口（找 H7）
D:/yolo/envs/yolo/python.exe pc/pc_sort.py --list-serial

# 3) 确认 H7 到底在不在发数据（抓 5 秒原始字节）
D:/yolo/envs/yolo/python.exe pc/pc_sort.py --probe-serial COM7

# 4) 真相机 + 不发串口（先看识别准不准）
D:/yolo/envs/yolo/python.exe pc/pc_sort.py --source near --dry-run

# 5) 真发（手眼标定完再做）
D:/yolo/envs/yolo/python.exe pc/pc_sort.py --source near --port COM7
```

窗口里有按键：`q` 退出、`s` 存图、`r` 重载内参/手眼、`d` 切换 dry-run、`p` 暂停下发。

## 二、文件放哪

| 文件 | 作用 | 现状 |
|---|---|---|
| `pc/pc_config.py` | 所有 PC 端参数（相机序号、串口、权重、阈值） | 已写好 |
| `pc/pc_sort.py` | 主程序 | 已写好 |
| `pc/hsv_calib.py` | 颜色阈值标定（交互 / 批量 / 校验） | 已写好，待真机标定 |
| `pc/calib_intrinsic.py` | 内参标定（棋盘格 + 四项体检） | 已写好，待真机标定 |
| `pc/calib_handeye.py` | 手眼标定（eye-in-hand / eye-to-hand） | 已写好，待真机标定 |
| `camera_intrinsic.json` | 近端相机内参 | 已有（板端 10-26 重标那份） |
| `camera_intrinsic_top.json` | 顶部相机内参 | **待标**（深度的还没插） |
| `hand_eye_near.json` | 近端手眼（eye-in-hand） | **待标** |
| `hand_eye_top.json` | 顶部手眼（eye-to-hand） | **待标** |
| `runs/v8s_vla_10cls/weights/best.pt` | 10 类形状模型 | 已有（mAP50 0.96） |

⚠️ **两个相机的手眼矩阵绝不能共用**：近端是 eye-in-hand（相机跟着夹爪动，
矩阵只在夹爪停住的那个位姿下有效），顶部是 eye-to-hand（固定安装）。
程序里每个相机角色各自绑一个 json，文件名分开就是为了防止搞混。

⚠️ 手眼没标定时程序会**拒绝下发**（只显示、不动作），要强行发得加
`--allow-uncalibrated`（只用于调试）。另外它会核对“用的是不是我叫的那个文件”——
如果 `hand_eye_near.json` 不存在，它不会偷偷用 GC 根目录下板端那份旧矩阵。

## 三、两个相机怎么切

`pc_config.CAMERAS` 里每个角色一块配置：

```python
"near": {"enabled": True,  "kind": "uvc",    "index": 0, ...}   # C100 装在夹爪近端
"top":  {"enabled": False, "kind": "gemini", ...}               # 顶上的深度相机
```

```bash
# 只跑近端
python pc/pc_sort.py --source near
# 两个都跑（各自一个窗口，各自一套内参/手眼）
python pc/pc_sort.py --source near,top
# 临时换相机序号（插了两个 UVC，分不清哪个是哪个时）
python pc/pc_sort.py --source near --camera-index 1
```

## 四、深度相机（Gemini）怎么接

现在 `GeminiCamera` 只留了接口，插上之后三步：

1. 装 SDK：奥比中光 Orbbec SDK v2 的 Python 绑定（`pyorbbecsdk`），
   或直接用 pyorbbecsdk 的 whl（Windows 有 x64 预编译包）。
2. 实现 `GeminiCamera.open()/read()`：拿到 **彩色帧** 就够跑现有流程；
   要 3D 抓取时再读深度帧，用 `depth[y, x]` 给手眼矩阵补一个 z。
3. 顶部相机标内参（棋盘格）+ 标手眼（4 锚点），文件放
   `camera_intrinsic_top.json` / `hand_eye_top.json`，然后把
   `pc_config.CAMERAS["top"]["enabled"]` 改成 `True`。

代码层面不用改别的：`read()` 返回 BGR 帧，后面全一样。

## 五、PC 上必须重标的东西

1. **颜色阈值**（最可能出问题）。板端的 HSV 区间是照着板载相机调的
   （`brightness=50 / contrast=32 / saturation=60 / exposure=900`），
   PC 相机的自动曝光/白平衡完全不同 → 同一块绿料可能判不出来。

   先看数据，再改 `pc_config.COLOR_RANGES_OVERRIDE`：

   ```bash
   python pc/pc_sort.py --source near --dry-run --hsv
   ```

   输出形如 `HSV中位(72,161,152) 彩色62% 票=green:58%`——
   把各色的 H/S/V 中位数记下来，照着改 `pc_config.COLOR_RANGES_OVERRIDE`
   里的区间（只写要改的颜色，板端原值不动）。

2. **内参**（换了镜头/改了分辨率/换相机都要重标）。PC 端工具：

   ```bash
   python pc/calib_intrinsic.py --role near
   ```

   把棋盘格（9×6 内角、格子 24mm）举到相机前，摆 12~20 个位姿：
   **画面四角都要摆到**，倾斜要够（不要全是正对），每次按 `SPACE`；
   按 `s` 解算保存为 `camera_intrinsic_near.json`。
   工具会拒收"和已有样本太像"的照片，四角覆盖率不够会警告。

   保存前它会自己体检：重投影误差 <0.5px、单应残余 <1.5px、
   可逆半径 >1.6（不会在画面边角折叠）、各向异性 <1.5（不会某个方向
   修正特别大）。任何一项不过，就别用这份内参。

   换机器/想复核已有内参：`python pc/calib_intrinsic.py --check camera_intrinsic_near.json`

3. **手眼**。相机位置一变（或者换了台电脑/换了相机），手眼必须重标。
   两套模式，看你相机装在哪：

   - **相机随夹爪动**（装在夹爪上）：`python pc/calib_handeye.py --mode eye_in_hand --role near --port COM7`
     棋盘格固定在台面上别动，机械臂带着相机走 4~6 个不同位姿，
     每个位姿停稳后按 `SPACE`。
   - **相机固定**（装在顶上，夹爪在画面里）：`python pc/calib_handeye.py --mode eye_to_hand --role top --port COM7`
     夹爪依次顶住棋盘角点 `10 16 37 43 11`（矩形四角 + 一个不对称点），
     一个位置一条记录。

   ⚠ **朝向必须人工确认**：窗口里会把"即将记录的那个角"画成红点。
   按 `m` 循环 identity / rot180 / flipH / flipV，直到**红点落在你实际
   顶住的那个角上**再按 `SPACE`。这一步不能省 —— 矩形四角在整体转
   180° 后是同一个构型，残差数学上一样小（实测都 0.00mm），没有任何
   算法能替你判断朝向；选错会得到一个镜像/转 180° 的矩阵，
   抓取位置全错但看起来"标定成功了"。

   解算后验收：**平均 ≤5mm、最大 ≤8mm**，超过就重标（通常是点位没停稳，
   或者机械臂走位跨度太小 —— 工具会提示"跨度不足"，要求 L 形走位）。

   老方案（板端 4 锚点）还在 `tools/collect_anchors.py` + `tools/planar_calib.py`，
   现在作为备选：只在 PC 上跑不了、必须用板子时用。

## 六、串口协议（跟板端完全一致）

下行 10 字节：`AA 55 | 物料编号 | x int16 LE | y int16 LE | crc8 | 0x0D`
（编号 = 形状*10+颜色；旧形状圆锥/镂空正方体用 100~119）。
上行：H7 抓完发 `0x06` 或文本 `OK`，程序收到才允许发下一个。

H7 在 8Hz 广播 `POS A:.. X:.. Y:.. valid:..` 文本帧，程序会顺手读掉
（保持缓冲干净），需要的话可以拿它在界面上显示夹爪坐标。

## 七、和板端不一致的地方（有意为之）

| 项 | 板端 | PC |
|---|---|---|
| 取图 | ROS2 `/image` 话题 | `cv2.VideoCapture` |
| 推理 | BPU `.bin`（pyeasy_dnn） | PyTorch `best.pt`（GPU） |
| 显示 | 网页预览 :8001 | `cv2.imshow` 窗口 |
| 多相机 | 不支持（单目） | 支持 near / top 各自一套几何 |
| 颜色阈值 | 板载相机调好的 | 大概率要按 `--hsv` 重标 |

## 八、自测结果（2026-11-25）

```
图片 3 张 / 检出 21 个 / 判出颜色 7 个 / 有编号 7 个
自测通过
```

检出、颜色、编号、组帧（`comm.build_frame`）都通了；验证集是合成渲染图，
颜色不在板端阈值内属正常现象（真实相机需要按第五节重标）。