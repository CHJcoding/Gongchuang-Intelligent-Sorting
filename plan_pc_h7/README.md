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
| `plan_pc_h7/pc_config.py` | 所有 PC 端参数（相机序号、串口、权重、阈值、判色开关） | 已写好 |
| `plan_pc_h7/pc_sort.py` | 主程序 | 已写好 |
| `plan_pc_h7/color_backend.py` | 判色后端：深度当掩膜 + IR 剔高光 + 多帧投票 | 已写好，自测 20/20 |
| `plan_pc_h7/hsv_calib.py` | 颜色阈值标定（交互 / 批量 / 校验） | 已写好，待真机标定 |
| `plan_pc_h7/calib_intrinsic.py` | 内参标定（棋盘格 + 四项体检） | 已写好，待真机标定 |
| `plan_pc_h7/calib_handeye.py` | 手眼标定（eye-in-hand / eye-to-hand） | 已写好，待真机标定 |
| `plan_pc_h7/cameras.py` | 按 DirectShow 设备名找相机序号 | 已用（pygrabber） |
| `plan_pc_h7/list_cameras.py` | 列出所有相机并各存一帧带编号的图 | 已用 |
| `camera_intrinsic.json` | 近端相机内参 | 已有（板端 10-26 重标那份） |
| `camera_intrinsic_top.json` | 顶部相机内参 | **待标**（深度的还没插） |
| `hand_eye_near.json` | 近端手眼（eye-in-hand） | **待标** |
| `hand_eye_top.json` | 顶部手眼（eye-to-hand） | **待标** |
| `runs/v8s_9cls_pinyin_1126c/weights/best.pt` | 拼音 9 类模型（vla 数据集训练） | 训练完自动生效（见下） |
| `weights/10cls_1126b/gc_10cls_1126b.pt` | 归档的 10 类模型（类别名是缩写） | 兜底用，mAP50 0.919 |

⚠️ **两个相机的手眼矩阵绝不能共用**：近端是 eye-in-hand（相机跟着夹爪动，
矩阵只在夹爪停住的那个位姿下有效），顶部是 eye-to-hand（固定安装）。
程序里每个相机角色各自绑一个 json，文件名分开就是为了防止搞混。

⚠️ 手眼没标定时程序会**拒绝下发**（只显示、不动作），要强行发得加
`--allow-uncalibrated`（只用于调试）。另外它会核对“用的是不是我叫的那个文件”——
如果 `hand_eye_near.json` 不存在，它不会偷偷用 GC 根目录下板端那份旧矩阵。

## 换模型：不用改任何代码

`pc_config.WEIGHTS` 指向 `runs/v8s_9cls_pinyin_1126c/weights/best.pt`。
`pc_config.resolve_weights()` 的查找顺序是：

1. 命令行 `--weights` 或配置里的路径（存在就用）
2. 归档模型 `weights/10cls_1126b/gc_10cls_1126b.pt`（已知能用）
3. `runs/*/weights/best.pt` 里最新的一个（可能挑到训练半成品，会打警告）

所以训练脚本写出 `best.pt` 后，**下一次运行自动就用新模型**，不需要改配置。

类别名支持两种写法（都是同一批形状，只是命名不同），程序按名字翻译成业务形状名：

| 数据集标签（拼音） | 板端缩写 | 业务形状 | 形状号 |
|---|---|---|---|
| `liulengzhu` | `LLZ` | hexagonal_prism 六棱柱 | 8 |
| `wulengzhu` | `WLZ` | pentagonal_prism 五棱柱 | 7 |
| `sanlengzhu` | `SLZ` | triangular_prism 三棱柱 | 3 |
| `yuanzhu` | `YZHU` | cylinder 圆柱 | 6 |
| `zhengfangti` | `ZFT` | cube 正方体 | 5 |
| `simianti` | `SMT` | tetrahedron 四面体 | 9 |
| `changfangti` | `CFT` | cuboid 长方体 | 0 |
| `yuanzhui` | `YZ` | cone 圆锥 | 10 |
| `qiu` | `QIU` | sphere 球 | 2 |

注：五面体（`WMT`）与圆台（`YTAI`）目前**没有训练数据**，模型不会输出这两类。

## 三、两个相机怎么切

`pc_config.CAMERAS` 里每个角色一块配置：

```python
"near": {"enabled": True,  "kind": "uvc",    "name": "USB Camera", "index": 1, ...}  # C100（夹爪近端）
"top":  {"enabled": False, "kind": "gemini", ...}                                  # 顶上深度相机
```

**按名字找相机，别记序号**：Windows 上 `cv2.VideoCapture(index)` 的序号会随插拔变，
笔记本自带摄像头、IR 摄像头、ToDesk 虚拟摄像头都会挤进来。所以 `cameras.py` 用
pygrabber 读 DirectShow 设备名，把 `name` 翻译成当前序号；名字找不到才退回 `index`。

本机实测（2026-11-26）：

| index | DirectShow 名字 | 说明 |
|---|---|---|
| 0 | `ASUS FHD webcam` | 笔记本自带，**不是** C100 |
| 1 | `USB Camera` | C100（`VID_2BC5`），**默认用这个** |
| 2 | `ToDesk Camera` | 虚拟摄像头，抓出来全黑 |

启动时日志会打印 `[相机] 按名字 'USB Camera' 找到 index 1（USB Camera）`，
看到这行就说明选对了。

```bash
# 只跑近端
python pc/pc_sort.py --source near
# 两个都跑（各自一个窗口，各自一套内参/手眼）
python pc/pc_sort.py --source near,top
# 临时强制某个序号（覆盖名字匹配，插了两个同名 UVC 时用）
python pc/pc_sort.py --source near --camera-index 1
# 看当前有哪些相机、哪张图是哪个
python plan_pc_h7/list_cameras.py
```

## 四、深度相机（Gemini）怎么接

Ubuntu/VMware 下已经接入 Orbbec SDK v2：`GeminiCamera` 会打开 RGB + Depth，使用
设备出厂的 Depth-to-Color 标定；RGB 画面**不会**被错误地左右切分。Gemini 是否
公开原始左右 IR，则由固件决定。先运行：

```bash
cd /mnt/hgfs/sharing/GC_ubuntu_20261127/plan_pc_h7
./0b_gemini_probe.sh       # 只读列出 RGB/Depth/IR profile
./0c_gemini_viewer.sh      # 打开 RGB、Depth、IR-L、IR-R（若设备提供）
```

VMware 菜单必须选择 `VM > Removable Devices > Gemini... > Connect (Disconnect from
Windows)`，否则 Ubuntu 的 SDK 会显示“0 台设备”。双目 IR 若被公开，viewer 会分别
显示 `IR-L` 和 `IR-R`；若只显示 RGB/Depth，这是 Gemini 当前固件的公开能力，不是
COM 口缺失。深度分拣直接使用 SDK 的深度流即可。

传统的三个标定步骤在 Ubuntu 下分别是：

```bash
./1_calib_intrinsic.sh top       # Gemini RGB 内参（不要切分 RGB）
./2_calib_handeye.sh --role top --mode eye_to_hand
./3_calib_hsv.sh --role top       # Gemini RGB 颜色阈值
./4_run_sort.sh top               # 先 dry-run
```

旧 Windows 说明如下；Windows 端仍可使用 UVC 的 near/C100 流：

此前 `GeminiCamera` 只留了接口，插上之后三步：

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

## 七、颜色判定：深度当掩膜 + IR 剔高光

判颜色的逻辑收在一个模块里：`color_backend.py`。阈值仍然是板端那一套
`config.COLOR_RANGES_HSV`（唯一口径），变的是**投票前先在哪些像素上投**。

### 7.1 两个已经踩过的坑

| 现象 | 原因 | 后果 |
|---|---|---|
| 绿料 conf 只有 0.60，随机判失败 | YOLO 框天生比物体大，白台面进框后被白/黑区间吃票 | 真颜色票数被稀释 |
| 反光处判成白色 / 判错色 | 镜面反射在 HSV 里是「高 V + 低 S」 | 白色区间抢票 |

### 7.2 两种信息分别解决什么

* **深度当掩膜**（`depth_plateau_mask`）：框内取有效深度中位数当顶面高度，
  只保留 `|d - 中位| <= 6mm` 的最大连通块，再向内腐蚀 2px。
  背景、侧面、框外内容一次性排除，框大框小都不影响结果。
  深度无效（黑料 / 透明料 / 超距）时**自动退回不用深度**，既不报错也不判失败。
* **IR 剔高光**（`highlight_mask`）：IR 单色图里高光同样过亮，
  取 IR 的 99 分位做阈值（下限 200），把这块像素从掩膜里减掉，并**膨胀 2px**
  吃掉 IR 与 RGB 的像素错位。

### 7.3 一个重要的实测结论

**纯白镜面（V=255, S=0）本来就能挡住**——板端的「彩色门槛」只统计 S≥40 的像素，
白斑根本不参评。真正需要 IR 的是**带色反光**：实测高光像素 S 仍有 90、色相偏蓝，
它会正常参与投票并把蓝色投成赢家；这种 RGB 判据抓不到，只有 IR 能分。

所以两者的分工是：**RGB 管纯白高光，IR 管带色高光**。

### 7.4 多帧投票

`ColorVoter`：同一物料（中心点 25px 内）连续 8 帧的判定取多数，
偶发一两帧判错不会直接下发。`--no-vote` 可关。

### 7.5 怎么用

```bash
# 只验证判定逻辑（合成场景，不开相机），20 项断言
python color_backend.py --selftest

# 真机：深度/IR 由 Gemini 相机提供时不用额外参数
python pc_sort.py --source top --dry-run --hsv

# 离线回放：给同名深度/IR 文件即可（.npy 或 16bit .png，单位 mm）
python pc_sort.py --replay D:\frames --depth-dir D:\frames\depth --ir-dir D:\frames\ir --dry-run --hsv
```

`--hsv` 打印的是判色取证：

```
[颜色/top] SMT 色=green(0.87) 掩膜94% 深度[顶面 1200mm ±6mm，占框 94%] 高光[ir 5%] 票=green:100% white:0%
```

`掩膜94%` = 判定用了框内 94% 的像素；`深度[...]` / `高光[...]` 说明这一帧到底用了哪个信息。

### 7.6 开关（pc_config.py）

```python
USE_DEPTH_MASK = True        # 深度当掩膜
USE_IR_HIGHLIGHT = True      # IR 剔高光
COLOR_VOTE_FRAMES = 8        # 多帧投票窗口（1=关）
COLOR_VOTE_RADIUS_PX = 25.0  # 同一物料的中心点容差
```

## 八、和板端不一致的地方（有意为之）

| 项 | 板端 | PC |
|---|---|---|
| 取图 | ROS2 `/image` 话题 | `cv2.VideoCapture` |
| 推理 | BPU `.bin` | PyTorch `best.pt`（GPU） |
| 显示 | 网页预览 :8001 | `cv2.imshow` 窗口 |
| 多相机 | 不支持（单目） | near / top 各一套几何 |
| 颜色阈值 | 板载相机调好的 | 大概率要按 `--hsv` 重标 |
| 判色输入 | 框内全像素 | 深度顶面掩膜 − IR 高光 |

## 九、自测结果（2026-11-26）

```
python color_backend.py --selftest
color_backend 自测：20/20 通过

python pc_sort.py --selftest --frames 3
图片 3 张 / 检出 4 个 / 判出颜色 1 个 / 有编号 1 个
自测通过

# 带合成深度/IR 的离线回放（验证侧车通路）
[侧车] 深度目录=... IR目录=...
[颜色/near] SMT 色=green(0.01) 掩膜94% 深度[顶面 1200mm ±6mm，占框 94%] 高光[ir 0%]
[发送] 已下发 id=93 tetrahedron/green (-12,400) dry-run 帧=aa 55 09 03 f4 ff 90 01 05 0d
```

`--selftest` 里判出颜色少是**预期**：验证集是合成渲染图，颜色不在板端阈值内，
换真机按第五节重标即可。

## 十、抓取顺序 + 抓完校验（防「夹不起来的薄片」）

两件事都在 `pc_config.py` 里改，不用动代码。

### 10.1 先抓谁：`GRASP_PRIORITY`

```python
GRASP_PRIORITY = {
    "pentagonal_prism": 1,   # 五棱柱：最好抓，先清掉
    "cylinder": 2, "cone": 2, "cuboid": 2,   # 圆柱 / 圆锥 / 长方体
}
GRASP_DEFAULT_PRIORITY = 5     # 没列出的形状
GRASP_SKIP_SHAPES = []         # 例如 ["sphere"] 就完全不抓球
GRASP_ONE_PER_FRAME = True     # 一帧只下发一个（机械臂只有一套）
```

- 键是**业务形状名**（`config.SHAPE_ALIASES` 翻译后的英文名），不是模型里的
  拼音/缩写。对应关系：`wulengzhu→pentagonal_prism`、`yuanzhu→cylinder`、
  `yuanzhui→cone`、`changfangti→cuboid`、`zhengfangti→cube`、
  `simianti→tetrahedron`、`liulengzhu→hexagonal_prism`、`sanlengzhu→triangular_prism`、`qiu→sphere`。
- 排序规则：先按优先级数字，再按置信度高的优先。

### 10.2 抓完到底抓没抓住：`GRAB_VERIFY`

H7 回 `OK` 之后**重新拍帧比对**：同一位置还能检出同一类形状 = 没抓走。

```python
GRAB_VERIFY = True
GRAB_VERIFY_WAIT_S = 1.5      # 等夹爪让开视野
GRAB_VERIFY_FRAMES = 3        # 连拍几帧
GRAB_VERIFY_INTERVAL_S = 0.4
GRAB_VERIFY_RADIUS_MM = 30.0  # 原位 30mm 内还检出 = 没抓走
GRAB_VERIFY_MIN_SCORE = 0.35  # 校验用低门槛（宁可多判"还在"）
GRAB_VERIFY_HITS_TO_FAIL = 2  # 命中 2 帧才算失败（防单帧抖）
GRAB_ABANDON_ON_FAIL = True   # 失败 → 本次运行内永久放弃这块
GRAB_ABANDON_RADIUS_MM = 30.0 # 放弃标记作用半径
GRAB_MAX_ATTEMPTS = 1         # 同一物料最多下发几次
```

日志长这样：

```
[校验] 等 1.5s 后核对 cuboid (120,300) 是否已被抓走…
[校验] cuboid (120,300) 仍在原位 → 永久放弃这个物料（累计放弃 1）
[跳过] cuboid (121,299) 已放弃（该位置抓不起来）
[校验] pentagonal_prism (210,180) 画面里已经没有了 → 抓走成功
```

结束时会打印总计：

```
抓取结果：抓走 7 个 / 永久放弃 2 个（校验开启=True，放弃半径 30.0mm）
```

注意三点：

1. **放弃只作用于本次运行**（进程重启就清空）。整盘抓完要重来时直接重启程序。
2. `--dry-run` 下**不做校验**：机械臂没动，画面里目标当然还在，校验会把每块都拉黑。
3. 如果夹爪挡住视野导致误判，把 `GRAB_VERIFY_WAIT_S` 调大（等它撤出画面），
   或把 `GRAB_VERIFY_RADIUS_MM` 调小（只认原位附近）。

### 10.3 顺带：相机按名字找

`pc_config.CAMERAS["near"]["name"]` 现在写成列表
`["HJ USB 2.0 Camera", "USB Camera"]`，`cameras.py` 逐词匹配
（`USB`、`Camera` 两个词都出现即命中），所以驱动把名字改成
`HJ USB 2.0 Camera` 也依然能找到。插拔换了顺序不影响。

### 顺带修掉的一个真 bug

`Geometry.to_robot()` 原来写 `x, y = hand_eye.pixel_to_robot(u2, v2)`，
而 `pixel_to_robot` 返回 `(x, y, z)` 三个值 → 第一次下发前就抛
`ValueError: too many values to unpack (expected 2)`。
真机一跑必崩，自测路径因为 `annotate()` 里包了 try/except 所以看不出来。
