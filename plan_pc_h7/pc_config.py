# -*- coding: utf-8 -*-
"""PC 端（Windows）替代 RDK 的配置。

板端配置在 rdk/vision_sorter/config.py，这里的值会在启动时覆盖过去，
所以板端文件一个字节都不用改，PC 和 RDK 共用同一套算法代码。

改这个文件就够了，不用去碰 rdk/vision_sorter/config.py。
"""

import os

# ============================ 路径 ============================
GC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(GC_ROOT, "rdk", "vision_sorter")

# 内参（两个相机各一份；命名规则 <role>_camera_intrinsic.json 放在 GC 根）
INTRINSIC_NEAR = os.path.join(GC_ROOT, "camera_intrinsic.json")
INTRINSIC_TOP = os.path.join(GC_ROOT, "camera_intrinsic_top.json")

# 手眼（两个相机各一份；eye-in-hand 与 eye-to-hand 是两个不同矩阵，绝不能共用）
HAND_EYE_NEAR = os.path.join(GC_ROOT, "hand_eye_near.json")
HAND_EYE_TOP = os.path.join(GC_ROOT, "hand_eye_top.json")

# YOLO 权重：vla 数据集训练的 10 类形状模型
WEIGHTS = os.path.join(GC_ROOT, "runs", "v8s_vla_10cls", "weights", "best.pt")

# 抓帧/标注图落盘目录
SAVE_DIR = os.path.join(GC_ROOT, "_scan", "pc_runs")
LOG_DIR = os.path.join(GC_ROOT, "pc", "logs")

# ============================ 串口（H7）============================
# H7 插上后是 COMx，设备管理器里看；这里是默认值，命令行 --port 可覆盖。
SERIAL_PORT = "COM7"
SERIAL_BAUD = 115200          # USB CDC 下波特率无意义，但 pyserial 必须给一个
SERIAL_PORT_STABLE = ""       # 清掉板端的 /dev/ttyGC，免得 Windows 上乱找
SERIAL_PORT_CANDIDATES = []   # 同上

# ============================ 相机 ============================
# kind: uvc  → cv2.VideoCapture（C100 这类 UVC 相机）
#       gemini → 奥比中光 Gemini 系列深度相机（需要 pyorbbecsdk，见 pc/README.md）
# role: near 装在夹爪近端（eye-in-hand），top 装在顶上（eye-to-hand）
CAMERAS = {
    "near": {
        "enabled": True,
        "kind": "uvc",
        "index": 0,             # cv2.VideoCapture 的序号，插了两个相机要试 0/1
        "width": 640,
        "height": 480,
        "fps": 30,
        "intrinsic": INTRINSIC_NEAR,
        "hand_eye": HAND_EYE_NEAR,
        # eye-in-hand：相机跟着夹爪动，所以手眼矩阵只在"夹爪停住"的那个位姿下有效
        "eye_in_hand": True,
    },
    "top": {
        "enabled": False,       # 深度相机还没到位，先关掉
        "kind": "gemini",
        "serial": "",           # 留空 = 自动找第一个 Gemini
        "width": 640,
        "height": 480,
        "fps": 30,
        "intrinsic": INTRINSIC_TOP,
        "hand_eye": HAND_EYE_TOP,
        "eye_in_hand": False,
    },
}

DEFAULT_SOURCES = "near"      # 只跑近端；两个都跑用 --source near,top

# ============================ 识别 ============================
CONF_THRES = 0.60             # 下发门槛（预览会显示低于它的弱检出，但不发）
PREVIEW_CONF = 0.25           # 预览显示门槛
IOU_THRES = 0.45
IMGSZ = 640
DEVICE = 0                    # 0 = 第一块 GPU；"cpu" 强制 CPU

# 新 10 类模型只出形状，颜色靠 HSV 判；名字必须和 shape 表对得上
SHAPE_ONLY_MODEL = True

# ============================ 抓取点 ============================
GRASP_POINT_MODE = "centroid"  # centroid=颜色质心（默认，抗框偏）；rect=贴合框中心
GRASP_MASK_MARGIN = 0.12
GRASP_MIN_FILL = 0.25

# ============================ 颜色判定后端（depth/IR 增强）============================
# 实现见 color_backend.py；这里只是开关。
# 深度当掩膜：用 Gemini Max 的深度图切出物料顶面，背景不再稀释票数。
# 没有深度（普通 USB 相机 / 离线回放没给深度）时自动退回「框内投票」，不报错。
USE_DEPTH_MASK = True
# IR 剔高光：高光在 IR 里同样过亮，用 IR 高分位把这批像素从掩膜里去掉。
# 说明：纯白镜面（V=255,S=0）现有的彩色门槛已经能挡；这一项解决的是**带色反光**
# （实测 S 仍有 90、色相偏蓝），那类 RGB 判据完全抓不到。
USE_IR_HIGHLIGHT = True
# 多帧投票：同一物料连续若干帧取多数，压掉偶发误判（1=关）
COLOR_VOTE_FRAMES = 8
COLOR_VOTE_RADIUS_PX = 25.0

# ============================ 下发节流 ============================
SEND_MIN_INTERVAL_S = 1.0     # 两次下发的最小间隔
DEDUPE_MM = 25.0              # 与上一次下发位置相差小于它 = 同一个物料，不重复发
DEDUPE_TTL_S = 120.0          # 去重记录保留时长
REQUIRE_OK = True             # True: 等 H7 回 0x06/OK 才允许发下一个

# ============================ HSV 颜色阈值覆盖 ============================
# PC 相机的曝光/饱和度跟板端不一样，阈值大概率要重标。
# 只写要改的键，格式：{"green": [(35, 40, 40), (85, 255, 255)]}
# 板端原值见 rdk/vision_sorter/config.py 的 COLOR_RANGES_HSV。
COLOR_RANGES_OVERRIDE = {}