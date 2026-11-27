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
# calib_intrinsic.py writes camera_intrinsic_near.json. Keep the old file as a
# compatibility fallback for an existing installation until the new calibration
# is saved and the process is restarted.
_INTRINSIC_NEAR_NEW = os.path.join(GC_ROOT, "camera_intrinsic_near.json")
_INTRINSIC_NEAR_OLD = os.path.join(GC_ROOT, "camera_intrinsic.json")
INTRINSIC_NEAR = (_INTRINSIC_NEAR_NEW if os.path.isfile(_INTRINSIC_NEAR_NEW)
                  or not os.path.isfile(_INTRINSIC_NEAR_OLD)
                  else _INTRINSIC_NEAR_OLD)
INTRINSIC_TOP = os.path.join(GC_ROOT, "camera_intrinsic_top.json")

# 手眼（两个相机各一份；eye-in-hand 与 eye-to-hand 是两个不同矩阵，绝不能共用）
HAND_EYE_NEAR = os.path.join(GC_ROOT, "hand_eye_near.json")
HAND_EYE_TOP = os.path.join(GC_ROOT, "hand_eye_top.json")

# YOLO 权重：vla 数据集训练的模型（拼音 9 类，与数据集标签一一对应）
# 训练完会落在 GC\runs\v8s_9cls_pinyin_1126c\weights\best.pt；
# 没训练完/文件被挪走时，下面的 resolve_weights() 会自动退回 runs 里最新的 best.pt。
WEIGHTS = os.path.join(GC_ROOT, "runs", "v8s_9cls_pinyin_1126c", "weights", "best.pt")
# 上面那份不存在时，用 GC\runs 下最近的 best.pt（按修改时间），并打印警告
WEIGHTS_AUTO_FALLBACK = True
# 再兜底：11-26 归档的 10 类模型（类别名是缩写，靠 config 的别名表也能解析）
WEIGHTS_FALLBACK = os.path.join(GC_ROOT, "weights", "10cls_1126b", "gc_10cls_1126b.pt")


def _newest_run_weights():
    """在 GC\\runs\\*\\weights\\best.pt 里找修改时间最新的一个。"""
    best, best_t = None, 0.0
    runs = os.path.join(GC_ROOT, "runs")
    if not os.path.isdir(runs):
        return None
    for name in os.listdir(runs):
        p = os.path.join(runs, name, "weights", "best.pt")
        try:
            t = os.path.getmtime(p)
        except OSError:
            continue
        if t > best_t:
            best, best_t = p, t
    return best


def resolve_weights(path=None):
    """返回实际要加载的权重路径；找不到就抛 FileNotFoundError 并说明查过哪些地方。

    查找顺序：命令行/配置指定的路径 → 归档的已知好模型 → runs 里最新的 best.pt。
    归档模型排在“最新”之前，是因为 runs 里可能有训练到一半被中断的目录，
    按修改时间挑会挑到半成品。
    """
    tried = []
    cand = path or WEIGHTS
    if cand:
        tried.append(cand)
        if os.path.isfile(cand):
            return cand
    if WEIGHTS_FALLBACK and os.path.isfile(WEIGHTS_FALLBACK):
        print("[权重] %s 不存在，改用归档模型：%s" % (cand, WEIGHTS_FALLBACK))
        return WEIGHTS_FALLBACK
    tried.append(WEIGHTS_FALLBACK or "")
    if WEIGHTS_AUTO_FALLBACK:
        tried.append(os.path.join(GC_ROOT, "runs", "*", "weights", "best.pt"))
        newest = _newest_run_weights()
        if newest:
            print("[权重] 改用 runs 里最新的：%s（注意：可能是训练中断的半成品）" % newest)
            return newest
    raise FileNotFoundError("找不到权重，查过：%s" % " | ".join(t for t in tried if t))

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
        # 优先按名字找（cameras.py 读 DirectShow 设备名），名字找不到才用下面的 index。
        # 本机 2026-11-28 实测顺序：0=HJ USB 2.0 Camera(C100) 1=ASUS FHD webcam(笔记本) 2=ToDesk Camera(虚拟)
        # 插拔顺序一变 index 就会变，所以别依赖 index。
        # 按名字找相机（比 index 稳）：不同驱动下同一台相机可能叫
        # "USB Camera" 或 "HJ USB 2.0 Camera"，两个名字都列上（逐词匹配都能命中）
        "name": ["HJ USB 2.0 Camera", "USB Camera"],
        "index": 0,             # 兜底序号（名字匹配失败时用）
        "width": 640,
        "height": 480,
        "fps": 30,
        "intrinsic": INTRINSIC_NEAR,
        "hand_eye": HAND_EYE_NEAR,
        # eye-in-hand：相机跟着夹爪动，所以手眼矩阵只在"夹爪停住"的那个位姿下有效
        "eye_in_hand": True,
    },
    "top": {
        "enabled": True,        # Gemini Max 已通过 Orbbec SDK 接入；默认仍只跑 near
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

# ======================== 抓取策略：先抓谁 ========================
# 数字小的先抓。用户定的顺序：1 五棱柱 → 2 圆柱/圆锥/长方体
# 键用业务形状名（config.SHAPE_ALIASES 翻译后的英文名）
GRASP_PRIORITY = {
    "pentagonal_prism": 1,    # 五棱柱：最好抓，先清掉
    "cylinder": 2,            # 圆柱
    "cone": 2,                # 圆锥
    "cuboid": 2,              # 长方体
}
GRASP_DEFAULT_PRIORITY = 5    # 表里没写的形状用这个
GRASP_SKIP_SHAPES = []        # 不想抓的形状，例如 ["sphere"]
GRASP_ONE_PER_FRAME = True    # 一帧只下发一个（按优先级挑最好的那个）

# ==================== 抓取后校验 + 永久放弃 ====================
# 流程：H7 回 OK → 等机械臂让开 → 重新拍几帧 → 同一位置还能检出同类
#      = 没抓走 → 把这块永久拉黑（本次运行内不再下发），接着抓下一个。
# 主要治「薄片被识别成长方体」这种夹不起来的物料。
GRAB_VERIFY = True
GRAB_VERIFY_WAIT_S = 1.5      # 收到 OK 后等多久再拍（等夹爪离开视野）
GRAB_VERIFY_FRAMES = 3        # 连拍几帧判断
GRAB_VERIFY_INTERVAL_S = 0.4  # 帧间隔
GRAB_VERIFY_RADIUS_MM = 30.0  # 原位置这么大范围内还检出同类 = 没抓走
GRAB_VERIFY_MIN_SCORE = 0.35  # 校验用置信度（比下发门槛低，宁可多判"还在"）
GRAB_VERIFY_HITS_TO_FAIL = 2  # 几帧命中才算失败（防单帧误判）
GRAB_MAX_ATTEMPTS = 1         # 同一物料最多下发几次，超了也放弃
GRAB_ABANDON_ON_FAIL = True   # 判定失败后永久放弃
GRAB_ABANDON_RADIUS_MM = 30.0 # 放弃标记的作用半径（物料被挪动也没关系）

# ============================ HSV 颜色阈值覆盖 ============================
# PC 相机的曝光/饱和度跟板端不一样，阈值大概率要重标。
# 只写要改的键，格式：{"green": [(35, 40, 40), (85, 255, 255)]}
# 板端原值见 rdk/vision_sorter/config.py 的 COLOR_RANGES_HSV。
COLOR_RANGES_OVERRIDE = {}
