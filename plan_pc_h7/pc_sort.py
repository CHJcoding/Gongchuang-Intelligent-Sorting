#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PC 端分拣主程序：用电脑代替 RDK X5。

链路：USB 相机 → YOLO(10 类形状) → 判颜色（HSV + 深度掩膜 + IR 剔高光）
                  → OpenCV 贴合框求抓取点 → 串口下发
      → 去畸变 → 手眼矩阵换到龙门架坐标 → 串口 10 字节帧发给 H7 → 等 OK

跟板端的区别只有输入输出两端：
  * 输入：板端订阅 ROS2 `/image`，这里直接 `cv2.VideoCapture`
  * 识别：板端跑 BPU 的 `.bin`，这里跑 PyTorch 的 `best.pt`（GPU）
算法部分（config / comm / camera_model / hand_eye / grasp_refine /
color_classifier）全是同一份代码，直接 import 板端模块，不复制。

用法见 pc/README.md，最常用的三条：

    python pc/pc_sort.py --selftest              # 不开相机/不开串口，用验证集图片自测
    python pc/pc_sort.py --list-serial           # 列出电脑上的串口（找 H7）
    python pc/pc_sort.py --source near --dry-run  # 真相机 + 只打印不发串口
"""

import argparse
import glob
import math
import os
import sys
import threading
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GC_ROOT, "rdk", "vision_sorter"))

import cv2  # noqa: E402

import pc_config as PC  # noqa: E402
import config as C  # noqa: E402
import camera_model  # noqa: E402
import color_classifier  # noqa: E402
import comm  # noqa: E402
import grasp_refine  # noqa: E402
import hand_eye  # noqa: E402
import color_backend  # noqa: E402


def setup_console():
    """Windows 控制台默认 GBK，中文会花；这里切成 UTF-8（只影响本进程输出）。"""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ============================== 配置落地 ==============================
def apply_config(dry_run=False, conf=None, iou=None, port=None, verbose=True):
    """把 pc_config 的值覆盖到板端 config 上（板端文件本身不改）。"""
    C.YOLO_CONF_THRES = float(conf if conf is not None else PC.CONF_THRES)
    if iou is not None:
        C.IOU_THRES = float(iou)
    C.GRASP_POINT_MODE = PC.GRASP_POINT_MODE
    C.GRASP_MASK_MARGIN = PC.GRASP_MASK_MARGIN
    C.GRASP_MIN_FILL = PC.GRASP_MIN_FILL

    # 串口：Windows 上没有 /dev/serial，必须走显式的 COMx
    C.SERIAL_PORT = (port or PC.SERIAL_PORT or "").strip()
    C.SERIAL_BAUD = int(PC.SERIAL_BAUD)
    C.SERIAL_PORT_STABLE = ""          # 板端的 /dev/ttyGC 在 Windows 上不存在，清掉
    C.SERIAL_PORT_CANDIDATES = []
    C.SERIAL_SIM = bool(dry_run)       # 板端的"只打印不发"开关，正好复用

    for name, rng in (PC.COLOR_RANGES_OVERRIDE or {}).items():
        if name in C.COLOR_RANGES_HSV:
            C.COLOR_RANGES_HSV[name] = rng
            if verbose:
                print("[颜色] %s 阈值被 pc_config 覆盖" % name)
        elif verbose:
            print("[颜色] 警告：COLOR_RANGES_OVERRIDE 里的 %s 不是已知颜色名，已忽略" % name)

    # 颜色判定后端：深度当掩膜 + IR 剔高光（实现见 color_backend.py）
    C.USE_DEPTH_MASK = bool(getattr(PC, "USE_DEPTH_MASK", True))
    C.USE_IR_HIGHLIGHT = bool(getattr(PC, "USE_IR_HIGHLIGHT", True))
    if _JUDGE is not None:
        _JUDGE.reload(C)


# ============================== 颜色判定 ==============================
# 为什么不再直接调 color_classifier.classify_color：
#   1) 它只看 YOLO 框内像素，框天生比物体大，背景会把票数稀释掉；
#   2) 镜面高光在 HSV 里是「低饱和 + 高亮度」，会被算成白色或拉低饱和度。
# color_backend 先用深度切出顶面、再用 IR 剔掉高光，最后仍按同一套 HSV 阈值投票，
# 所以阈值（config.COLOR_RANGES_HSV）依旧是唯一口径，判色结果与板端可比。
_JUDGE = None
_VOTER = None


def get_judge():
    global _JUDGE
    if _JUDGE is None:
        _JUDGE = color_backend.ColorJudge(C)
    return _JUDGE


def get_voter():
    global _VOTER
    if _VOTER is None:
        win = max(1, int(getattr(PC, "COLOR_VOTE_FRAMES", 8)))
        _VOTER = color_backend.ColorVoter(
            window=win, radius_px=getattr(PC, "COLOR_VOTE_RADIUS_PX", 25.0),
            min_votes=max(2, win // 2))
    return _VOTER


def judge_color(frame, bbox, depth=None, ir=None, want_diag=False):
    """判一个目标的颜色。返回 (color, conf, 取证行)。

    depth / ir 传 None 时会自动退回纯 HSV——没有深度相机也能跑。
    """
    j = get_judge()
    r = j.judge(frame, bbox, depth=depth, ir=ir)
    txt = j.diag(frame, bbox, depth, ir) if want_diag else ""
    return r["color"], r["conf"], txt


class Sidecar(object):
    """离线回放用：按图片文件名去同名的深度/IR 文件（.npy 或 16bit .png）。"""

    def __init__(self, depth_dir, ir_dir):
        self.depth_dir = depth_dir
        self.ir_dir = ir_dir
        self.cache = {}

    def active(self):
        return bool(self.depth_dir or self.ir_dir)

    def _load_one(self, d, stem):
        if not d:
            return None
        for ext in (".npy", ".png", ".PNG", ".tif", ".tiff"):
            p = os.path.join(d, stem + ext)
            if os.path.exists(p):
                if ext == ".npy":
                    import numpy as np
                    return np.load(p)
                img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                return img
        return None

    def load(self, path):
        if not path:
            return None, None
        if path in self.cache:
            return self.cache[path]
        stem = os.path.splitext(os.path.basename(path))[0]
        got = (self._load_one(self.depth_dir, stem), self._load_one(self.ir_dir, stem))
        self.cache[path] = got
        return got


# ============================== 取图源 ==============================
class FrameSource(object):
    """所有取图源的接口：open() / read() -> (ok, bgr) / close() / note()"""

    def open(self):
        raise NotImplementedError

    def read(self):
        raise NotImplementedError

    def close(self):
        pass

    def note(self):
        return self.__class__.__name__


class UvcCamera(FrameSource):
    """普通 UVC 相机（C100 这类）。Windows 上必须用 CAP_DSHOW，否则打开要好几秒。"""

    def __init__(self, index=0, width=640, height=480, fps=30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.cap = None

    def open(self):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        last = ""
        for be in backends:
            cap = cv2.VideoCapture(self.index, be)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 只留最新帧，别让延迟越积越大
                self.cap = cap
                for _ in range(5):                    # 丢掉刚打开的几帧（常见全黑）
                    cap.read()
                return True
            last = "backend=%s 打不开 index=%d" % (be, self.index)
            if cap is not None:
                cap.release()
        raise RuntimeError("相机打不开：%s。检查是否被别的程序占用/换 --camera-index 试试"
                           % last)

    def read(self):
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def note(self):
        return "UVC index=%d %dx%d@%d" % (self.index, self.width, self.height, self.fps)


class DirFrames(FrameSource):
    """用一堆图片冒充相机（自测用）。"""

    def __init__(self, paths, loop=False, fps=10):
        self.paths = list(paths)
        self.loop = loop
        self.period = 1.0 / max(1, fps)
        self.i = 0
        self.last = 0.0

    def open(self):
        if not self.paths:
            raise RuntimeError("没有可用的图片")
        return True

    def read(self):
        # 限速，免得自测时把一个 100 张的目录瞬间跑完
        gap = self.period - (time.time() - self.last)
        if gap > 0:
            time.sleep(gap)
        if self.i >= len(self.paths):
            if not self.loop:
                return False, None
            self.i = 0
        self.cur_path = self.paths[self.i]
        img = cv2.imread(self.cur_path)
        self.i += 1
        self.last = time.time()
        if img is None:
            return False, None
        return True, img

    def note(self):
        return "图片目录 %d 张" % len(self.paths)


class GeminiCamera(FrameSource):
    """奥比中光 Gemini 系列（顶部深度相机）。

    现在没插，所以这里只把接口留好：拿到 SDK 后实现 open()/read() 即可，
    其余流程（检测、抓取点、手眼、下发）一行都不用改。

    接入步骤见 pc/README.md「深度相机」一节。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.pipeline = None
        self.align = None
        self.side = (None, None)

    def open(self):
        try:
            from pyorbbecsdk import (AlignFilter, Config, Context, OBFormat,
                                     OBFrameAggregateOutputMode, OBSensorType,
                                     OBStreamType, Pipeline)
        except Exception as e:
            raise RuntimeError(
                "深度相机没准备好：%s\n"
                "  需要 1) 装 Orbbec SDK v2 的 Python 绑定（pip install pyorbbecsdk）\n"
                "       2) 插上 Gemini，确认 `python -c \"import pyorbbecsdk\"` 能过\n"
                "  Ubuntu 用已有 Orbbec SDK；Windows 用 pip install pyorbbecsdk2\n"
                "  详见 README.md「深度相机」一节" % e)
        if Context().query_devices().get_count() == 0:
            raise RuntimeError("Orbbec SDK 没有发现 Gemini。VMware 中请在 VM > Removable Devices 把 USB 相机连接到 Ubuntu。")
        self.pipeline = Pipeline()
        config = Config()
        try:
            colors = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            color = colors.get_video_stream_profile(0, 0, OBFormat.RGB, 0)
            depths = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            config.enable_stream(color)
            config.enable_stream(depths.get_default_video_stream_profile())
            config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            self.align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
            self.pipeline.start(config)
        except Exception:
            self.pipeline = None
            raise
        print("[Gemini] 已打开 RGB + Depth，使用 SDK 出厂标定进行 Depth-to-Color 对齐")

    def read(self):
        if self.pipeline is None:
            return False, None
        frames = self.pipeline.wait_for_frames(1000)
        if not frames:
            return False, None
        frames = self.align.process(frames) if self.align is not None else frames
        color = frames.get_color_frame() if frames else None
        depth = frames.get_depth_frame() if frames else None
        if not color or not depth:
            return False, None
        try:
            rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(color.get_height(), color.get_width(), 3)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            raw = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(depth.get_height(), depth.get_width())
            depth_mm = raw.astype(np.float32) * float(depth.get_depth_scale())
            if depth_mm.shape != bgr.shape[:2]:
                depth_mm = cv2.resize(depth_mm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.side = (depth_mm, None)
            return True, bgr
        except Exception as e:
            print("[Gemini] 帧转换失败：%s" % e)
            return False, None

    def read_side(self):
        """返回 (depth_mm, ir) —— 给 color_backend 用。

        契约（实现 SDK 时按这个返回，别的地方不用改）：
            depth_mm : float32/uint16，与 RGB **对齐**，单位 mm，0 或 <=0 表示无效
            ir       : 单色 uint8/uint16，与 RGB 大致对齐即可（模块内部会膨胀容错）
        返回 (None, None) = 这一帧没有深度/IR，判色自动退回纯 HSV。
        """
        return self.side

    def close(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None

    def note(self):
        return "Gemini RGB + SDK 对齐深度"


def make_source(role, cfg, args):
    kind = (cfg.get("kind") or "uvc").lower()
    if args.replay:
        paths = collect_images(args.replay)
        return DirFrames(paths, loop=True, fps=args.replay_fps)
    if kind == "gemini":
        return GeminiCamera(cfg)
    return UvcCamera(cfg.get("index", 0), cfg.get("width", 640),
                     cfg.get("height", 480), cfg.get("fps", 30))


def collect_images(target):
    """--replay 支持：目录 / 单个文件 / 通配符。"""
    if os.path.isdir(target):
        out = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            out += glob.glob(os.path.join(target, ext))
        return sorted(out)
    if any(ch in target for ch in "*?["):
        return sorted(glob.glob(target))
    return [target] if os.path.isfile(target) else []


def shape_of(class_name):
    """YOLO 类别名 → (业务形状名, 类别名里自带的颜色或 None)。

    新模型的类别只有形状（LLZ / SMT ...），颜色一律由 HSV 判色给出；
    这里转成 config.SHAPE_IDS 里的业务名（hexagonal_prism / tetrahedron ...），
    否则 comm.material_id 查不到形状号。
    """
    return C.parse_yolo_class(class_name)


# ============================== 识别 ==============================
class Detector(object):
    def __init__(self, weights, conf, iou, imgsz, device):
        from ultralytics import YOLO
        if not os.path.isfile(weights):
            raise RuntimeError("权重不存在：%s" % weights)
        self.model = YOLO(weights)
        self.names = dict(self.model.names)
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.calls = 0
        self.ms = 0.0

    def detect(self, bgr, conf=None):
        t0 = time.time()
        r = self.model.predict(bgr, conf=(self.conf if conf is None else conf),
                               iou=self.iou, imgsz=self.imgsz, device=self.device,
                               verbose=False, max_det=30)[0]
        self.calls += 1
        self.ms = (time.time() - t0) * 1000.0
        out = []
        if r.boxes is None:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), sc, ci in zip(xyxy, scores, clss):
            out.append({
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "score": float(sc),
                "cls_id": int(ci),
                "name": str(self.names.get(int(ci), ci)),
            })
        return out

    def note(self):
        return "%s（%d 类）" % (os.path.basename(getattr(self.model, "ckpt_path", "?")),
                                len(self.names))


# ============================== 坐标换算 ==============================
# camera_model / hand_eye 是"模块级单例"（板端只有一个相机，够用）。
# PC 上要跑两个相机，所以切相机时重载一次，并用锁保证不会交错。
_GEOM_LOCK = threading.RLock()
_GEOM_ACTIVE = [None]      # 当前激活的 Geometry（list 是为了能在闭包里赋值）


class Geometry(object):
    """一个相机对应一套几何：内参（去畸变）+ 手眼（像素→龙门架 mm）。"""

    def __init__(self, role, cfg):
        self.role = role
        self.intrinsic = cfg.get("intrinsic") or ""
        self.hand_eye = cfg.get("hand_eye") or ""
        self.undist_active = False
        self.calibrated = False
        self._warned = False

    def activate(self):
        with _GEOM_LOCK:
            if _GEOM_ACTIVE[0] is self:
                return
            os.environ["GC_CAMERA_INTRINSIC_JSON"] = self.intrinsic
            os.environ["GC_HAND_EYE_JSON"] = self.hand_eye
            try:
                camera_model.reload()
            except Exception as e:
                print("[几何/%s] 内参加载失败：%s" % (self.role, e))
            try:
                hand_eye.reload()
            except Exception as e:
                print("[几何/%s] 手眼加载失败：%s" % (self.role, e))
            self.undist_active = bool(camera_model.is_active())
            # 关键：只认"我指定的那个文件"。hand_eye 内部会按一堆候选路径找，
            # 找不到就退到 GC 根目录下的旧 hand_eye.json（那是板端 4 锚点的矩阵，
            # 拿到 PC 上就是错的），所以这里必须核对来源。
            want = os.path.normcase(os.path.abspath(self.hand_eye)) if self.hand_eye else ""
            got = os.path.normcase(os.path.abspath(hand_eye.SOURCE)) \
                if getattr(hand_eye, "SOURCE", None) else ""
            self.calibrated = bool(hand_eye.is_calibrated()) and bool(want) and (got == want)
            _GEOM_ACTIVE[0] = self
            if hand_eye.is_calibrated() and not self.calibrated:
                print("[几何/%s] 警告：手眼文件不是我指定的 %s，而是 %s —— 按未标定处理"
                      % (self.role, os.path.basename(self.hand_eye),
                         os.path.basename(hand_eye.SOURCE)))
            print("[几何/%s] 去畸变=%s(%s) 手眼=%s"
                  % (self.role, "开" if self.undist_active else "关",
                     os.path.basename(getattr(camera_model, "SOURCE", "") or "无"),
                     os.path.basename(got) if self.calibrated else "未标定(占位矩阵)"))

    def to_robot(self, u, v):
        """像素 → 龙门架 mm。返回 (x, y, u_undist, v_undist)。"""
        self.activate()
        with _GEOM_LOCK:
            if self.undist_active:
                u2, v2 = camera_model.undistort_point(u, v)
            else:
                u2, v2 = float(u), float(v)
                if not self._warned:
                    self._warned = True
                    print("[几何/%s] 警告：没有内参，坐标按未去畸变处理（边缘会偏几 mm）"
                          % self.role)
            # hand_eye.pixel_to_robot 返回 (x, y, z) 三个值——这里只用前两个，
            # 早期写成 `x, y = ...` 会在第一次下发前抛 ValueError（真机必踩）。
            xyz = hand_eye.pixel_to_robot(u2, v2)
            x, y = float(xyz[0]), float(xyz[1])
        return float(x), float(y), float(u2), float(v2)

    def note(self):
        return "去畸变=%s 手眼=%s" % ("开" if self.undist_active else "关",
                                     "已标定" if self.calibrated else "未标定")


# ============================== 串口下发 ==============================
class Sender(object):
    """包装板端 comm.Comm：节流、去重、等 OK。"""

    def __init__(self, dry_run=False, allow_uncalibrated=False, verbose=True):
        self.dry = bool(dry_run)
        self.allow_uncalibrated = bool(allow_uncalibrated)
        self.comm = comm.Comm()
        self.sent = []            # [(mid, x, y, t)]
        self.n_sent = 0
        self.n_ok = 0
        self.n_skip = 0
        self.n_err = 0
        self.last_t = 0.0
        self.waiting_since = None
        self.verbose = verbose
        self.last_hex = ""
        self.last_mid = None
        self.last_msg = ""
        self.pending = None       # 已下发但还没等到 OK 的那个物料
        self.pending_ok = None    # poll() 收到 OK 时把 pending 搬到这里，等主循环做校验
        self.pending_err = None   # 同上，收到 ERR 的

    # ---------- 连接 ----------
    def open(self):
        if self.dry:
            self.last_msg = "dry-run（不发串口）"
            return
        try:
            self.comm.open()
            self.last_msg = "串口已打开 %s" % (self.comm.port,)
        except Exception as e:
            self.last_msg = "串口打开失败：%s" % (e,)
            print("[串口] 打开失败：%s" % (e,))
            print("[串口] 可以先 --list-serial 看端口，或用 --dry-run 只跑视觉")

    def close(self):
        try:
            self.comm.close()
        except Exception:
            pass

    @property
    def open_ok(self):
        return self.dry or self.comm.is_open()

    # ---------- 收 OK ----------
    def poll(self):
        if not self.comm.is_open():
            return
        try:
            if self.comm.poll_done():
                self.n_ok += 1
                self.waiting_since = None
                self.pending_ok, self.pending = self.pending, None
                if self.verbose:
                    print("[H7] 收到完成信号 OK（累计 %d）" % self.n_ok)
            if self.comm.poll_err():
                self.n_err += 1
                self.waiting_since = None
                self.pending_err, self.pending = self.pending, None
                if self.verbose:
                    print("[H7] 收到 ERR（坐标超限/被拒），累计 %d" % self.n_err)
            # 顺便把坐标帧读掉，保持接收缓冲干净（H7 在 8Hz 广播 POS ...）
            self.comm.poll_position_f()
        except Exception as e:
            print("[串口] 接收异常：%s" % (e,))

    # ---------- 去重 / 节流 ----------
    def _brand_new(self, mid, x, y):
        now = time.time()
        self.sent = [s for s in self.sent if now - s[3] <= PC.DEDUPE_TTL_S]
        for m, sx, sy, _t in self.sent:
            if m == mid and abs(sx - x) <= PC.DEDUPE_MM and abs(sy - y) <= PC.DEDUPE_MM:
                return False
        return True

    def ready(self):
        if self.waiting_since is not None and PC.REQUIRE_OK:
            return False
        return (time.time() - self.last_t) >= PC.SEND_MIN_INTERVAL_S

    # ---------- 下发 ----------
    def send(self, shape, color, x, y, geom, role=None):
        mid, sid, cid = comm.material_id(shape, color)
        if mid is None:
            self.n_skip += 1
            self.last_msg = "跳过：形状/颜色没有编号 (%s,%s)" % (shape, color)
            return False
        if not geom.calibrated and not self.allow_uncalibrated:
            self.n_skip += 1
            self.last_msg = "拦住：手眼未标定（%s），坐标不可信" % geom.role
            return False
        if not self._brand_new(mid, x, y):
            self.n_skip += 1
            self.last_msg = "跳过：%.0fs 内同一位置发过（id=%d）" % (PC.DEDUPE_TTL_S, mid)
            return False
        if not self.ready():
            self.n_skip += 1
            self.last_msg = "等待：上一个还在抓（等 OK）" if self.waiting_since else "节流中"
            return False

        frame = comm.build_frame(shape, color, x, y)
        self.last_hex = " ".join("%02x" % b for b in frame)
        self.last_mid = mid

        if self.dry:
            ok = True
        else:
            ok = self.comm.send_grab(shape, color, x, y)
            if not ok:
                self.last_msg = "串口写失败（掉线？）"
                return False

        self.n_sent += 1
        self.last_t = time.time()
        self.waiting_since = time.time() if PC.REQUIRE_OK else None
        self.sent.append((mid, x, y, self.last_t))
        self.pending = {"shape": shape, "color": color, "x": x, "y": y,
                        "mid": mid, "role": role, "t": self.last_t}
        self.last_msg = "已下发 id=%d %s/%s (%d,%d) %s" % (mid, shape, color,
                                                          int(round(x)), int(round(y)),
                                                          "dry-run" if self.dry else "")
        if self.verbose:
            print("[发送] " + self.last_msg + "  帧=" + self.last_hex)
        return True


# ============================== 抓取策略 ==============================
def grasp_priority(shape):
    """数字小的先抓；不想抓的形状返回 None（GRASP_SKIP_SHAPES 里写）。"""
    if shape in (PC.GRASP_SKIP_SHAPES or []):
        return None
    return (PC.GRASP_PRIORITY or {}).get(shape, PC.GRASP_DEFAULT_PRIORITY)


class GrabTracker(object):
    """记「这个物料试过几次」「这个物料已经放弃了」。

    永久放弃的判定依据是位置（mm）：物料没被抓走，位置基本不变；
    即使被碰歪几十毫米，GRAB_ABANDON_RADIUS_MM 也能兜住。
    """

    def __init__(self):
        self.attempts = []      # [(shape, x, y, t)]
        self.abandoned = []     # [(shape, x, y, t, reason)]
        self.n_abandon = 0
        self.n_ok = 0

    @staticmethod
    def _near(a, b, r):
        return abs(a[0] - b[0]) <= r and abs(a[1] - b[1]) <= r

    def _key(self, shape, x, y):
        return (shape, float(x), float(y))

    def is_abandoned(self, shape, x, y):
        r = float(PC.GRAB_ABANDON_RADIUS_MM)
        for s, ax, ay, _t, _why in self.abandoned:
            if s == shape and self._near((ax, ay), (x, y), r):
                return True
        return False

    def n_tries(self, shape, x, y):
        r = float(PC.DEDUPE_MM)
        return sum(1 for s, ax, ay, _t in self.attempts
                   if s == shape and self._near((ax, ay), (x, y), r))

    def blocked(self, shape, x, y):
        """返回 (是否拦下, 原因)。"""
        if self.is_abandoned(shape, x, y):
            return True, "已放弃（该位置抓不起来）"
        if self.n_tries(shape, x, y) >= int(PC.GRAB_MAX_ATTEMPTS):
            return True, "已试 %d 次，放弃" % int(PC.GRAB_MAX_ATTEMPTS)
        return False, ""

    def note_sent(self, shape, x, y):
        self.attempts.append((shape, float(x), float(y), time.time()))

    def note_ok(self, shape, x, y):
        self.n_ok += 1
        print("[校验] %s (%.0f,%.0f) 画面里已经没有了 → 抓走成功" % (shape, x, y))

    def note_fail(self, obj, reason="抓取后仍在原位"):
        self.abandoned.append((obj["shape"], float(obj["x"]), float(obj["y"]),
                               time.time(), reason))
        self.n_abandon += 1
        print("[校验] %s (%.0f,%.0f) 仍在原位 → 永久放弃这个物料（累计放弃 %d）"
              % (obj["shape"], obj["x"], obj["y"], self.n_abandon))


# ============================== 画图 ==============================
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
CYAN = (255, 255, 0)


def draw_box(img, tight_bbox, angle, color=GREEN, thick=2):
    """按贴合框的角度画旋转矩形（不是轴对齐框）。"""
    x1, y1, x2, y2 = [float(v) for v in tight_bbox]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    rect = ((cx, cy), (w, h), float(angle))
    pts = cv2.boxPoints(rect).astype(np.int32)
    cv2.polylines(img, [pts], True, color, thick, cv2.LINE_AA)
    return img


def annotate(frame, dets, role, geom, det_ms, sender, show_low=True,
             depth=None, ir=None):
    out = frame.copy()
    shown = 0
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(out.shape[1] - 1, x2)
        y2 = min(out.shape[0] - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color, cc, _dtxt = judge_color(frame, d["bbox"], depth, ir)
        res = grasp_refine.refine(frame, d["bbox"], color or "")
        # refine 失败时会退化成"框中心"，tight_bbox/angle 是 None
        tight = res.get("tight_bbox") or d["bbox"]
        ang = res.get("angle") or 0.0
        weak = d["score"] < C.YOLO_CONF_THRES
        if weak and not show_low:
            continue
        shown += 1

        # 原始 YOLO 框（黄）、贴合框（绿/红）
        cv2.rectangle(out, (x1, y1), (x2, y2), YELLOW if not weak else (120, 120, 120), 1)
        draw_box(out, tight, ang, RED if weak else GREEN, 1 if weak else 2)

        # 抓取点
        px, py = res["point"]
        cv2.drawMarker(out, (int(round(px)), int(round(py))), CYAN,
                       cv2.MARKER_CROSS, 14, 2)
        if res.get("center"):
            cv2.circle(out, (int(res["center"][0]), int(res["center"][1])), 3, CYAN, -1)

        # 坐标
        try:
            rx, ry, ux, uy = geom.to_robot(px, py)
            cvtxt = "(%d,%d)mm" % (int(round(rx)), int(round(ry)))
        except Exception:
            rx = ry = None
            cvtxt = "(坐标失败)"
        shape, _cls_color = shape_of(d["name"])
        mid, sid, cid = (comm.material_id(shape, color)
                         if (color and shape) else (None, None, None))
        label = "%s%s id=%s" % (d["name"], "" if color else "?",
                                "-" if mid is None else mid)
        cv2.putText(out, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, GREEN if not weak else (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(out, "%s c=%s(%.2f) %s" % (cvtxt, color or "-", cc, res["method"]),
                    (x1, min(out.shape[0] - 4, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, CYAN, 1, cv2.LINE_AA)

    # 抬头状态行
    head = ("%s | %d 目标 | %.0fms | 串口:%s | 发%d OK%d 跳%d"
            % (role, shown, det_ms,
               "dry" if sender.dry else ("开" if sender.comm.is_open() else "断"),
               sender.n_sent, sender.n_ok, sender.n_skip))
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, head, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
    cv2.putText(out, sender.last_msg[:70], (4, out.shape[0] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, YELLOW, 1, cv2.LINE_AA)
    return out, shown


# ============================== 自测 ==============================
def selftest(args):
    """不开相机、不开串口：用验证集图片跑完整链路，打印会下发的字节。"""
    print("=" * 68)
    print("自测模式：图片冒充相机、串口 dry-run")
    apply_config(dry_run=True, conf=args.conf, iou=args.iou, verbose=True)

    weights = PC.resolve_weights(args.weights)
    print("[识别] 权重 %s" % weights)
    det = Detector(weights, C.YOLO_CONF_THRES, PC.IOU_THRES, args.imgsz, args.device)
    print("[识别] %d 类：%s" % (len(det.names), ",".join(
        det.names[k] for k in sorted(det.names))))

    role = "near"
    cfg = dict(PC.CAMERAS[role])
    geom = Geometry(role, cfg)
    geom.activate()
    print("[几何] %s" % geom.note())

    root = args.replay or os.path.join(os.path.dirname(GC_ROOT), "vla", "data", "images", "val")
    paths = collect_images(root)
    print("[取图] %s（%d 张）" % (root, len(paths)))
    if not paths:
        print("自测失败：找不到图片，用 --replay 指定目录")
        return 2
    paths = paths[:args.frames]

    sender = Sender(dry_run=True, allow_uncalibrated=True, verbose=False)
    sender.open()

    n_img = n_det = n_color = n_id = 0
    sample_hex = ""
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        n_img += 1
        dets = det.detect(img)
        n_det += len(dets)
        for d in dets:
            color, cc, dtxt = judge_color(img, d["bbox"], want_diag=args.hsv)
            if args.hsv:
                print("    判色 %s" % (dtxt,))
            if color:
                n_color += 1
            res = grasp_refine.refine(img, d["bbox"], color or "")
            shape, _cls_color = shape_of(d["name"])
            mid, sid, cid = (comm.material_id(shape, color)
                             if (color and shape) else (None, None, None))
            if mid is not None:
                n_id += 1
                if not sample_hex:
                    fr = comm.build_frame(shape, color, 100, 200)
                    sample_hex = " ".join("%02x" % b for b in fr)
                    print("  示例：%s/%s → id=%d 帧=%s" % (d["name"], color, mid, sample_hex))
            print("  %s：%s 颜色=%s(%.2f) 框=%s 抓取点=(%.1f,%.1f) 贴合=%s"
                  % (os.path.basename(p), d["name"], color, cc,
                     tuple(int(round(v)) for v in d["bbox"]),
                     res["point"][0], res["point"][1], res["mode"]))
        if n_img == 1:
            out, _ = annotate(img, dets, role, geom, det.ms, sender)
            os.makedirs(PC.SAVE_DIR, exist_ok=True)
            dst = os.path.join(PC.SAVE_DIR, "selftest.jpg")
            cv2.imwrite(dst, out)
            print("[输出] 标注图 %s" % dst)

    print("-" * 68)
    print("图片 %d 张 / 检出 %d 个 / 判出颜色 %d 个 / 有编号 %d 个" %
          (n_img, n_det, n_color, n_id))
    ok = (n_img > 0 and n_det > 0)
    if ok and n_id == 0:
        print("⚠ 链路（取图→识别→几何）已跑通，但一个颜色都没判出来：")
        print("  说明当前 COLOR_RANGES_OVERRIDE 不适用于这批图（合成图/别的相机拍的），")
        print("  真机接上后先用 --hsv 重新标定，或直接跑 hsv_calib.py --apply。")
    print("自测%s" % ("通过" if ok else "不通过：取图或识别没跑通"))
    return 0 if ok else 1


# ============================== 串口工具 ==============================
def list_serial():
    try:
        from serial.tools import list_ports
    except ImportError:
        print("没装 pyserial：pip install pyserial")
        return 2
    ports = list(list_ports.comports())
    if not ports:
        print("电脑上没找到任何串口。H7 插上了吗？")
        return 1
    print("%-8s %-28s %s" % ("端口", "描述", "硬件 ID"))
    for p in ports:
        print("%-8s %-28s %s" % (p.device, (p.description or "")[:28], p.hwid or ""))
    print("\nH7 一般显示成 'USB 串行设备' 或 'STMicroelectronics ...'；"
          "用它替换 pc_config.SERIAL_PORT 或加 --port")
    return 0


def probe_serial(port, secs):
    """抓串口原始字节：判断 H7 到底在不在发东西。"""
    try:
        import serial
    except ImportError:
        print("没装 pyserial：pip install pyserial")
        return 2
    print("打开 %s，抓 %d 秒…" % (port, secs))
    try:
        ser = serial.Serial(port, int(PC.SERIAL_BAUD), timeout=0)
    except Exception as e:
        print("打不开：%s" % (e,))
        return 1
    buf = bytearray()
    t_end = time.time() + secs
    while time.time() < t_end:
        data = ser.read(256)
        if data:
            buf += data
        time.sleep(0.02)
    ser.close()
    print("收到 %d 字节" % len(buf))
    if buf:
        print("原始:", bytes(buf[:200]))
        try:
            text = buf.decode("ascii", "replace")
            print("文本:", text.replace("\r", "\\r").replace("\n", "\\n")[:400])
        except Exception:
            pass
    else:
        print("一个字节都没有 → H7 没在发，或端口/线不对")
    return 0


# ============================== 主循环 ==============================
def run(args):
    apply_config(dry_run=args.dry_run, conf=args.conf, iou=args.iou, port=args.port)
    roles = [r.strip() for r in (args.source or PC.DEFAULT_SOURCES).split(",") if r.strip()]
    weights = PC.resolve_weights(args.weights)

    print("=" * 68)
    print("PC 端分拣（代替 RDK）")
    print("[识别] %s" % weights)
    det = Detector(weights, C.YOLO_CONF_THRES, PC.IOU_THRES, args.imgsz, args.device)
    print("[识别] %d 类：%s" % (len(det.names),
                              ",".join(det.names[k] for k in sorted(det.names))))
    sender = Sender(dry_run=args.dry_run, allow_uncalibrated=args.allow_uncalibrated)
    sender.open()
    print("[串口] %s" % sender.last_msg)

    sidecar = Sidecar(getattr(args, "depth_dir", None), getattr(args, "ir_dir", None))
    if sidecar.active():
        print("[侧车] 深度目录=%s IR目录=%s" % (args.depth_dir or "-", args.ir_dir or "-"))

    workers = []
    for role in roles:
        if role not in PC.CAMERAS:
            print("未知相机角色 %s（pc_config.CAMERAS 里有：%s）"
                  % (role, ",".join(PC.CAMERAS)))
            return 2
        cfg = dict(PC.CAMERAS[role])
        if not cfg.get("enabled", True) and not args.replay:
            print("[相机/%s] 配置里 enabled=False，跳过（要跑就改 pc_config 或 --replay）" % role)
            continue
        try:
            src = make_source(role, cfg, args)
            src.open()
        except Exception as e:
            print("[相机/%s] 打开失败：%s" % (role, e))
            continue
        geom = Geometry(role, cfg)
        workers.append({"role": role, "src": src, "geom": geom,
                        "frame": None, "fps": 0.0, "n": 0, "t0": time.time(),
                        "depth": None, "ir": None})
        print("[相机/%s] %s" % (role, src.note()))

    if not workers:
        print("没有可用的相机，退出。")
        return 2

    if not args.no_show:
        for w in workers:
            cv2.namedWindow("pc_sort/%s" % w["role"], cv2.WINDOW_NORMAL)
            cv2.resizeWindow("pc_sort/%s" % w["role"], 720, 540)

    paused = False
    stop = False
    frames_total = 0
    tracker = GrabTracker()
    verify = None            # 抓取校验状态机：{"obj","next_t","left","hits"}
    n_abandon_skip = 0       # 因「已放弃」被拦下的候选数
    t_start = time.time()
    try:
        while not stop:
            for w in workers:
                ok, frame = w["src"].read()
                if not ok:
                    if isinstance(w["src"], DirFrames):
                        stop = True
                    continue
                if sidecar.active():
                    dep, irf = sidecar.load(getattr(w["src"], "cur_path", None))
                    w["depth"], w["ir"] = dep, irf
                elif hasattr(w["src"], "read_side"):
                    # 深度相机（Gemini 等）自己提供对齐深度 + IR；失败一次就只提示一次
                    try:
                        dep, irf = w["src"].read_side()
                        if dep is not None or irf is not None:
                            w["depth"], w["ir"] = dep, irf
                    except Exception as e:
                        if not w.get("_side_warn"):
                            w["_side_warn"] = True
                            print("[相机/%s] 深度/IR 读取失败（判色退回纯 HSV）：%s"
                                  % (w["role"], e))
                frames_total += 1
                w["n"] += 1
                w["fps"] = w["n"] / max(1e-6, time.time() - w["t0"])

                dets = det.detect(frame, conf=(PC.PREVIEW_CONF if args.show_low else None))
                shown = 0
                cands = []
                for d in dets:
                    if paused or d["score"] < C.YOLO_CONF_THRES and not args.show_low:
                        continue
                    color, cc, dtxt = judge_color(frame, d["bbox"], w.get("depth"),
                                                  w.get("ir"), want_diag=args.hsv)
                    if args.hsv:
                        print("[颜色/%s] %s %s" % (w["role"], d["name"], dtxt))
                    res = grasp_refine.refine(frame, d["bbox"], color or "")
                    px, py = res["point"]
                    rx, ry, ux, uy = w["geom"].to_robot(px, py)
                    # 多帧投票：偶发一两帧判错不该直接下发
                    if color and not args.no_vote:
                        try:
                            stable = get_voter().add((px, py), color)
                        except Exception:
                            stable = color
                        if stable and stable != color:
                            print("[投票/%s] 单帧=%s 投票=%s → 用 %s"
                                  % (w["role"], color, stable, stable))
                        color = stable
                    shown += 1
                    if color:
                        shape, _cls_color = shape_of(d["name"])
                        if shape:
                            cands.append({"shape": shape, "color": color,
                                          "x": rx, "y": ry, "px": px, "py": py,
                                          "score": d["score"], "role": w["role"],
                                          "geom": w["geom"]})

                # 按优先级下发（1 五棱柱 → 2 圆柱/圆锥/长方体 → 其它）
                if not paused and cands:
                    ranked = []
                    for c in cands:
                        pr = grasp_priority(c["shape"])
                        if pr is None:          # 在 GRASP_SKIP_SHAPES 里
                            continue
                        bad, why = tracker.blocked(c["shape"], c["x"], c["y"])
                        if bad:
                            n_abandon_skip += 1
                            if n_abandon_skip % 20 == 1:
                                print("[跳过] %s (%.0f,%.0f) %s"
                                      % (c["shape"], c["x"], c["y"], why))
                            continue
                        ranked.append((pr, -c["score"], c))
                    ranked.sort(key=lambda t: (t[0], t[1]))
                    todo = [c for _p, _s, c in ranked]
                    if PC.GRASP_ONE_PER_FRAME:
                        todo = todo[:1]         # 机械臂只有一套，一帧只发一个
                    for c in todo:
                        ok_send = sender.send(c["shape"], c["color"], c["x"], c["y"],
                                              c["geom"], role=c["role"])
                        if ok_send:
                            tracker.note_sent(c["shape"], c["x"], c["y"])

                out, _ = annotate(frame, dets, w["role"], w["geom"], det.ms, sender,
                                  show_low=args.show_low,
                                  depth=w.get("depth"), ir=w.get("ir"))
                cv2.putText(out, "%.1f fps" % w["fps"], (out.shape[1] - 90, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
                w["frame"] = out

                if args.save_frames and frames_total % args.save_frames == 0:
                    os.makedirs(PC.SAVE_DIR, exist_ok=True)
                    p = os.path.join(PC.SAVE_DIR, "%s_%06d.jpg" % (w["role"], frames_total))
                    cv2.imwrite(p, out)

            sender.poll()

            # ---- 抓取校验：H7 说抓完了 → 重拍几帧，同一位置还能检出 = 没抓走 ----
            if PC.GRAB_VERIFY and sender.pending_ok:
                obj = sender.pending_ok
                sender.pending_ok = None
                if obj and not sender.dry:
                    verify = {"obj": obj,
                              "next_t": time.time() + float(PC.GRAB_VERIFY_WAIT_S),
                              "left": max(1, int(PC.GRAB_VERIFY_FRAMES)),
                              "hits": 0}
                    print("[校验] 等 %.1fs 后核对 %s (%.0f,%.0f) 是否已被抓走…"
                          % (PC.GRAB_VERIFY_WAIT_S, obj["shape"], obj["x"], obj["y"]))
            if verify is not None and time.time() >= verify["next_t"]:
                obj = verify["obj"]
                wv = None
                for _w in workers:
                    if _w["role"] == obj.get("role"):
                        wv = _w
                        break
                hit = False
                if wv is not None:
                    ok_f, fv = wv["src"].read()
                    if ok_f and fv is not None:
                        for d2 in det.detect(fv, conf=float(PC.GRAB_VERIFY_MIN_SCORE)):
                            sh2, _c2 = shape_of(d2["name"])
                            if sh2 != obj["shape"]:
                                continue
                            cx2 = (d2["bbox"][0] + d2["bbox"][2]) / 2.0
                            cy2 = (d2["bbox"][1] + d2["bbox"][3]) / 2.0
                            try:
                                vx2, vy2, _u2, _v2 = wv["geom"].to_robot(cx2, cy2)
                                dist2 = math.hypot(vx2 - obj["x"], vy2 - obj["y"])
                            except Exception:
                                # 没标定时按约 3mm/px 粗估，只用来兜住"明显还在"的情况
                                dist2 = math.hypot(cx2 - obj["px"], cy2 - obj["py"]) * 3.0
                            if dist2 <= float(PC.GRAB_VERIFY_RADIUS_MM):
                                hit = True
                                break
                if hit:
                    verify["hits"] += 1
                verify["left"] -= 1
                if verify["left"] <= 0:
                    if verify["hits"] >= int(PC.GRAB_VERIFY_HITS_TO_FAIL) and PC.GRAB_ABANDON_ON_FAIL:
                        tracker.note_fail(obj)
                    elif verify["hits"] >= int(PC.GRAB_VERIFY_HITS_TO_FAIL):
                        print("[校验] %s (%.0f,%.0f) 仍在原位，但 GRAB_ABANDON_ON_FAIL=False → 下次还会试"
                              % (obj["shape"], obj["x"], obj["y"]))
                    else:
                        tracker.note_ok(obj["shape"], obj["x"], obj["y"])
                    verify = None
                else:
                    verify["next_t"] = time.time() + float(PC.GRAB_VERIFY_INTERVAL_S)

            if not args.no_show:
                for w in workers:
                    if w["frame"] is not None:
                        cv2.imshow("pc_sort/%s" % w["role"], w["frame"])
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    stop = True
                elif key == ord("s"):
                    os.makedirs(PC.SAVE_DIR, exist_ok=True)
                    for w in workers:
                        if w["frame"] is not None:
                            p = os.path.join(PC.SAVE_DIR, "manual_%s_%d.jpg"
                                             % (w["role"], int(time.time())))
                            cv2.imwrite(p, w["frame"])
                            print("[保存] %s" % p)
                elif key == ord("r"):
                    for w in workers:
                        w["geom"].__init__(w["role"], dict(PC.CAMERAS[w["role"]]))
                    _GEOM_ACTIVE[0] = None
                    print("[重载] 下次换算时会重新读内参/手眼")
                elif key == ord("d"):
                    sender.dry = not sender.dry
                    print("[串口] dry-run = %s" % sender.dry)
                elif key == ord("p"):
                    paused = not paused
                    print("[暂停] %s" % paused)

            if args.frames and frames_total >= args.frames:
                stop = True
            if 0 < args.duration <= (time.time() - t_start):
                stop = True
    except KeyboardInterrupt:
        print("\n收到 Ctrl-C，退出")
    finally:
        for w in workers:
            w["src"].close()
        sender.close()
        if not args.no_show:
            cv2.destroyAllWindows()

    dt = max(1e-6, time.time() - t_start)
    print("=" * 68)
    print("共处理 %d 帧 / %.1f 秒（%.1f fps）| 下发 %d / OK %d / 跳过 %d / ERR %d"
          % (frames_total, dt, frames_total / dt, sender.n_sent, sender.n_ok,
             sender.n_skip, sender.n_err))
    print("抓取结果：抓走 %d 个 / 永久放弃 %d 个（校验开启=%s，放弃半径 %.0fmm）"
          % (tracker.n_ok, tracker.n_abandon, PC.GRAB_VERIFY,
             PC.GRAB_ABANDON_RADIUS_MM))
    if tracker.abandoned:
        for s, x, y, _t, why in tracker.abandoned[-10:]:
            print("  放弃：%s (%.0f,%.0f) %s" % (s, x, y, why))
    return 0


# ============================== 入口 ==============================
def build_parser():
    p = argparse.ArgumentParser(
        description="PC 端分拣主程序（用电脑代替 RDK）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：\n"
               "  python pc/pc_sort.py --selftest\n"
               "  python pc/pc_sort.py --list-serial\n"
               "  python pc/pc_sort.py --probe-serial COM7\n"
               "  python pc/pc_sort.py --source near --dry-run\n")
    p.add_argument("--source", default=None, help="相机角色，逗号分隔：near,top")
    p.add_argument("--camera-index", type=int, default=None, help="覆盖 near 的相机序号")
    p.add_argument("--weights", default=None, help="YOLO 权重（默认 pc_config.WEIGHTS）")
    p.add_argument("--conf", type=float, default=None, help="下发置信度门槛")
    p.add_argument("--iou", type=float, default=None, help="NMS IoU")
    p.add_argument("--imgsz", type=int, default=PC.IMGSZ)
    p.add_argument("--device", default=PC.DEVICE, help="GPU 序号或 cpu")
    p.add_argument("--port", default=None, help="串口，如 COM7")
    p.add_argument("--dry-run", action="store_true", help="只跑视觉，不发串口")
    p.add_argument("--show-low", action="store_true", help="预览里也显示低于下发门槛的弱检出")
    p.add_argument("--hsv", action="store_true", help="打印每个目标的判色取证（掩膜/深度/IR/票数）")
    p.add_argument("--no-vote", action="store_true", help="关掉多帧投票（每帧独立判定）")
    p.add_argument("--depth-dir", default=None,
                   help="离线回放用：与图片同名的深度文件目录（.npy 或 16bit .png，单位 mm）")
    p.add_argument("--ir-dir", default=None,
                   help="离线回放用：与图片同名的 IR 灰度图目录（.png/.npy），用来剔高光")
    p.add_argument("--no-show", action="store_true", help="不开窗口（无头跑）")
    p.add_argument("--frames", type=int, default=0, help="处理这么多帧后退出（0=一直跑）")
    p.add_argument("--duration", type=float, default=0.0, help="跑这么多秒后退出")
    p.add_argument("--save-frames", type=int, default=0, help="每 N 帧存一张标注图")
    p.add_argument("--allow-uncalibrated", action="store_true",
                   help="手眼没标定也下发（危险，只给调试用）")
    p.add_argument("--replay", default=None, help="用图片/目录冒充相机")
    p.add_argument("--replay-fps", type=float, default=10.0)
    p.add_argument("--selftest", action="store_true", help="用验证集图片自测整条链路")
    p.add_argument("--list-serial", action="store_true", help="列出串口后退出")
    p.add_argument("--probe-serial", default=None, help="抓某个串口的原始字节（给端口名）")
    p.add_argument("--probe-secs", type=float, default=5.0)
    return p


def main(argv=None):
    setup_console()
    args = build_parser().parse_args(argv)
    if args.list_serial:
        return list_serial()
    if args.probe_serial:
        return probe_serial(args.probe_serial, args.probe_secs)
    if args.selftest:
        return selftest(args)

    import cameras
    _cfg = PC.CAMERAS["near"]
    _idx, _why = cameras.resolve_index(
        name=_cfg.get("name"),
        index=args.camera_index if args.camera_index is not None else _cfg.get("index"))
    _cfg["index"] = _idx
    print("[相机] %s" % _why)
    try:
        return run(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
