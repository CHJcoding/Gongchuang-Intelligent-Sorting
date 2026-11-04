# 手眼标定 · 生产流程（4 锚点方案 · 2026-10-31 按用户口述复原）

本文件复原的是用户原来的标定流程；此前用 `collect_anchors.py --auto` 自动采点的
写法与人工对位口径不同，已降为可选。

## 第 1 步 · 拍标定图（棋盘格平铺在物料高度、压平、整块入镜、相机别动）

    cd /root/vision_ws
    # 相机必须空闲：业务节点与相机 launch 都不能在跑，否则 grab_frame 报 open failed
    bash stop_all.sh 2>/dev/null; pkill -f cam_only.launch.py 2>/dev/null; sleep 2
    python3 tools/grab_frame.py /dev/video0 && cp -f scene_raw.jpg board.jpg

`grab_frame.py` 直开 `/dev/video0`（MJPG 640x480，丢前 10 帧等曝光稳定），
写 `/root/vision_ws/scene_raw.jpg`，再复制成 `board.jpg`。

## 第 2 步 · 让工具确认棋盘检测得到，并列出 54 个角点的位置

先干跑：

    python3 tools/planar_calib.py --image board.jpg --dry-run --square 24

再打印 54 个角点（9x6 内角、subpix 11x11）：

    python3 - <<'EOF'
    import cv2
    img = cv2.imread('/root/vision_ws/board.jpg')
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, pts = cv2.findChessboardCorners(g, (9, 6),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    print('detected:', ok, 0 if pts is None else len(pts))
    if ok:
        pts = cv2.cornerSubPix(g, pts, (11, 11), (-1, -1),
              (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        for i, (u, v) in enumerate(pts.reshape(-1, 2)):
            print('corner %2d  u=%6.1f  v=%6.1f' % (i, u, v))
    EOF

## 第 3 步 · 记 3 个角点的龙门真值（原口述里这步空着，这里补上可用工具）

把夹爪降到角点 **0 / 8 / 53** 上方（两个对角 + 一个异侧点；三点共线解不出旋转），
每次停稳后：

    python3 tools/record_pose.py            # 只看当前坐标和抖动，不记录
    python3 tools/record_pose.py --index 0  # 把当前值记为角点 0（其它锚点保留）
    python3 tools/record_pose.py --index 8
    python3 tools/record_pose.py --index 53
    cat /root/vision_ws/anchors.json

它读 STM32 串口坐标、0.6s 取平均并报抖动（抖动大就重来），把结果追加进
`/root/vision_ws/anchors.json`。不想写文件也可以直接手抄数字走
`--anchor-index / --anchor-xy`。

注意：这里**不要**跑 `collect_anchors.py --auto`（"看到静止就记"的无人值守模式，
与人工对位口径不同，采出来的点会错位）。

## 第 4 步 · 解算（先把 X0 Y0 等换成记下的真值，先 --dry-run）

    python3 tools/planar_calib.py --image board.jpg \
      --anchor-index 0  --anchor-xy X0 Y0 \
      --anchor-index 8  --anchor-xy X8 Y8 \
      --anchor-index 53 --anchor-xy X53 Y53 --dry-run

也可以从锚点文件读（等价）：

    python3 tools/planar_calib.py --image board.jpg \
      --anchors-file /root/vision_ws/anchors.json --dry-run

判据：锚点残差 **平均 < 1mm、最大 < 3mm**；比例 ≈ 1.0（工具会自动判镜像/手性）。
看懂输出、确认方向与尺度正确后**去掉 --dry-run** 再跑一次，才会写
`/root/vision_ws/hand_eye.json`（sort_vision_node 启动时优先读取）。

## 第 5 步 · 验收与恢复业务

    # 验收：点动到像素 (380,300)，预测 (91.2, 94.1)mm，实测偏差应 <= 3mm
    bash /root/vision_ws/restart_vision.sh

## 已清掉的旧数据（2026-10-31）

- `hand_eye.json`：2026-10-30 21:56 的**全棋盘单应**产物（n_points=54、square 24.0、
  mean 0.57mm / max 1.63mm）。相机与龙门都重装过，已失效，且与 4 锚点口径不同 → 删除。
- `board.jpg` / `board_live.jpg` / `board_marked_new.jpg`：旧镜头/旧机位拍的标定图 → 删除。
- `anchors.json`：本来就不存在。
- **未动** `camera_intrinsic.json`（10-26 内参）：若内参也是重装前标的，去畸变在画面边缘
  会有几 mm 系统误差，可用 `tools/board_calib_server.py` + `tools/eval_intrinsic.py` 重标；
  直接删掉它 planar_calib 会跳过去畸变。

## 参数别混

本地这块标定板是 **9x6 内角、格子 24mm**（旧 hand_eye.json 记录 square_mm=24.0），
USB 相机标定教程 PDF 里的 25mm 是另一块板。

---

## 方案 B：人工实测 XY 点对直接解算（tools/xy_fit.py）

不想拍棋盘格、或棋盘格照片那条路走不通时用这条。只要「像素坐标 (u,v) →
龙门真实坐标 (X,Y)」的对应点，最小二乘解 2x3 仿射（6 个未知数）。

### 为什么至少要有一个绝对点
只量两点之间的距离差，能定比例和旋转，**定不了平移（原点）** —— 平移是 2 个
自由度，距离差里根本没有它。所以第一个点必须给绝对值（32 读数 / 点动读数 /
已知基准），其余点可以只给相对第一个点的差（`--delta`）。

### 采点要求
- 至少 3 个点，**建议 4~6 个**：3 个点时 6 个未知数被 6 个方程刚好定死，
  残差必然≈0，看起来完美但不说明任何问题。
- 点要铺开围成三角形/四边形，**不能排成一条直线**（工具会算条件数，>30 判不合格）。
- 采点时相机参数（曝光/伽马/亮度/对比度）必须与生产时一致。
- 像素坐标取 8001 预览画面上的原始坐标即可，工具内部会调
  `camera_model.undistort_point`，与节点里 `pixel_to_robot` 的口径一致（节点是先
  undistort 再乘矩阵）。

### 命令序列
```
cd /root/vision_ws
# 1) 第一个点：绝对值（32 读数 / 点动读数）
python3 tools/xy_fit.py --add 320 240 120 40 --note "料盘左下"
# 2) 其余点：可以给绝对值，也可以只给相对第一点的距离差
python3 tools/xy_fit.py --add 430 240 -70 40 --delta
python3 tools/xy_fit.py --add 320 330 120 -88 --delta
python3 tools/xy_fit.py --add 430 330 -70 -88 --delta
# 3) 看已采的点 / 删错点
python3 tools/xy_fit.py --list
python3 tools/xy_fit.py --del 2
# 4) 解算（先 dry-run 看残差）
python3 tools/xy_fit.py --fit --dry-run
# 5) 验收：反查某个像素的毫米值，然后点动到该处对一下
python3 tools/xy_fit.py --probe 400 260
# 6) 合格才落盘（不合格要 --force），旧 hand_eye.json 自动备份
python3 tools/xy_fit.py --fit
# 7) 生效
bash /root/vision_ws/restart_vision.sh
```

### 验收门槛
| 项 | 门槛 |
|----|------|
| 平均残差 | < 1.0 mm |
| 最大残差 | < 3.0 mm |
| mm/px 比例 | 0.20 ~ 1.50（本机 640x480 实测约 0.68） |
| 像素点条件数 | < 30（否则点几乎共线，回去补点） |
| 独立验收点 | 换一个没参与拟合的像素点，点动对真值，偏差 < 3mm |

### 精度事实（自检量化）
`python3 tools/xy_fit.py --self-test`：6 个合成点能原样解回已知矩阵（误差 1e-13）；
**像素坐标加 1px 高斯噪声后，矩阵最大误差约 1.9mm**。所以点必须量准、别目测，
这是这条路的分辨率上限。

数据落在 `/root/vision_ws/xy_pairs.json`（点对 + 备注 + 各点残差），可重跑、可复核。
