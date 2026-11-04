├── tools/                   # PC / 板端调试脚本
│   ├── detect_webcam.py         # 摄像头实时检测
│   ├── preview_cam.py          # 相机纯预览
│   ├── list_cameras.py         # 列出相机编号
│   ├── board_calib_server.py   # ★ 内参标定采集端（跑在板子上）：浏览器打开推流页，
│   │                           #   按提示把棋盘推到画面各处，够了自动解算落盘
│   │                           #   --square 格子边长mm  --min-samples 张数  --port 8080
│   ├── eval_intrinsic.py       # ★ 内参裁判：去畸变后平面棋盘的单应残余（不参与拟合）
│   │                           #   --try-variants 比 4 种模型；--recalib-flags no_tangent
│   │                           #   --recalib-out 写 camera_intrinsic.json
│   ├── camera_intrinsic_calib.py  # 旧的单机标定（本地有图时用；棋盘格 空格拍/c 解算）
│   ├── chessboard_9x6.png       # 棋盘格标定图（A4 打印，100% 不缩放，量一下格子实际边长）
│   ├── handeye_chess.py        # ★ 手眼标定（新方案）：棋盘格 + 夹爪点两次
│   │                           #   snap  --image board.jpg --square 24   # 像素->料盘(mm)，54 角点
│   │                           #   point --corner 10 --port /dev/ttyACM0 # 夹爪点 #10/#43（读3s取中位）
│   │                           #   point --corner 16 --verify           # 验算点（不参与解算）
│   │                           #   solve                                # 四项检查，不过就拒写
│   │                           #   selftest                             # 7 组离线自测
│   ├── snap_image.py           # ★ 抓帧存文件（从 /image 话题，不抢相机，字节=推理输入）
│   │                           #   --out board.jpg --check（顺手验棋盘格 9x6 与 #10/#16/#37/#43）
│   ├── collect_anchors.py      # ★ 手眼 4 锚点采集（主用）：串口读 32 坐标 + 停顿判定
│   │                           #   --auto 自动采 / --manual 回车确认 / --replay 离线重放 / --simulate 自测
│   ├── planar_calib.py         # ★ 4 锚点解算：--anchors-file anchors.json -> hand_eye.json
│   ├── record_pose.py          # 逐点手工记位姿（planar_calib 的 --anchor U V X Y 也能顶）
│   ├── gantry_monitor.py       # 串口实时看 32 坐标（0x07 二进制 / POS 文本都认）
│   ├── handeye_chess.py        # 手眼备选方案：棋盘格 + 夹爪点两次 + 验算点
│   ├── hsv_calib.py            # ★ HSV 阈值标定：每种颜色一叠照片 -> 分位数/建议区间/冲突检查
│   │                           #   --apply 只打印 config 片段；--report x.md 出完整报告
│   ├── tight_box_demo.py       # ★ 框贴合对比：YOLO 框 vs boundingRect vs minAreaRect
│   │                           #   --style annotate 用生产代码 annotate.py 画（同板端预览）
│   ├── refine_diag.py          # ★ 抓取点精修的现场诊断：打覆盖率/实心度/回退原因
│   ├── mjpeg_view.py           # ★ 抓取点预览网页：把节点写的 last.jpg 转成 :8001 的 MJPEG
│   │                           #   --selftest 自检；读文件不占相机，挂了不影响分拣
│   ├── capture_server.py       # ★ 数据集抓帧网页（:8003）：按 8 个类别连拍，原样存 JPEG
│   │                           #   帧直接来自 /image 不重编码（与部署同域）；每张记 meta.jsonl
│   ├── train_1032.py           # 数据集微调训练（Windows 下必须带 __main__ 守卫）
│   └── export_bpu_onnx.py      # 重新导出 BPU 版 ONNX（6 输出，cls 在前、NHWC）
│
├── test/                    # 离线测试与评估（跑完给结论，不改现场）
│   ├── test_protocol.py         # ★ 离线单测总集：协议 + 标定数学 + 去畸变 + 内参闸 + 安全闸 + 精修（262 项）
│   ├── test_offline.py          # 推理链路离线验证（真实物料图跑一次检测）
│   ├── test_pick_gate.py        # 工作空间限位 + 稳定性选点自检
│   ├── test_err_ack.py          # 32 越界保护 ERR 解析自检
│   ├── test_color_disable.py    # 只认红/绿之后其它颜色一律判失败
│   ├── test_serial_watchdog.py  # 串口看门狗自检（pty 模拟，不碰真板）
│   ├── test_load.py / test_load_v5.py   # 权重能否被 ultralytics 加载
│   ├── validate_decode.py       # Python 解码 vs 标注真值比对
│   ├── validate_postprocess.py  # NHWC 后处理离线验证（vs torch）
│   ├── verify_frame_bytes.py    # 逐字节核对真正发出去的 10 字节
│   ├── smoke_yolov8.py          # 板端冒烟：抓帧→推理→解码→颜色自检→存图
│   ├── eval_1032.py / class_accuracy.py   # 逐类识别正确率
│   ├── box_stats.py             # 标注框几何分布是否符合物理预期
│   ├── qa_boxes.py              # 模型框 vs HSV 前景框交叉校验（IoU）
│   ├── burst_stability.py       # 连拍框稳定性（稳=真目标，乱抖=误检）
│   └── fp_check.py              # 空盘背景误检体检
│
├── process/                  # 排查过程与一次性中间产物（不入库，可随时删）
│   ├── probes/                  # 查「输出与输入无关」时的一组探针（输入布局/输出形状/分数/DFL…）
│   ├── diag_tools/              # 板端一次性排查脚本（通道/掩膜/HSV 统计等 12 个）
│   └── scan/                    # 现场截图与标注对比图（board_marked、tight_box、labeled…）
│
├── 标定产物
│   ├── camera_intrinsic.json    # 相机内参（入库；2026-10-26 重标：fx=314.9 fy=317.0，
│   │                           #   no_tangent 模型，重投影 0.257px，valid_radius=0.635）
│   ├── hand_eye.json            # 手眼矩阵（不入库：每台机器不同，planar_calib.py / handeye_chess.py 生成）

内参标定的完整来回（这次走通的）：
  1) 板子上：python3 tools/board_calib_server.py --square 24
     浏览器开 http://<板子IP>:8080 ，按页面提示把棋盘推到画面各处（四方向各摆几次）
  2) 12 张够了会自动解算；本地再跑一遍裁判确认：
     python tools/eval_intrinsic.py --captures capture --square 24 --try-variants
  3) 选定模型后出正式文件：
     python tools/eval_intrinsic.py --captures capture --square 24 \
            --recalib-flags no_tangent --recalib-out camera_intrinsic.json
  4) 传到板子 /root/vision_ws/ ，重启业务节点看启动那行 [camera]
  ⚠ 内参一变，旧 hand_eye.json 立刻作废，必须重标手眼。

手眼标定（2026-10-31 起：**4 锚点方案恢复为主用**；handeye_chess 留作备选）
  A. 主流程（4 锚点，超定有残差，能查出哪一点采歪）
  0) 棋盘格平铺在料盘上（和物料同高），四角都在画面内
  1) 采 4 点（避开死区用内缩角点 #10 #16 #37 #43）：
     python3 /root/vision_ws/tools/collect_anchors.py --auto --port /dev/ttyACM0 \
             --corners 10 16 37 43 --image /root/vision_ws/board.jpg --out anchors.json
     --auto 靠串口坐标停顿判定（停稳 1.5s、波动 ≤0.8mm 才收）；夹爪由人挪或让 32 自己走位
     --manual 回车确认  /  --replay <帧目录> 离线重放  /  --simulate 纯离线自测
     ⚠ 采点前先 bash /root/vision_ws/stop_all.sh，串口会被业务节点独占
  2) 解算 + 校验：
     python3 /root/vision_ws/tools/planar_calib.py --image /root/vision_ws/board.jpg \
             --anchors-file anchors.json
  3) bash /root/vision_ws/restart_vision.sh     # 启动日志应显示 [hand_eye] 已标定
  B. 备选（棋盘格 + 夹爪点两次，只有 2 点、无冗余，必须多采 1 个验算点）
     handeye_chess.py snap --image board.jpg --square 24
     handeye_chess.py point --corner 10 --port /dev/ttyACM0
     handeye_chess.py point --corner 43 --port /dev/ttyACM0
     handeye_chess.py point --corner 16 --verify --port /dev/ttyACM0
     handeye_chess.py solve
  为什么两套都要：4 锚点靠「读 32 坐标」定毫米，32 坐标一旦不准（现场出现过「会变但与实际不符」）
  就整体崩；备选方案只用 32 坐标做 2 次配对，其余来自棋盘格，可用于交叉复核。

C100相机检测预览
screen -r det      # 看检测节点（Ctrl+A 然后 D 退出，不停止）
screen -r sort     # 看业务节点
bash /root/vision_ws/stop_all.sh    # 出问题先无脑清场，再重起

抓取点预览（看真正下发的点在物料哪儿）
  python3 /root/vision_ws/tools/mjpeg_view.py     # 浏览器 http://<板子IP>:8001
  黄=贴合旋转框  青=抓取点  绿细框=贴合正框  红虚线=回退(用框中心)
  图来自业务节点写的 ANNOTATE_DIR/last.jpg（config.ANNOTATE_ENABLE，默认 6 帧/秒）
  不想看：pkill -f mjpeg_view.py（只停网页，节点照跑）

抓数据集帧（重训模型用）
  source /opt/tros/humble/setup.bash
  python3 /root/vision_ws/tools/capture_server.py --port 8003
  浏览器开 http://<板子IP>:8003/
    1) 摆好一类物料 -> 点该类按钮或按数字键 1~8 连拍（0 = 不分类）
    2) 每拍一组就转个角度/挪个位置再拍下一组，一类 60~100 张
    3) 点错可用「撤销上一组」；抓完点 bundle.tar.gz 整包下载
  落盘：<root>/<会话>/raw/<LK SMT WLZ SLZ YZHU YZ BQ CUBE>/<序号>_<ms>.jpg
        + meta.jsonl（每张记相机参数 brightness/contrast/saturation/exposure…）
        + session_info.json
  要点：帧是 /image 的原始 JPEG 字节，不重新编码 —— 和推理时喂模型的像素同源。
        抓帧期间不要改 cam_tune 的参数，否则前后两批不同域；真要改就开新会话。