手眼标定旧方案归档（2026-10-31）
==============================

为什么归档
----------
旧流程要求人把夹爪精确对到 4 个棋盘格角点上（并且要避开死区），
目测偏差会以 σ/2 的形式直接进入标定误差；采集还依赖人工记「几号点」，
出现过错位。现改用 tools/handeye_chess.py：
  - 棋盘格摆在料盘上，相机自己给像素->料盘的换算（精度 ~0.1px）
  - 夹爪只需点 2 个内角点，4 自由度相似变换严格确定
  - 建议再加 1 个验算点暴露点错，误差超阈值拒绝写文件
详见 python3 /root/vision_ws/tools/handeye_chess.py --help

归档内容
--------
hand_eye.json        旧结果（棋盘格单应法，2026-10-30 21:56，mean 0.57mm/max 1.63mm）
                     已失效：相机与龙门都重新装过，且新流程口径不同
calib_report.txt     旧内参标定中间报告（2026-10-26），内参后来重标过
collect_anchors.py   旧 4 锚点采集脚本（手工对位 + 停顿检测）
record_pose.py       旧单点位姿记录脚本
gantry_monitor.py    旧 32 坐标监视脚本
planar_calib.py      旧棋盘格->龙门单应解算脚本（mult-anchor / --mirror / --rot）

注意
----
rdk/vision_sorter/hand_eye.py（生产读取代码）没有动，仍然读
/root/vision_ws/hand_eye.json，格式兼容；没有该文件时安全闸会拒绝下发坐标。