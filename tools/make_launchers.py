# -*- coding: utf-8 -*-
"""生成启动 bat：全 ASCII 内容 + CRLF 换行（cmd 只认 CRLF，LF 会导致双击无反应）。

相机不再靠序号猜：pc_config 里写了 name="USB Camera"，cameras.py 按 DirectShow 设备名
自动找到当前序号。bat 里问的序号只是“临时覆盖”，直接回车 = 自动按名字找。
占位符 __PY__ 最后统一替换（避免 bat 里的 %变量% 与 % 格式化冲突）。
"""
import io
import os

DIR = r"C:\Users\34559\Desktop\GC\plan_pc_h7"
PY = r"D:\yolo\envs\yolo\python.exe"

HEAD = """@echo off
chcp 65001 >nul
cd /d C:\\Users\\34559\\Desktop\\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
"""

TAIL = """
echo.
echo ---- finished, press any key to close ----
pause >nul
"""

# 回车 = 空 CAMARG = 按名字自动找；输入数字 = 临时强制该序号
ASK_CAM = """
set /p CAMIDX=Camera index [Enter = auto by name "USB Camera"]:
if "%CAMIDX%"=="" goto cama
set CAMARG=--camera-index %CAMIDX%
goto camb
:cama
set CAMARG=
:camb
"""

BATS = {
    "0_check_cameras.bat": HEAD + """
echo ============================================================
echo  Which camera is which?  Lists DirectShow names, saves one
echo  frame per index to _scan\\cam_0.jpg ... (index drawn on it).
echo ============================================================
__PY__ plan_pc_h7\\list_cameras.py
""" + TAIL,

    "1_calib_intrinsic.bat": HEAD + """
echo ============================================================
echo  Camera INTRINSIC calibration   (chessboard 9x9, 20mm)
echo  Camera is picked by name "USB Camera" automatically.
echo  If it opens the wrong one, run 0_check_cameras.bat first.
echo.
echo  In the camera window:
echo    SPACE = take a photo    c = try solve
echo    s     = solve and SAVE  q = quit
echo  Take 15-20 photos: board at 4 corners, tilt 20-30 deg
echo  Output: camera_intrinsic_near.json
echo ============================================================
""" + ASK_CAM + """__PY__ plan_pc_h7\\calib_intrinsic.py --role near %CAMARG%
""" + TAIL,

    "2_calib_handeye.bat": HEAD + """
echo ============================================================
echo  HAND-EYE calibration  (camera on gripper = eye_in_hand)
echo  Needs camera_intrinsic_near.json first.
echo ============================================================
""" + ASK_CAM + """
set /p PORT=Serial port of H7 (e.g. COM7) [Enter = COM7]:
if "%PORT%"=="" set PORT=COM7
__PY__ plan_pc_h7\\calib_handeye.py --role near --mode eye_in_hand %CAMARG% --port %PORT%
""" + TAIL,

    "3_calib_hsv.bat": HEAD + """
echo ============================================================
echo  COLOR (HSV) calibration
echo  drag a box around one object, press 0-9 to pick the color
echo   0 red 1 orange 2 yellow 3 green 4 brown
echo   5 blue 6 purple 7 pink 8 black 9 white
echo  a=auto box  m=mask check  u=undo  s=save+apply
echo ============================================================
""" + ASK_CAM + """__PY__ plan_pc_h7\\hsv_calib.py --apply %CAMARG%
""" + TAIL,

    "4_run_sort.bat": HEAD + """
echo ============================================================
echo  Run PC sorter (dry-run: nothing is sent to the H7)
echo  keys: q quit   s save frame   d toggle dry-run
echo ============================================================
""" + ASK_CAM + """__PY__ plan_pc_h7\\pc_sort.py --source near --show --dry-run %CAMARG%
""" + TAIL,
}

for name, body in BATS.items():
    body = body.replace("__PY__", '"%s"' % PY)
    body = body.replace("\r\n", "\n").replace("\n", "\r\n")
    path = os.path.join(DIR, name)
    io.open(path, "wb").write(body.encode("ascii"))
    print("%-26s %5d B" % (name, len(body)))