@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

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

set /p CAMIDX=Camera index [Enter = auto by name "USB Camera"]:
if "%CAMIDX%"=="" goto cama
set CAMARG=--camera-index %CAMIDX%
goto camb
:cama
set CAMARG=
:camb
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\calib_intrinsic.py --role near %CAMARG%

echo.
echo ---- finished, press any key to close ----
pause >nul
