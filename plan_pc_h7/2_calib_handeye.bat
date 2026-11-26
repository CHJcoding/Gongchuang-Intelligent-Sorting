@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================
echo  HAND-EYE calibration  (camera on gripper = eye_in_hand)
echo  Needs camera_intrinsic_near.json first.
echo ============================================================

set /p CAMIDX=Camera index [Enter = auto by name "USB Camera"]:
if "%CAMIDX%"=="" goto cama
set CAMARG=--camera-index %CAMIDX%
goto camb
:cama
set CAMARG=
:camb

set /p PORT=Serial port of H7 (e.g. COM7) [Enter = COM7]:
if "%PORT%"=="" set PORT=COM7
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\calib_handeye.py --role near --mode eye_in_hand %CAMARG% --port %PORT%

echo.
echo ---- finished, press any key to close ----
pause >nul
