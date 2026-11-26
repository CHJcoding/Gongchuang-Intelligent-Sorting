@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================
echo  COLOR (HSV) calibration
echo  drag a box around one object, press 0-9 to pick the color
echo   0 red 1 orange 2 yellow 3 green 4 brown
echo   5 blue 6 purple 7 pink 8 black 9 white
echo  a=auto box  m=mask check  u=undo  s=save+apply
echo ============================================================

set /p CAMIDX=Camera index [Enter = auto by name "USB Camera"]:
if "%CAMIDX%"=="" goto cama
set CAMARG=--camera-index %CAMIDX%
goto camb
:cama
set CAMARG=
:camb
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\hsv_calib.py --apply %CAMARG%

echo.
echo ---- finished, press any key to close ----
pause >nul
