@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================
echo  Run PC sorter (dry-run: nothing is sent to the H7)
echo  keys: q quit   s save frame   d toggle dry-run
echo ============================================================

set /p CAMIDX=Camera index [Enter = auto by name "USB Camera"]:
if "%CAMIDX%"=="" goto cama
set CAMARG=--camera-index %CAMIDX%
goto camb
:cama
set CAMARG=
:camb
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\pc_sort.py --source near --show --dry-run %CAMARG%

echo.
echo ---- finished, press any key to close ----
pause >nul
