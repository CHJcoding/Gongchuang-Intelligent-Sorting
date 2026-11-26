@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================
echo  Which camera is which?  Lists DirectShow names, saves one
echo  frame per index to _scan\cam_0.jpg ... (index drawn on it).
echo ============================================================
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\list_cameras.py

echo.
echo ---- finished, press any key to close ----
pause >nul
