@echo off
chcp 65001 >nul
cd /d C:\Users\34559\Desktop\GC
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================
echo  STEREO calibration - camera has NO COM port.
echo  First run 0_check_cameras.bat to see DirectShow indexes.
echo  Chessboard: 9x9 INNER corners, 20mm squares.
echo ============================================================
echo.
set /p MODE=Layout [Enter=sbs one stream / 2=separate two cameras]:
if "%MODE%"=="2" goto separate

set /p CAMIDX=SBS camera index [Enter=1]:
if "%CAMIDX%"=="" set CAMIDX=1
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\calib_stereo.py --layout sbs --camera-index %CAMIDX%
goto done

:separate
set /p LEFT=Left camera index:
set /p RIGHT=Right camera index:
if "%LEFT%"=="" goto bad
if "%RIGHT%"=="" goto bad
"D:\yolo\envs\yolo\python.exe" plan_pc_h7\calib_stereo.py --layout separate --left-index %LEFT% --right-index %RIGHT% --width 640 --height 480
goto done

:bad
echo Both left and right indexes are required.

:done
echo.
echo ---- finished, press any key to close ----
pause >nul
