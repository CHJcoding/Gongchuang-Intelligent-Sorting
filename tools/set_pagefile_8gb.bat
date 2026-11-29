@echo off
chcp 65001 >nul
title Pagefile C: 20GB to 8GB
net session >nul 2>&1
if %errorlevel% NEQ 0 (
  echo Requesting administrator rights, please click YES on the UAC prompt...
  powershell -NoProfile -Command "Start-Process -FilePath %~f0 -Verb RunAs"
  exit /b
)
echo.
echo [1/2] Turning OFF automatic pagefile management ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$cs = Get-CimInstance Win32_ComputerSystem; if ($cs.AutomaticManagedPagefile) { Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile=$false} }"
echo [2/2] Setting C: pagefile to 4096 / 8192 MB ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$pf = @(Get-CimInstance Win32_PageFileSetting); if ($pf.Count -gt 0) { $pf | Set-CimInstance -Property @{InitialSize=4096; MaximumSize=8192} } else { New-CimInstance -ClassName Win32_PageFileSetting -Property @{Name='C:\pagefile.sys'; InitialSize=4096; MaximumSize=8192} }"
echo.
echo Current setting:
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_PageFileSetting | Format-List Name,InitialSize,MaximumSize"
echo.
echo DONE. Reboot to apply. pagefile.sys will shrink from 20GB to 8GB.
pause
