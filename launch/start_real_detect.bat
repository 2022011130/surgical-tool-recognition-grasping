@echo off
setlocal
REM ============================================================
REM  RealSense 真机识别（纯视觉，不接机械臂、不下发动作）
REM  需要: D435 插在 USB3 口、config/camera.json 内参已实测
REM  可选: config/calibration.json 的 _status=done 才算世界坐标可信
REM  结果: logs\real_detect\ 下保存标注图 + JSON
REM ============================================================
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "SCRIPT=%PROJECT_ROOT%\scripts\real\real_detect.py"
set "OUTDIR=%PROJECT_ROOT%\logs\real_detect"

if not exist "%PY%" goto nopython
if not exist "%SCRIPT%" goto noscript

cd /d "%PROJECT_ROOT%"

echo ============================================================
echo   RealSense Tool Detection (vision only)
echo ============================================================
echo   PYTHON : %PY%
echo   OUTPUT : %OUTDIR%
echo.

if "%~1"=="" (
  "%PY%" -u "%SCRIPT%" --out "%OUTDIR%"
) else (
  "%PY%" -u "%SCRIPT%" --out "%OUTDIR%" %*
)
echo.
echo [exit] %ERRORLEVEL%
pause
exit /b
:nopython
echo [ERROR] Python not found: %PY%
pause
exit /b 1
:noscript
echo [ERROR] Script not found: %SCRIPT%
pause
exit /b 1
