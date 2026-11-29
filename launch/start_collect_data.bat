@echo off
setlocal
REM ============================================================
REM  真实 RGB-D 数据采集（自动连拍 30 帧）
REM  需要: D435 插在 USB3 口
REM  用法: 双击即开始；也可拖入参数覆盖，例如
REM        start_collect_data.bat --count 40 --interval 1.0
REM  输出: real_data\dataset\collected\<日期_时间>\frame_XXXX_rgb.png / _depth.npy / _meta.json
REM ============================================================
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "SCRIPT=%PROJECT_ROOT%\scripts\real\collect_real_data.py"
set "OUTDIR=%PROJECT_ROOT%\real_data\dataset\collected"

if not exist "%PY%" goto nopython
if not exist "%SCRIPT%" goto noscript

cd /d "%PROJECT_ROOT%"

echo ============================================================
echo   Real RGB-D Collection (auto burst)
echo ============================================================
echo   PYTHON : %PY%
echo   OUT    : %OUTDIR%
echo.

if "%~1"=="" (
  "%PY%" -u "%SCRIPT%" --auto --count 30 --interval 0.8 --scene "three_tools" --out "%OUTDIR%"
) else (
  "%PY%" -u "%SCRIPT%" --auto --scene "three_tools" --out "%OUTDIR%" %*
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
