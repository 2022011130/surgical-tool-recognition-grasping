@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  真实 RGB-D 数据采集（自动连拍 30 帧）
REM  需要: D435 插在 USB3 口
REM  用法: 双击即开始；也可拖入参数覆盖，例如
REM        start_collect_data.bat --count 40 --interval 1.0
REM  输出: real_data\dataset\collected\<日期_时间>\frame_XXXX_rgb.png / _depth.npy / _meta.json
REM ============================================================
REM 解释器探测：优先 PYTHON_EXE，其次常见 conda 路径，最后 PATH 中的 python
set "PY=%PYTHON_EXE%"
if defined PY if not exist "%PY%" set "PY="
if not defined PY if exist "%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe" set "PY=%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\envs\pybullet310\python.exe" set "PY=%USERPROFILE%\miniconda3\envs\pybullet310\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\miniconda3\envs\pybullet310\python.exe" set "PY=%LOCALAPPDATA%\miniconda3\envs\pybullet310\python.exe"
if not defined PY if exist "%ProgramData%\Miniconda3\envs\pybullet310\python.exe" set "PY=%ProgramData%\Miniconda3\envs\pybullet310\python.exe"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY set "PY=%%P"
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
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
:noscript
echo [ERROR] Script not found: %SCRIPT%
pause
exit /b 1
