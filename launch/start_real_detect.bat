@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  RealSense 真机识别（纯视觉，不接机械臂、不下发动作）
REM  需要: D435 插在 USB3 口、config/camera.json 内参已实测
REM  可选: config/calibration.json 的 _status=done 才算世界坐标可信
REM  结果: logs\real_detect\ 下保存标注图 + JSON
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
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
:noscript
echo [ERROR] Script not found: %SCRIPT%
pause
exit /b 1
