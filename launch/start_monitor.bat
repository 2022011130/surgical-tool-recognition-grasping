@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  手术器械抓取监控台（三路 RealSense + 真机数据 + 真机控制）
REM  硬件缺失自动降级：相机/真机未连接只显示占位
REM  真机默认只读监控，勾选「允许真机运动」后才会下发指令
REM  可选参数: --no-real 不连真机 / --no-cam 不开相机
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
set "SCRIPT=%PROJECT_ROOT%\scripts\real\monitor_app.py"

if not exist "%PY%" goto nopython
if not exist "%SCRIPT%" goto noscript

cd /d "%PROJECT_ROOT%"

echo ============================================================
echo   Grasp Monitor Console
echo ============================================================
"%PY%" -u "%SCRIPT%" %*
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
