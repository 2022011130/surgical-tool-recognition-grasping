@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  PiPER Real Robot Launcher
REM  Project root is auto-detected from this bat location.
REM  Requires: camera aligned + CAN connected + 24V powered.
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

if not exist "%PY%" goto nopython

cd /d "%PROJECT_ROOT%"

REM ---- Real robot hard guards ----
set "REAL_GRASP_ENABLE=1"
set "ROBOT_MODEL=piper"
set "ARM_BACKEND=real"
set "SAFETY_ENABLE=1"
REM ---- Fixed devices for this cell: high camera + calibrated arm 1/3 ----
if not defined REAL_CAMERA_SERIAL set "REAL_CAMERA_SERIAL=263322070776"
if not defined PIPER_CAN_CHANNEL set "PIPER_CAN_CHANNEL=002B004A4648570220393831:0"
set "REAL_CAMERA=1"

REM ---- Validated hemostat perception and low-speed plan for this cell ----
set "SEG_SOURCE=open-vocab"
set "PERCEPTION_QUERY=hemostat"
set "GRASP_SOURCE=perception"
set "OPEN_VOCAB_BACKEND=gdino"
set "OPEN_VOCAB_MIN_SCORE=0.35"
set "OPEN_VOCAB_PIXEL_ROI=280,110,570,310"
set "OPEN_VOCAB_FINE_MASK=metal"
set "PERCEPTION_HEMOSTAT_DOUBLE_SHAFT=1"
set "PERCEPTION_Z_RANGE=0.0,0.20"
set "PERCEPTION_ROI_X=0.10,0.55"
set "PERCEPTION_ROI_Y=-0.50,0.10"
set "SIM_APPROACH_HEIGHT=0.20"
set "SIM_LIFT_HEIGHT=0.16"
set "SIM_PAD_CLEARANCE=0.003"
set "REAL_ARM_SPEED_DEG_S=1.0"
set "SAFETY_Z_MIN=0.02"
set "GRASP_ALLOW_CONSTRAINT=0"
set "GRASP_RETRY_ON_DROP=0"

REM ---- Optional overrides (uncomment to use) ----
REM set "SAFETY_Z_MIN=0.02"
REM set "GRASP_JSON_LOG=1"
REM set "VLA_PARSER=rule"
REM set "VLA_API_KEY=sk-..."
REM set "PIPER_TOUCH_TORQUE_NM=0.30"
REM set "PIPER_TORQUE_LIMIT_NM=0.65"
REM set "PIPER_GRASP_EFFORT_NM=0.50"

echo.
echo ============================================================
echo   PiPER Real Robot Launcher
echo ============================================================
echo   PROJECT_ROOT : %PROJECT_ROOT%
echo   PYTHON       : %PY%
echo   REAL_GRASP_ENABLE = %REAL_GRASP_ENABLE%
echo   ROBOT_MODEL       = %ROBOT_MODEL%
echo   ARM_BACKEND       = %ARM_BACKEND%
echo   SAFETY_ENABLE     = %SAFETY_ENABLE%
echo.
echo   Pre-check:
echo     1) Arm at home pose
echo     2) 24V powered
echo     3) USB-CAN connected
echo     4) Camera aligned to worktable
echo.
echo   In dialog type Chinese commands, e.g.:
echo     "?????"  /  "???"  /  "reset"  /  "stop"
echo ============================================================
echo.

"%PY%" -u demo_grasp.py

echo.
echo [exit] %ERRORLEVEL%
pause
exit /b

:nopython
echo [ERROR] Python not found: %PY%
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
