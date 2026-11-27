@echo off
setlocal
REM ============================================================
REM  PiPER Real Robot Launcher
REM  Project root is auto-detected from this bat location.
REM  Requires: camera aligned + CAN connected + 24V powered.
REM ============================================================

set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

if not exist "%PY%" goto nopython

cd /d "%PROJECT_ROOT%"

REM ---- Real robot hard guards ----
set "REAL_GRASP_ENABLE=1"
set "ROBOT_MODEL=piper"
set "ARM_BACKEND=real"
set "SAFETY_ENABLE=1"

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
pause
exit /b 1
