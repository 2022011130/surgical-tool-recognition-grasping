@echo off
setlocal
REM ============================================================
REM  PiPER Real Robot Setup Check
REM  Run after power-on + CAN connect, before any motion.
REM  No camera required. Exit 0 = all green, 1 = FAIL items.
REM ============================================================

set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

if not exist "%PY%" goto nopython

cd /d "%PROJECT_ROOT%"

set "REAL_GRASP_ENABLE=1"
set "ROBOT_MODEL=piper"

echo.
echo ============================================================
echo   PiPER Real Robot Setup Check
echo   Exit 0 = all green, 1 = FAIL items
echo ============================================================
echo.

"%PY%" -u real_data\validate_piper_setup.py

echo.
echo [exit] %ERRORLEVEL%
pause
exit /b

:nopython
echo [ERROR] Python not found: %PY%
pause
exit /b 1
