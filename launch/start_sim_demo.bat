@echo off
setlocal
REM ============================================================
REM  Simulation GUI demo launcher (PyBullet visible window)
REM ============================================================
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
if not exist "%PY%" goto nopython
cd /d "%PROJECT_ROOT%"
set "AUTO_GRASP=1"
set "DEMO_GUI=1"
set "PYTHONUTF8=1"
echo.
echo ============================================================
echo   Simulation Grasp Demo  (PyBullet GUI)
echo   Keys: 1/2/3 select tool, G grasp, R reset, V reset view
echo   Mouse: left-drag rotate, ctrl-drag pan, wheel zoom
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
