@echo off
setlocal
REM ============================================================
REM  手术器械抓取 · 控制中心（统一启动枢纽）
REM  把所有小程序集中到一个窗口，点哪个开哪个
REM  用法: 双击即开；可选参数透传给 launcher_hub.py
REM ============================================================
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "SCRIPT=%PROJECT_ROOT%\scripts\launcher_hub.py"

if not exist "%PY%" goto nopython
if not exist "%SCRIPT%" goto noscript

cd /d "%PROJECT_ROOT%"
set "PYTHONUTF8=1"

echo ============================================================
echo   Grasp Control Hub
echo ============================================================
"%PY%" -u "%SCRIPT%" %*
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
