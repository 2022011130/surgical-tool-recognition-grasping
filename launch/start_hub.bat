@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  手术器械抓取 · 控制中心（统一启动枢纽）
REM  把所有小程序集中到一个窗口，点哪个开哪个
REM  用法: 双击即开；可选参数透传给 launcher_hub.py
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
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
:noscript
echo [ERROR] Script not found: %SCRIPT%
pause
exit /b 1
