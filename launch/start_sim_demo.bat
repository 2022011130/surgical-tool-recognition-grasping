@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  Simulation GUI demo launcher (PyBullet visible window)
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
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
