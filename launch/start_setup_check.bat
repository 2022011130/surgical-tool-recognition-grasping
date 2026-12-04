@echo off

chcp 65001 >nul

setlocal
REM ============================================================
REM  PiPER Real Robot Setup Check
REM  Run after power-on + CAN connect, before any motion.
REM  No camera required. Exit 0 = all green, 1 = FAIL items.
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

set "REAL_GRASP_ENABLE=1"
set "ROBOT_MODEL=piper"
set "VALIDATE_GRIPPER=0"

echo.
echo ============================================================
echo   PiPER Real Robot Setup Check
echo   Exit 0 = all green, 1 = FAIL items
echo ============================================================
echo.

"%PY%" -u scripts\real\validate_piper_setup.py

echo.
echo [exit] %ERRORLEVEL%
pause
exit /b

:nopython
echo [ERROR] Python not found: %PY%
echo         可设置 PYTHON_EXE=D:\path\to\python.exe 指向项目环境
pause
exit /b 1
