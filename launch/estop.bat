@echo off
chcp 65001 >nul
setlocal
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

set "PY="
if defined PYTHON_EXE set "PY=%PYTHON_EXE%"
if not defined PY if exist "%USERPROFILE%\Miniconda3\envs\pybullet310\pythonw.exe" set "PY=%USERPROFILE%\Miniconda3\envs\pybullet310\pythonw.exe"
if not defined PY if exist "%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe" set "PY=%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe"
if not defined PY (
    where pythonw >nul 2>nul && set "PY=pythonw"
)
if not defined PY (
    echo [ERROR] 未找到 Python，请先设置 PYTHON_EXE
    pause
    exit /b 1
)

start "" "%PY%" "%PROJECT_ROOT%\scripts\real\estop_button.py"
exit /b 0
