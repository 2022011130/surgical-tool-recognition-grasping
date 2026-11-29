@echo off
chcp 65001 >nul
title 手术工具抓取演示
cd /d "%~dp0"
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)
set __COMPAT_LAYER=Win8RTM
set __GL_SHADER_DISK_CACHE=0
set CUDA_CACHE_DISABLE=1
echo ========================================
echo   手术工具抓取演示程序
echo ========================================
echo.
echo 正在启动...
echo.
"%PY%" demo_grasp.py
echo.
echo 程序已退出
pause
