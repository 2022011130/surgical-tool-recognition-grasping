@echo off
chcp 65001 >nul
title PyBullet UR5 Robotiq Demo
cd /d "%~dp0"
echo ============================================
echo  PyBullet UR5 + Robotiq 抓取仿真演示
echo  Python 环境: pybullet310 (Python 3.10)
echo ============================================
echo.
echo 正在启动...
echo.
set __COMPAT_LAYER=Win8RTM
"C:\Users\HP\Miniconda3\envs\pybullet310\python.exe" main.py
echo.
echo ============================================
echo 程序已退出。按任意键关闭窗口。
pause >nul
