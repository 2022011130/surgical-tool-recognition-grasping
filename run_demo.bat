@echo off
chcp 65001 >nul
title 手术工具抓取演示
cd /d "d:\robot_project\pybullet_grasp\pybullet_ur5_robotiq"
set __COMPAT_LAYER=Win8RTM
set __GL_SHADER_DISK_CACHE=0
set CUDA_CACHE_DISABLE=1
echo ========================================
echo   手术工具抓取演示程序
echo ========================================
echo.
echo 正在启动...
echo.
C:\Users\HP\Miniconda3\envs\pybullet310\python.exe demo_grasp.py
echo.
echo 程序已退出
pause
