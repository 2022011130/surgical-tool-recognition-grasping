@echo off
chcp 65001 >nul
title Surgical Grasp Demo - Dual View
cd /d "%~dp0"
echo ============================================
echo  手术工具抓取演示 - 双视角 + 实时追踪
echo  Python 环境: pybullet310 (Python 3.10)
echo ============================================
echo.
echo 操作说明:
echo   - G 键: 执行抓取
echo   - R 键: 重置
echo   - 关闭 cv2 窗口退出
echo.
echo 正在启动...
echo.
set __COMPAT_LAYER=Win8RTM
"C:\Users\HP\Miniconda3\envs\pybullet310\python.exe" surgical_grasp.py
echo.
echo ============================================
echo 程序已退出。按任意键关闭窗口。
pause >nul
