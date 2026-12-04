@echo off
chcp 65001 >nul
setlocal
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"

set "PY="
if defined PYTHON_EXE set "PY=%PYTHON_EXE%"
if not defined PY if exist "%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe" set "PY=%USERPROFILE%\Miniconda3\envs\pybullet310\python.exe"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ERROR] 未找到 Python，请先设置 PYTHON_EXE
    pause
    exit /b 1
)

if not defined CAM_SN set "CAM_SN=263322070776"

cd /d "%PROJECT_ROOT%"
echo ============================================================
echo  相机外参采集（标定第 1 步）
echo  相机 SN: %CAM_SN%
echo  每个点：输入世界坐标 x y z（米）回车，然后在窗口点该点像素中心
echo  采 12~20 点后按 q 结束；窗口里 z=撤销上一点
echo ============================================================
echo.
"%PY%" -u scripts\real\calib_collect_camera.py --sn %CAM_SN% --out real_data\calib\cam_pts.npz
echo.
echo 采集结束。下一步（求解外参）：
echo   "%PY%" scripts\real\calib_camera_extrinsics.py --npz real_data\calib\cam_pts.npz --out config\calib_camera.json
pause
