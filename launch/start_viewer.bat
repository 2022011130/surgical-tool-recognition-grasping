@echo off
setlocal
set "PY=C:\Users\HP\Miniconda3\envs\pybullet310\python.exe"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "SCRIPT=%PROJECT_ROOT%\scripts\real\rs_viewer.py"
if not exist "%PY%" goto nopython
if not exist "%SCRIPT%" goto noscript
if "%~1"=="" (
  "%PY%" -u "%SCRIPT%" --scale 0.6
) else (
  "%PY%" -u "%SCRIPT%" %*
)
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