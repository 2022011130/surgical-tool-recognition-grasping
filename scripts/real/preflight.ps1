# ================================================================
# 真机上机前一键准备脚本 — Windows PowerShell 7+
# 在 demo_grasp 启动前跑一次；失败的项会给出真实可执行的修复命令
#
# 用法：
#   .\scripts\real\preflight.ps1                   # 跑全量预检
#   .\scripts\real\preflight.ps1 -SkipCalib        # 跳过标定门禁（临时用）
#   .\scripts\real\preflight.ps1 -Json logs\preflight.json
# ================================================================

[CmdletBinding()]
param(
  [string]$Python = "python",
  [string]$Root = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
  [string]$Json,
  [switch]$SkipCalib,
  [switch]$SkipPrompts
)

$ErrorActionPreference = "Continue"
$RealDir  = Join-Path $Root "scripts\real"
$LogDir   = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host ""
Write-Host "┌──────────────────────────────────────────────────────────┐" -ForegroundColor Magenta
Write-Host "│  PiPER 真机上机前一键准备                                │" -ForegroundColor Magenta
Write-Host "└──────────────────────────────────────────────────────────┘" -ForegroundColor Magenta

# ---- 1. Python 依赖 ----
Write-Host ""
Write-Host "[1/4] Python 依赖检查" -ForegroundColor Cyan
$deps = @("numpy", "scipy", "opencv-python", "pyrealsense2", "python-can", "websockets", "pybullet")
$missing = @()
foreach ($d in $deps) {
  & $Python -c "import $($d -replace '-', '_'); print('ok')" 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Host "  ❌ $d" -ForegroundColor Red
    $missing += $d
  } else {
    Write-Host "  ✅ $d" -ForegroundColor Green
  }
}
if ($missing.Count -gt 0) {
  Write-Host ""
  Write-Host "  修复命令：pip install $($missing -join ' ')" -ForegroundColor Yellow
}

# ---- 2. 标定门禁 ----
Write-Host ""
Write-Host "[2/4] 标定门禁" -ForegroundColor Cyan
if ($SkipCalib) {
  Write-Host "  ⚠️ -SkipCalib 指定，跳过（真机入口会拒绝驱动，除非 ALLOW_UNCALIBRATED=1）" -ForegroundColor Yellow
} else {
  $calibJson = Join-Path $Root "config\calibration.json"
  if (-not (Test-Path $calibJson)) {
    Write-Host "  ❌ 缺失 config/calibration.json" -ForegroundColor Red
  } else {
    & $Python (Join-Path $RealDir "check_calibration.py") 2>&1 | ForEach-Object {
      if ($_ -match "✅" -or $_ -match "PASS") { Write-Host "  ✅ $_" -ForegroundColor Green }
      elseif ($_ -match "❌" -or $_ -match "FAIL") { Write-Host "  ❌ $_" -ForegroundColor Red }
      else { Write-Host "  $_" }
    }
    if ($LASTEXITCODE -ne 0) {
      Write-Host "  ⚠️  标定未通过；修复：python scripts/real/run_calibration.ps1" -ForegroundColor Yellow
    }
  }
}

# ---- 3. 真机健康检查（连 CAN + 相机）----
Write-Host ""
Write-Host "[3/4] 真机硬件自检" -ForegroundColor Cyan
Write-Host "  (需要 CAN 适配器 + D435 已插；不发运动指令)" -ForegroundColor DarkGray
$healthJson = if ($Json) { $Json } else { Join-Path $LogDir "healthcheck.json" }
& $Python (Join-Path $RealDir "healthcheck.py") "--json `"$healthJson`"" 2>&1 | ForEach-Object {
  if ($_ -match "✓|✅|OK") { Write-Host "  $_" -ForegroundColor Green }
  elseif ($_ -match "⚠️|warn") { Write-Host "  $_" -ForegroundColor Yellow }
  elseif ($_ -match "❌|FAIL|fail") { Write-Host "  $_" -ForegroundColor Red }
  else { Write-Host "  $_" }
}
$healthCode = $LASTEXITCODE

# ---- 4. 启动命令速查 ----
Write-Host ""
Write-Host "[4/4] 启动命令速查" -ForegroundColor Cyan
Write-Host ""
Write-Host "  # 真机 demo_grasp（设 REAL_GRASP_ENABLE=1 + ARM_BACKEND=real + ROBOT_MODEL=piper）" -ForegroundColor DarkGray
Write-Host '  $env:REAL_GRASP_ENABLE="1"'
Write-Host '  $env:ARM_BACKEND="real"'
Write-Host '  $env:ROBOT_MODEL="piper"'
Write-Host '  $env:REAL_CAMERA="1"'
Write-Host '  python demo_grasp.py'
Write-Host ""
Write-Host "  # 本地 Web 可视化（另开终端，demo_grasp 启动后再开）" -ForegroundColor DarkGray
Write-Host "  python scripts/real/dashboard.py"
Write-Host "  # 浏览器访问 http://<本机器IP>:8899/"
Write-Host ""
Write-Host "  # 真机首次抓取建议：GRASP_SOURCE=perception 或 geometry-rule（不要直接上 BC）" -ForegroundColor DarkGray

# ---- 总结 ----
Write-Host ""
Write-Host ("=" * 64) -ForegroundColor Cyan
if ($healthCode -eq 0 -and $missing.Count -eq 0) {
  Write-Host "  🟢 准备通过，可以启动 demo_grasp" -ForegroundColor Green
} else {
  Write-Host "  🔴 有阻塞项：依赖缺 $($missing.Count) 个 / 健康检查退出码 $healthCode" -ForegroundColor Red
}
Write-Host ("=" * 64) -ForegroundColor Cyan
exit $healthCode
