# ================================================================
# 真机现场标定一键脚本 — Windows PowerShell 7+
# 对应 docs/real_calibration.md 的完整闭环
#
# 用法：
#   .\scripts\real\run_calibration.ps1                      # 按 Phase 0→4 顺序依次交互执行
#   .\scripts\real\run_calibration.ps1 -Phase 0             # 只跑预检查（无硬件也能跑）
#   .\scripts\real\run_calibration.ps1 -Phase 1             # 只跑相机外参采集+求解
#   .\scripts\real\run_calibration.ps1 -FromPhase 1         # 从 Phase 1 开始跑到收尾
#   .\scripts\real\run_calibration.ps1 -Python C:\path\python.exe
#
# 所有 Python 脚本均来自 scripts/real/，命令行参数已从源码核对。
# 脚本不发运动指令；需要移动机械臂时由操作者手动或另开终端。
# ================================================================

[CmdletBinding()]
param(
  [ValidateSet(0,1,2,3,4)]
  [int]$Phase = -1,                # -1 = 全部依次跑；0/1/2/3/4 = 只跑指定阶段
  [ValidateSet(0,1,2,3,4)]
  [int]$FromPhase = -1,            # 从指定阶段跑到 Phase 4
  [ValidateSet(0,1,2,3,4)]
  [int]$ToPhase = 4,
  [string]$Python = "python",
  [string]$Root = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
  [switch]$SkipPrompts             # 跳过"准备好了吗？"确认（流水线用）
)

$ErrorActionPreference = "Continue"

# ---------- 路径 ----------
$RealDir      = Join-Path $Root "scripts\real"
$CalibDir     = Join-Path $Root "config"
$DataDir      = Join-Path $Root "real_data\calib"
$LogDir       = Join-Path $Root "logs"
$CalibJson    = Join-Path $CalibDir "calibration.json"

New-Item -ItemType Directory -Force -Path $DataDir, $LogDir, $CalibDir | Out-Null

# ---------- 工具函数 ----------
function Invoke-Phase {
  param(
    [string]$Title,
    [scriptblock]$Body
  )
  Write-Host ""
  Write-Host ("=" * 64) -ForegroundColor Cyan
  Write-Host "  $Title" -ForegroundColor Cyan
  Write-Host ("=" * 64) -ForegroundColor Cyan
  & $Body
  return $LASTEXITCODE
}

function Run-Python {
  param(
    [string]$ScriptName,
    [string]$ArgsStr = "",
    [string]$WorkingDir = $Root
  )
  $script = Join-Path $RealDir $ScriptName
  $cmd = "$Python `"$script`" $ArgsStr"
  Write-Host "  > $cmd" -ForegroundColor DarkGray
  Push-Location $WorkingDir
  try {
    Invoke-Expression $cmd 2>&1
    $code = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($code -ne 0) {
    Write-Host "  ❌ 脚本退出码 $code" -ForegroundColor Red
  } else {
    Write-Host "  ✅ OK" -ForegroundColor Green
  }
  return $code
}

function Confirm-Go {
  param([string]$Msg = "准备好了吗？(y=继续 / n=跳过 / q=退出)")
  if ($SkipPrompts) { return "y" }
  Write-Host ""
  $ans = Read-Host "  $Msg"
  return ($ans ?? "n").ToLower()
}

function Assert-File {
  param([string]$Path, [string]$Desc)
  if (-not (Test-Path $Path)) {
    Write-Host "  ❌ 缺失：$Desc -> $Path" -ForegroundColor Red
    return $false
  }
  return $true
}

# ---------- Phase 0：离线预检查（不需要硬件） ----------
function Phase-0-PreCheck {
  Invoke-Phase "Phase 0：离线预检查（无硬件也能跑）" {
    # 0.1 标定数学自检
    Run-Python "calib_selftest.py"
    # 0.2 真机 dry-run（不碰硬件）
    Run-Python "real_dryrun.py"
    # 0.3 当前标定状态
    Run-Python "check_calibration.py"
  }
}

# ---------- Phase 1：相机外参 ----------
function Phase-1-CameraExtrinsics {
  Invoke-Phase "Phase 1：相机外参采集 + 求解" {
    Write-Host "  前置条件：PiPER 机械臂 + D435 相机已上电；桌面放 12-20 个标记点" -ForegroundColor Yellow
    $ans = Confirm-Go "开始采集相机外参？(y/n/q)"
    if ($ans -eq "q") { Write-Host "用户退出" -ForegroundColor Red; exit 1 }
    if ($ans -eq "n") { Write-Host "跳过 Phase 1"; return 0 }

    # 1.1 打开 RealSense viewer 确认画面
    Write-Host ""
    Write-Host "  建议先确认相机画面正常（另开终端执行）：" -ForegroundColor DarkGray
    Write-Host "    python scripts/real/rs_viewer.py" -ForegroundColor DarkGray
    $ans2 = Confirm-Go "相机画面 OK？开始交互采集 (y/n)"
    if ($ans2 -ne "y") { Write-Host "跳过"; return 0 }

    # 1.2 交互采集
    $outNpz = Join-Path $DataDir "cam_pts.npz"
    Run-Python "calib_collect_camera.py" "--out `"$outNpz`""
    if ($LASTEXITCODE -ne 0) { return 1 }
    Assert-File $outNpz "相机外参采集结果" | Out-Null

    # 1.3 求解外参
    $outJson = Join-Path $CalibDir "calib_camera.json"
    Run-Python "calib_camera_extrinsics.py" "--npz `"$outNpz`" --out `"$outJson`""
    if ($LASTEXITCODE -ne 0) { return 1 }
    Assert-File $outJson "相机外参求解结果" | Out-Null

    # 1.4 抄进 calibration.json（提示，不自动改——需要人确认 det(R)≈-1）
    Write-Host ""
    Write-Host "  ✋ 人工收尾：" -ForegroundColor Yellow
    Write-Host "  1) 把 config/calib_camera.json 的 rotation / translation / intrinsics / reprojection_*"
    Write-Host "     抄进 config/calibration.json → camera_extrinsics"
    Write-Host "  2) 同时把 eye/target/up 写回 config/camera.json"
    Write-Host "  3) 确认 rotation 行列式 ≈ -1（左手系）"
  }
}

# ---------- Phase 2：桌面平面 ----------
function Phase-2-Table {
  Invoke-Phase "Phase 2：桌面平面采集 + 求解" {
    # 前置：外参 JSON 必须存在
    $extJson = Join-Path $CalibDir "calib_camera.json"
    if (-not (Test-Path $extJson)) {
      Write-Host "  ❌ 缺失 Phase 1 产物 $extJson，先跑 Phase 1" -ForegroundColor Red
      return 1
    }

    Write-Host "  前置条件：Phase 1 外参已写入 calibration.json；桌面上无器械/手" -ForegroundColor Yellow
    $ans = Confirm-Go "开始采集桌面点云？(y/n/q)"
    if ($ans -eq "q") { Write-Host "用户退出"; exit 1 }
    if ($ans -eq "n") { Write-Host "跳过 Phase 2"; return 0 }

    $outNpz = Join-Path $DataDir "table.npz"
    # 优先用 calibration.json 里的外参；没有就用 --ext-json
    Run-Python "calib_collect_table.py" "--out `"$outNpz`" --ext-json `"$extJson`""
    if ($LASTEXITCODE -ne 0) { return 1 }

    $outJson = Join-Path $CalibDir "calib_table.json"
    Run-Python "calib_table_plane.py" "--points `"$outNpz`" --out `"$outJson`""
    if ($LASTEXITCODE -ne 0) { return 1 }

    Write-Host ""
    Write-Host "  ✋ 人工收尾：把 config/calib_table.json 的 table/plane/residual_rms_mm"
    Write-Host "     抄进 config/calibration.json → table；同步 table_height 到 SIM_TABLE_HEIGHT"
  }
}

# ---------- Phase 3：基座对齐 ----------
function Phase-3-Base {
  Invoke-Phase "Phase 3：基座对齐采集 + 求解" {
    Write-Host "  前置条件：Phase 2 桌面已完成；机械臂 CAN 已连接；准备 ≥10 个空间分布点位" -ForegroundColor Yellow
    Write-Host "  ⚠️  本 Phase **只读** CAN 反馈 + 相机取流，不发运动指令" -ForegroundColor Magenta
    Write-Host "      移动机械臂由操作者手拖动，或另开终端跑 piper_move_joint.py" -ForegroundColor Magenta

    $ans = Confirm-Go "开始采集基座对齐？(y/n/q)"
    if ($ans -eq "q") { Write-Host "用户退出"; exit 1 }
    if ($ans -eq "n") { Write-Host "跳过 Phase 3"; return 0 }

    $outNpz = Join-Path $DataDir "base_world.npz"
    # 默认 tool-offset=0；如 link6 装了尖针，改成实际偏移（米）
    Run-Python "calib_collect_base.py" "--out `"$outNpz`""
    if ($LASTEXITCODE -ne 0) { return 1 }

    $outJson = Join-Path $CalibDir "calib_base.json"
    # --invert：求 base ← world 的变换（世界系下观测到基座系）
    Run-Python "calib_base_alignment.py" "--npz `"$outNpz`" --invert --out `"$outJson`""
    if ($LASTEXITCODE -ne 0) { return 1 }

    Write-Host ""
    Write-Host "  ✋ 人工收尾：把 config/calib_base.json 的 rotation_world_from_base /"
    Write-Host "     translation_world_from_base 抄进 config/calibration.json → base_alignment"
  }
}

# ---------- Phase 4：收尾验收 ----------
function Phase-4-Finalize {
  Invoke-Phase "Phase 4：收尾验收" {
    Write-Host "  ✋ 人工步骤 1：改完 calibration.json 后，把 _status 字段改成 `"done`"" -ForegroundColor Yellow
    $ans = Confirm-Go "calibration.json 已改好 _status=done？(y/n)"
    if ($ans -ne "y") { Write-Host "先去改文件"; return 0 }

    # 4.1 标定门禁
    Run-Python "check_calibration.py" "--json `"$LogDir\calib_check.json`""
    if ($LASTEXITCODE -ne 0) {
      Write-Host "  ❌ 标定门禁未通过，查看上面 ❌ 明细后回去修" -ForegroundColor Red
      return 1
    }

    # 4.2 真机 setup 自检（连 CAN，但默认不做危险运动）
    Write-Host ""
    Write-Host "  设置真机环境变量（本终端内生效）..." -ForegroundColor DarkGray
    $env:REAL_GRASP_ENABLE = "1"
    $env:ROBOT_MODEL = "piper"
    Run-Python "validate_piper_setup.py"

    # 4.3 健康检查
    Run-Python "healthcheck.py" "--json `"$LogDir\healthcheck.json`""

    # 4.4 复制验收报告模板
    Write-Host ""
    Write-Host "  📝 验收报告：复制 docs/calib_acceptance_report_template.md" -ForegroundColor DarkGray
    Write-Host "     到 docs/calib_reports/YYYYMMDD_<机器人SN>.md" -ForegroundColor DarkGray
    Write-Host "     把三份 .npz、解算 JSON、logs/*.json 作为附件" -ForegroundColor DarkGray
  }
}

# ---------- 主流程 ----------
Write-Host ""
Write-Host "┌──────────────────────────────────────────────────────────┐" -ForegroundColor Magenta
Write-Host "│  PiPER 真机现场标定 SOP — 一键脚本                      │" -ForegroundColor Magenta
Write-Host "│  Root = $Root" -ForegroundColor Magenta
Write-Host "└──────────────────────────────────────────────────────────┘" -ForegroundColor Magenta
Write-Host ""

$phasesToRun = @()
if ($Phase -ge 0) {
  $phasesToRun = @($Phase)
} elseif ($FromPhase -ge 0) {
  $phasesToRun = $FromPhase..$ToPhase
} else {
  $phasesToRun = 0..4
}

$failed = @()
foreach ($p in $phasesToRun) {
  switch ($p) {
    0 { $r = Phase-0-PreCheck }
    1 { $r = Phase-1-CameraExtrinsics }
    2 { $r = Phase-2-Table }
    3 { $r = Phase-3-Base }
    4 { $r = Phase-4-Finalize }
  }
  if ($LASTEXITCODE -ne 0 -or $r -ne 0) {
    $failed += $p
    Write-Host ""
    Write-Host "  ⚠️  Phase $p 失败或用户跳过；继续下一个（手动决定）" -ForegroundColor Yellow
    $ans = Confirm-Go "继续下一 Phase？(y/n)"
    if ($ans -ne "y") { break }
  }
}

Write-Host ""
Write-Host ("=" * 64) -ForegroundColor Cyan
if ($failed.Count -eq 0) {
  Write-Host "  🟢 全部 Phase 跑完（不代表全过，看每步输出）" -ForegroundColor Green
} else {
  Write-Host "  🔴 以下 Phase 失败：$($failed -join ', ')" -ForegroundColor Red
}
Write-Host "  输出目录：$DataDir"
Write-Host "  日志目录：$LogDir"
Write-Host "  配置文件：$CalibJson"
Write-Host ("=" * 64) -ForegroundColor Cyan
