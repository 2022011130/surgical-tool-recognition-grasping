# 真机标定验收报告（模板）

> 用法：复制本文件为 `docs/calib_reports/YYYYMMDD_<机器人SN>.md`，按现场证据逐项填写。
> 所有 `<...>` 为待填项；`PASS/FAIL` 只能依据 `scripts/real/check_calibration.py` 与
> 三个解算脚本的实际输出，不得手填估算值。验收阈值定义见
> [real_calibration.md](real_calibration.md) 与 `core/calibration_check.py`。

## 0. 报告信息

| 项目 | 内容 |
|---|---|
| 报告编号 | `<CAL-YYYYMMDD-01>` |
| 标定日期 / 时段 | `<YYYY-MM-DD HH:MM ~ HH:MM>` |
| 机器人型号 / SN | `<PiPER / ...>` |
| 相机型号 / SN | `<D435i / ...>` |
| 固件 / SDK 版本 | `<机械臂固件、pyrealsense2、Python>` |
| 场地 / 工位 | `<实验室 / 台架编号>` |
| 代码版本 | `<git rev-parse --short HEAD>` |
| 操作者 / 复核者 | `<姓名> / <姓名>` |
| 标定文件 | `config/calibration.json`（sha256：`<...>`） |

> PowerShell 取哈希：`Get-FileHash config/calibration.json -Algorithm SHA256`

## 1. 验收结论摘要

| # | 验收项 | 关键指标 | 阈值 | 结果 | 证据 |
|---|---|---|---|---|---|
| 1 | 相机外参 | RMSE `<x.xx>` px / max `<x.xx>` px / det(R) `<±1.000>` | ≤3 / ≤8 / ≈-1 | `<PASS/FAIL>` | `<日志路径>` |
| 2 | 桌面平面 | RMS `<x.xx>` mm / 倾角 `<x.xx>`° / 内点 `<0.xx>` | ≤2 / ≤2 / ≥0.80 | `<PASS/FAIL>` | `<日志路径>` |
| 3 | 基座对齐 | RMS `<x.xx>` mm / max `<x.xx>` mm / det(R) `<±1.000>` | ≤2 / ≤5 / ≈+1 | `<PASS/FAIL>` | `<日志路径>` |
| 4 | 完整性门禁 | `_status` / `check_calibration.py` 退出码 | `done` / 0 | `<PASS/FAIL>` | `<日志路径>` |
| 5 | 离线自检 | `calib_selftest.py` 通过项 | 5/5 | `<PASS/FAIL>` | `<日志路径>` |

**总体结论：`<PASS / FAIL>`**（仅当 1–5 全部 PASS 才能填 PASS）

## 2. 相机外参（world ← camera）

### 2.1 采集记录

| 项目 | 内容 |
|---|---|
| 采集方式 | `<交互点击 / points-file / 机械臂尖针>` |
| 采集命令 | `python scripts/real/calib_collect_camera.py ...` |
| 原始数据 | `real_data/calib/cam_pts.npz`（sha256：`<...>`） |
| 点数 / 是否含深度 | `<N>` / `<是/否>` |
| 覆盖说明 | `<画面四角+中心，简述点位分布>` |
| 求解命令 | `python scripts/real/calib_camera_extrinsics.py --npz ...` |
| 解算输出 | `config/calib_camera.json`（sha256：`<...>`） |

### 2.2 解算结果

| 字段 | 实测值 | 阈值 | 判定 |
|---|---|---|---|
| 重投影 RMSE | `<x.xx>` px | ≤3.0 px | `<PASS/FAIL>` |
| 重投影 max | `<x.xx>` px | ≤8.0 px | `<PASS/FAIL>` |
| `det(rotation)` | `<±1.0000>` | -1 ± 0.01 | `<PASS/FAIL>` |
| `translation`（m） | `(<x.xx>, <x.xx>, <x.xx>)` | — | — |
| 内参 fx / fy (px) | `<x.xx>` / `<x.xx>` | >0 | `<PASS/FAIL>` |

**判定：`<PASS/FAIL>`**；备注：`<例如边缘点误差偏大，已重采四角>`

## 3. 桌面平面

### 3.1 采集记录

| 项目 | 内容 |
|---|---|
| 采集命令 | `python scripts/real/calib_collect_table.py ...` |
| 外参来源 | `<config/calibration.json / --ext-json 文件>` |
| 原始点云 | `real_data/calib/table.npz`（点数 `<N>`，sha256：`<...>`） |
| ROI / 排除物 | `<框选范围；已排除器械/托架/手>` |

### 3.2 解算结果

| 字段 | 实测值 | 阈值 | 判定 |
|---|---|---|---|
| `table_height` | `<0.xxx>` m | 与实测一致 | `<PASS/FAIL>` |
| 残差 RMS | `<x.xx>` mm | ≤2.0 mm | `<PASS/FAIL>` |
| 倾角 | `<x.xx>`° | ≤2.0° | `<PASS/FAIL>` |
| 内点比例 | `<0.xx>` | ≥0.80 | `<PASS/FAIL>` |
| 与 `SIM_TABLE_HEIGHT` 差 | `<x.xx>` mm | ≤2 mm（警告项） | `<PASS/WARN>` |

**判定：`<PASS/FAIL>`**；备注：`<...>`

## 4. 基座对齐（world ← base）

### 4.1 采集记录

| 项目 | 内容 |
|---|---|
| 采集命令 | `python scripts/real/calib_collect_base.py ...` |
| 模式 | `<相机点击 / --manual>` |
| 标记点偏移 `--tool-offset` | `(<x>, <y>, <z>)` m |
| 点对数 / 空间分布 | `<N>` / `<是否共面：否，简述>` |
| 原始数据 | `real_data/calib/base_world.npz`（sha256：`<...>`） |
| 求解命令 | `python scripts/real/calib_base_alignment.py --npz ... --invert` |
| 解算输出 | `config/calib_base.json`（sha256：`<...>`） |

### 4.2 解算结果

| 字段 | 实测值 | 阈值 | 判定 |
|---|---|---|---|
| RMS | `<x.xx>` mm | ≤2.0 mm | `<PASS/FAIL>` |
| max | `<x.xx>` mm | ≤5.0 mm | `<PASS/FAIL>` |
| `det(rotation)` | `<±1.0000>` | +1 ± 0.01 | `<PASS/FAIL>` |
| `translation`（m） | `(<x.xx>, <x.xx>, <x.xx>)` | — | — |
| 最大误差点编号 | `<#k>` | — | 供复核 |

**判定：`<PASS/FAIL>`**；备注：`<max 偏大时写明是重采还是检查采集同步>`

## 5. 综合预检

| 检查 | 命令 | 结果 | 证据 |
|---|---|---|---|
| 标定数学自检 | `python scripts/real/calib_selftest.py` | `<PASS>`（5/5） | `<日志路径>` |
| 标定门禁 | `python scripts/real/check_calibration.py --json logs/calib_check.json` | `<PASS>`/退出码 `<0>` | `logs/calib_check.json` |
| 真机开自检 | `python scripts/real/validate_piper_setup.py` | `<PASS>`（第 8 节） | `<日志路径>` |
| 安全链 dry-run | `python scripts/real/real_dryrun.py` | `<PASS>` | `<日志路径>` |

## 6. 异常与处理记录

| # | 现象 | 根因 | 处理 | 是否复测通过 |
|---|---|---|---|---|
| 1 | `<深度空洞导致点未记录>` | `<反光/距离>` | `<换哑光标记/重采>` | `<是/否>` |
| 2 | `<基座 max 超 5mm>` | `<点位共面>` | `<拉开点位重采>` | `<是/否>` |

> 任何一项由 FAIL 改为 PASS，必须写明重采/重解过程，不允许只改阈值。

## 7. 安全与使用边界确认

- [ ] 物理急停可触达，24V 断电方式已确认
- [ ] 工作空间已清场，无人员进入机械臂运动范围
- [ ] 首次运行使用低速/低加速度，单人操作
- [ ] 夹持力上限已由现场负责人确认（不是仅用仿真默认 6N/12N）
- [ ] 已知限制已告知：分割网络域差、无 F/T、无独立硬件急停回路

## 8. 签署与附件

| 角色 | 姓名 | 日期 | 签字 |
|---|---|---|---|
| 操作者 | `<...>` | `<YYYY-MM-DD>` | |
| 复核者 | `<...>` | `<YYYY-MM-DD>` | |
| 现场负责人 | `<...>` | `<YYYY-MM-DD>` | |

附件清单：

- [ ] `config/calibration.json`（已 `_status=done`）
- [ ] 三份 `.npz` 原始数据 + 解算输出 JSON
- [ ] `logs/calib_check.json`
- [ ] 采集与解算终端日志
- [ ] `<现场照片：标记点布置/相机视角>`
