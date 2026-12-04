# 真机标定 SOP（最小闭环）

本文对应 `config/calibration.json` 的三份标定与残差验收。目标是让真机入口的
**fail-closed 门禁**通过；未通过时 `demo_grasp` 拒绝驱动机械臂（除非显式
`ALLOW_UNCALIBRATED=1` 降级）。

```
相机内参（已有） + 相机外参 + 桌面平面 + 基座对齐
        ↓
像素/深度 → 世界坐标 → 机械臂基座坐标
        ↓
抓取点/桌面高度/抬升判定才可信
```

## 0. 标定前检查（不接硬件也能跑）

```powershell
# 1) 标定数学自检：合成数据验证四个求解器与阈值逻辑
python scripts/real/calib_selftest.py

# 2) 真机安全链离线 dry-run（不打开 CAN/相机/不使能）
python scripts/real/real_dryrun.py

# 3) 当前标定状态（现在应为 FAIL：_status=unfilled）
python scripts/real/check_calibration.py
```

> 第 1 步失败说明公式/坐标系约定有问题，先修代码；第 2 步失败先修安全链，
> 不要进入下面的现场采集。

## 1. 相机外参（world ← camera）

**数据要求**：同一批点在"世界系"和"像素"里都有坐标。

- 世界点来源：机械臂 TCP 装尖针，依次触碰桌面上的已知标记点（标记点世界坐标
  用直尺/标定板量出，米），或相机识别固定在 TCP 上的 ArUco 得到的已知点。
- 像素：D435 彩色图里对应标记点的 `(u, v)`；有深度时一并记录（推荐，走 3D-3D SVD）。
- 建议 12–20 组，覆盖画面四角与中心；无深度时至少 6 组且不能全部共面。

**用交互采集脚本**（实时取流、点击取点、深度自动取样、逐点落盘）：

```powershell
# 方式 A：逐点在控制台输入世界坐标，再在窗口点击像素中心
python scripts/real/calib_collect_camera.py --out real_data/calib/cam_pts.npz

# 方式 B：预定义标记点坐标文件（每行 x,y,z 米），按行取用
python scripts/real/calib_collect_camera.py --points-file real_data/calib/markers.csv
```

按键：左键=取点，`z` 撤销上一点，`q` 结束。输出即 `cam_pts.npz`
（`world`/`pixels`/`depth` 三键，与解算脚本对齐）。

求解：

```powershell
python scripts/real/calib_camera_extrinsics.py --npz real_data/calib/cam_pts.npz `
    --out config/calib_camera.json
```

**验收阈值**（脚本会打印，`check_calibration.py` 会复核）：

| 指标 | 阈值 |
|---|---|
| 重投影 RMSE | ≤ 3.0 px |
| 重投影 max | ≤ 8.0 px |
| `rotation` 行列式 | ≈ -1（相机左手系；被镜像/转置会报错） |

把输出的 `rotation` / `translation` / `intrinsics` / `reprojection_*` 抄进
`config/calibration.json → camera_extrinsics`；同时把等价的 `eye/target/up`
写回 `config/camera.json`（eye=translation，up=旋转第 2 列，
target=eye+旋转第 3 列×1m）。

## 2. 桌面平面（世界系 z）

**数据要求**：相机外参完成后，把桌面区域（排除器械/托架/手）的深度反投影成
世界坐标点云，≥ 200 点。

**用交互采集脚本**（窗口点两个对角点框选桌面 ROI，按 `s` 连拍，自动反投影到
世界系并下采样落盘；外参从 `config/calibration.json`（须 done）或 `--ext-json` 读取）：

```powershell
python scripts/real/calib_collect_table.py --out real_data/calib/table.npz
# 外参临时用求解器输出文件时：
python scripts/real/calib_collect_table.py --ext-json config/calib_camera.json
```

求解：

```powershell
python scripts/real/calib_table_plane.py --points real_data/calib/table.npz `
    --out config/calib_table.json
```

**验收阈值**：

| 指标 | 阈值 |
|---|---|
| 残差 RMS | ≤ 2.0 mm |
| 倾角 | ≤ 2.0° |
| 内点比例 | ≥ 0.80 |

把输出抄进 `config/calibration.json → table`，并把 `table_height` 同步到
`SIM_TABLE_HEIGHT`（两者相差 >2mm 会给出警告）。

## 3. 基座对齐（world ← base）

**数据要求**：机械臂末端移动到 ≥6 个（建议 10 个）空间分布张开的点位；每个点位
同时记录：

- `base`：机械臂基座系下的末端坐标（读关节角做 FK，米）；
- `world`：世界系下的同一物理点（相机观测标记物，或直尺量出的已知点）。

**用交互采集脚本**（全程只读：只开 CAN 读反馈 + 相机取流，**不发任何运动指令**；
移动机械臂由操作者完成——失能状态手拖动，或另开终端用 `piper_move_joint`）：

```powershell
# 相机模式：空格采集位姿 -> 窗口点击标记物中心（外参自动换算世界坐标）
python scripts/real/calib_collect_base.py --out real_data/calib/base_world.npz

# 标记物不在 link6 原点时（如法兰下装的尖针），给 link6 系固定偏移：
python scripts/real/calib_collect_base.py --tool-offset 0 0 -0.105

# 手动模式：直尺量世界坐标、控制台输入（不需要相机与外参）
python scripts/real/calib_collect_base.py --manual --points-file real_data/calib/markers.csv
```

注意 `--tool-offset` 与世界侧观测的必须是**同一物理点**（如尖针针尖），
否则引入恒定偏移、对齐残差变大。

求解：

```powershell
python scripts/real/calib_base_alignment.py --npz real_data/calib/base_world.npz `
    --invert --out config/calib_base.json
```

**验收阈值**：

| 指标 | 阈值 |
|---|---|
| RMS | ≤ 2.0 mm |
| max | ≤ 5.0 mm |
| `det(R)` | ≈ +1（右手系） |

把 `rotation_world_from_base` / `translation_world_from_base`（以及反向字段）抄进
`config/calibration.json → base_alignment`。

> 若 max > 1mm：先检查点位是否共面/过窄、采集时机械臂是否静止、两组坐标是否
> 同一时刻。不要靠调阈值放行。

## 4. 收尾与验收

1. 把三节结果填进 `config/calibration.json`，`_status` 改为 `"done"`。
2. 运行预检，必须 PASS：

```powershell
python scripts/real/check_calibration.py
# 需要机器可读结果时：
python scripts/real/check_calibration.py --json logs/calib_check.json
```

3. 跑真机开自检（会连 CAN，但默认不做危险运动）：

```powershell
$env:REAL_GRASP_ENABLE="1"; $env:ROBOT_MODEL="piper"
python scripts/real/validate_piper_setup.py
```

4. 填写验收报告并存档：复制
   [calib_acceptance_report_template.md](calib_acceptance_report_template.md) 为
   `docs/calib_reports/YYYYMMDD_<机器人SN>.md`，把三份 .npz、解算 JSON、
   `logs/calib_check.json` 与终端日志作为附件。报告总体结论只有在第 5 节
   全部 PASS 时才能写 PASS。

4. 首次抓取：固定器械摆放、最低速度、物理急停可触达、单人操作；先跑规则
   （`GRASP_SOURCE=perception` 或 `geometry-rule`），不要直接上 BC。

## 5. 失败对照

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 重投影 RMSE 大 / 画面边缘误差大 | 像素点配错、镜头畸变、点位只集中在中心 | 重采覆盖四角的点；确认 `k1/k2`；用带深度的 SVD |
| `det(R)≈+1` | 用了右手系约定或矩阵转置 | 按脚本约定重解，不要手改符号 |
| 桌面倾角大 | 相机外参错、点云混入器械/托架 | 先修外参；点云只保留桌面区域 |
| 基座 max 大 | 点共面/过窄、读取不同步 | 拉开点位、静止采集；重新采集而非调阈值 |
| `_status` 未改 done | 忘了收尾 | 改完再跑 `check_calibration.py` |
| 真机入口仍拒绝运行 | 标定有阻塞项 | 看 `check_calibration.py` 的 `❌` 明细 |

## 6. 安全边界（标定不能替代）

- 仓库没有独立硬件急停回路；上电前确认物理急停、24V 断电方式、工作空间清场。
- `SAFETY_Z_MIN` / 关节速度 / 夹持力上限只是软件门限，必须现场复核。
- 标定通过只代表坐标可用，不代表抓取成功率；真机成功判定默认用视觉位姿跟踪
  （`REAL_TOOL_TRACKER=vision`），识别不到时输出 **UNVERIFIED**，不会算成功。
