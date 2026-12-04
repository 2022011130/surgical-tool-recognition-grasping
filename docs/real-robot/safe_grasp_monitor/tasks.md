# 任务清单（按序执行）

## T1 监控台「跟随广播」模式
- [x] `scripts/real/monitor_app.py`
  - 新增 `WsFollower`：连 `ws://127.0.0.1:8765/`，解析 `state`/`camera`。
  - `state` → 构造 `_WsState`（joints/gripper/arm_status 等），推 `real_state`。
  - `camera` → base64 JPEG → `cv2.imdecode` → `fit_panel` → 推 `cam1`。
  - 断线 1s 重试；状态「等待抓取进程广播 / 已连接（跟随）」。
  - `MonitorApp.__init__`：`--follow-ws` 时不启动 `RealWorker`/`CameraWorker`。
  - 跟随模式下 `_real_motion`、`estop` 不发 CAN 指令，只写日志。
  - `main()` 增加 `--follow-ws`、`--ws-url`。
- [x] 新增 `launch/start_monitor_follow.bat`（双击启动跟随模式）。

## T2 真机下降高度与「抓取中不微调」
- [x] `core/grasp_pipeline.py` L242-250：
  - 真机按 `REAL_PAD_TABLE_CLEARANCE`（默认 0.004m）钳制垫底。
- [x] L281-324：真机跳过中途 x/y 残差修正、跳过闭环高度对齐，仅记录残差。

## T3 下降受阻/触底保护
- [x] `core/backend.py` `snap_joints`：`move_joints(..., verify=False)`。
- [x] `core/grasp_pipeline.py` 两段下降循环：
  - 每步记录关节，连续 6 步最大变化 <0.02° 抛「下降受阻」。
  - 每步检查镜像垫底 < `table+4mm-1.5mm` 抛「触底保护」。
  - 原仅仿真的垫底保护改为真机也执行。

## T4 抓前一次对齐判定
- [x] 闭合前真机判定：`xy_err > 10mm` 或 `垂直偏差 > 20°` → 抛错放弃，由
  `night_campaign` 统一回正；阈值支持环境变量覆盖。

## T5 文档
- [x] `docs/real-robot/overnight_2026-12-04.md` 追加 §13：根因、改动、验证结果、
  真机抓取结论与遗留问题。

## T6 验证
- [x] `py_compile` 三个改动文件（并含 2026-12-04 的 `grasp_pipeline.py` / `demo_grasp.py` 改动，均通过）。
- [x] 监控台 `--selftest --no-real --no-cam` 通过（2026-12-04，输出
      `logs/monitor_selftest.png`，状态「未连接」）。
- [x] 假广播 + `--follow-ws` 联调（2026-12-04，临时 WS 服务 8766 推 state + JPEG）：
      状态「已连接（跟随）」，相机 1 显示 `FAKE CAM 108`，见
      `logs/monitor_selftest.png`。
- [x] `can_scan` 复核 `002B` 干净、无残留 Python 进程（2026-12-04 多次运行 err=0、无关节跳变告警）。
- [x] 单把真机抓取：止血钳两次失败（J5 顶限位、可达性不足）；手术刀 14:07 成功抓起并放置到示教 A 点
      （对中 0.9mm、开度 6.5mm、稳态扭矩 0.17N·m、力闭合 True、无打滑）。失败均回零、无持续下探。
- [ ] 抓取后再 `can_scan` 复核（需真机硬件，当前已断开，留待现场）。
