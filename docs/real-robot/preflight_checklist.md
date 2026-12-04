# 二次真机上机前核对清单（打印版）

> 按顺序勾；✅ 打钩 / ⚠️ 注意 / ❌ 阻塞。脚本跑 `.scripts\real\preflight.ps1` 自动化核对，
> 这份是**脚本覆盖不到或需要人现场判断**的部分。

---

## 0. 物理安全（任何人不能跳过）

- [ ] 物理急停按钮**能触达**（伸手能按到，没有东西挡）
- [ ] 24V 电源线**能拔**（知道断电方式）
- [ ] 工作空间**清场**（桌面无杂物、手不进工作区）
- [ ] 机械臂当前姿态**离限位边界 > 3°**（手动挪动到中间位）
- [ ] 首次抓取前**夹持力上限已确认**（现场负责人签字，默认 6N）

## 1. 依赖与安装

- [ ] `pip install websockets`（运行时广播器依赖；healthcheck 第 4 步会提示）
- [ ] `pip install python-can pyrealsense2 opencv-python numpy scipy`
- [ ] Python 版本 ≥ 3.8（项目用 3.10）
- [ ] RealSense 驱动已装（USB3 口；`rs_viewer.py` 能看到画面）

## 2. 标定门禁（**必须 PASS 才能驱动**）

```powershell
python scripts/real/check_calibration.py
```

- [ ] `_status=done`
- [ ] 相机外参：重投影 RMSE ≤ 3px，max ≤ 8px，det(R) ≈ -1
- [ ] 桌面平面：残差 RMS ≤ 2mm，倾角 ≤ 2°，内点 ≥ 0.8
- [ ] 基座对齐：RMS ≤ 2mm，max ≤ 5mm，det(R) ≈ +1
- [ ] 真机 setup 自检：`python scripts/real/validate_piper_setup.py` 全过
- [ ] 如 FAIL 需跑标定闭环：`.scripts\real\run_calibration.ps1`

## 3. CAN + 固件

- [ ] USB-CAN 适配器已插、驱动已装
- [ ] healthcheck 第 2 步：**CAN 适配器枚举 OK**（发现设备）
- [ ] healthcheck 第 2 步：**关节反馈完整**（6 轴全非 null）
- [ ] healthcheck 第 2 步：**arm_status=0 READY**（非零=未使能或报警）
  - [ ] 使能：现场按电源按钮，或另开终端跑 `piper_enable.py`

## 4. RealSense D435

- [ ] healthcheck 第 3 步：**RealSense 打开 + 取帧 OK**
- [ ] **多相机必须锁 SN**：同时接多台时设 `REAL_CAMERA_SERIAL=<SN>`（healthcheck 也认 `REAL_SERIAL`），否则直接报错
- [ ] 已确认工作相机 SN：______________（`config/camera.json` 的 `_sn` 是标定外参对应那台）
- [ ] 画面非全黑、深度有效像素 ≥80%（全黑=镜头被挡/选错设备）
- [ ] 画面对准工作台（相机位置已调好）
- [ ] 视野内有 ≥ 1 个标记物（标定外参用）

## 5. 夹爪

- [ ] healthcheck 第 5 步：**空载开合 OK**（80→10→80mm，speed=0.5）
- [ ] 装器械前：先确认空载能正常闭合（不会顶到法兰）

## 6. 运行时广播 + 可视化

- [ ] `pip install websockets` ✅（依赖检查里勾过了）
- [ ] demo_grasp 启动后**不报错**（`BROADCAST_STATE=1` 默认开）
- [ ] dashboard 本地 Web：`python scripts/real/dashboard.py` → 浏览器开 `http://<IP>:8899/`
- [ ] 小程序：填 `ws://<真机IP>:8765` → 连接

## 7. 器械与桌面布置（本次到货实测）

**实测尺寸 vs 配置对照**（`config/tools.json` + `core/tool_model.py` TOOL_SPECS_B）：

| 器械 | 实测（长×宽×厚 mm） | 配置值 | 结论 |
|---|---|---|---|
| 手术刀（3号柄+10号刀片） | 145 × 11 × 2 | 170 × 10 × 5 | 长度差 25mm；真机用感知长度，不动配置 |
| 止血钳（Kelly 弯嘴双环） | 180 × 8(轴) × 3，双环宽 70 | 179 × 8 × 7 | 长度/宽度一致；环宽是新风险点 |
| 组织镊（Adson 带齿） | 180 × 11 × 3，开口 28 | 176 × 11 × 4 | 基本一致；弹簧 V 形开口 |
| 手术剪 | 147 × 10 × 3，双环宽 53 | **无此类** | **本次不上桌**（模型未训练第 4 类） |

> 统一不锈钢材质 → 真机默认 `SEG_SOURCE=net`（RGB-D 分割网络），不走颜色分割，材质没问题。

**工具相关核对（按顺序）**：

- [ ] **剪刀不摆上桌**：seg_net 只训了 3 类，剪刀会被强行判成镊子/止血钳并给出较高置信度
- [ ] **先跑纯视觉验证**（不驱动机械臂）：
  ```powershell
  python scripts/real/real_detect.py --source net --frames 60 --out real_data/detect_tools
  ```
  - [ ] 三把工具的 `conf` 均 ≥ 0.80
  - [ ] `pos` 落在器械实体上（不是垫子/空白）
  - [ ] `length`：手术刀 ≥ 100mm，止血钳/镊子 150~180mm
  - [ ] 有一类持续低于 0.8 或位置漂 → **停止**，先建真实数据集微调（`collect_real_data.py`）
- [ ] **刀片先不装**：先用 3 号刀柄验证抓取（感知抓取点应落在滚花段），确认能抬起后再装 10 号刀片（边缘可能割伤夹爪硅胶垫）
- [ ] **镊子（28mm 弹簧开口，V 形）**：首抓看日志 `对中误差`；若 >5mm 或出现单侧接触/打滑，把**合拢端朝向机械臂基座**摆放
- [ ] **止血钳（双环宽 70mm）**：抓取点若落在环区，夹爪垫会先撞环；**环柄朝桌子外侧、轴心朝机械臂**摆放
- [ ] **不要改 `TOOL_SPECS_B` 零件尺寸**：它同时定义仿真几何，会破坏 rule 59/60、perception 59/60 基线

**桌面**：

- [ ] 绿色硅胶垫铺平、无褶皱（褶皱会被当成额外物体分割）
- [ ] 器械周围 ≥10cm 绿地，避免器械边缘与垫外桌面混色
- [ ] 避免直射灯光斑（不锈钢高光 → 深度空洞 → FAIL_NO_DEPTH）；灯放侧面 45°
- [ ] **不要用白色桌面**（IR 过曝导致大面积深度缺失）

## 8. 启动命令（复制粘贴）

```powershell
# 真机 demo_grasp（终端 A）
$env:REAL_GRASP_ENABLE="1"
$env:ARM_BACKEND="real"
$env:ROBOT_MODEL="piper"
$env:REAL_CAMERA="1"
python demo_grasp.py

# 本地可视化（终端 B）
python scripts/real/dashboard.py
```

## 9. 首次抓取策略（记住）

- **规则链路优先**：`GRASP_SOURCE=perception` 或 `geometry-rule`
- 不要直接上 BC（真机没有示教数据）
- 固定器械摆放（不要让它自己滚）
- 最低速度（如有 `PIPER_SPEED=2`）
- 单人操作，另一个人站急停按钮旁
