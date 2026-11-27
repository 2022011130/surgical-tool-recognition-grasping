# 项目代码结构说明

> 用途：把本文件连同仓库一起交给外部模型/同事，快速理解整个项目。
> 截止日期：2026-11-24。所有指标为本仓库脚本实测。

---

## 0. 一句话概括

PyBullet 中的 **UR5 + Robotiq 二指夹爪**，对三类手术器械（手术刀 scalpel / 止血钳 hemostat / 镊子 forceps）
做 **RGB-D 感知 → 3D 位姿 → 抓取点生成 → IK 运动 → 夹持 → 抬升 → 纯物理验收**。
当前是**全仿真**（合成相机、合成器械、合成数据），规划中的下一步是真实相机、手眼标定、真机 UR5、灵巧手。

**技术栈**：Python 3.10（conda 环境 `pybullet310`）、PyBullet、PyTorch(CPU)、OpenCV、NumPy。
**运行入口**：`demo_grasp.py`（主程序）；`scripts/` 下为数据采集/训练/标定/评估/诊断工具。

---

## 1. 目录树（源码与配置）

```text
pybullet_ur5_robotiq/
├─ demo_grasp.py               主程序（约 1500 行）：GUI/自动模式、抓取全流程、验收、重试
├─ core/                       算法与设备抽象
│  ├─ config.py                仿真空间/物性参数（SimConfig，全部 SIM_* 环境变量）
│  ├─ camera.py                相机参数（内外参、畸变）与投影工具
│  ├─ perception.py            RGB-D 采集、域随机化、分割检测、位姿估计
│  ├─ seg_net.py               分割网络（4 类 U-Net）与推理/双权重融合
│  ├─ grasp_net.py             抓取网络（质量图/角度/开度）与坐标换算
│  ├─ grasp_api.py             夹爪抽象：GraspParam + Gripper 基类 + Robotiq85/140
│  ├─ robot.py                 机械臂抽象：UR5 + 夹爪的关节控制/IK 封装
│  ├─ tool_model.py            三类器械的几何/质量/质心/刚体创建
│  ├─ safety.py                安全层：软限幅（夹持力）与硬停机（异常接触/速度/高度）
│  └─ real_data.py             真实数据单帧格式定义与强校验（为真机准备）
├─ scripts/                    12 个可执行工具（见第 6 节）
├─ tests/test_smoke.py         21 项单元测试
├─ config/camera.json          相机配置（缺失时使用内置默认）
├─ urdf/                       UR5、Robotiq 85/140 及其组合 URDF（5 个）
├─ docs/                       CONFIG.md、FILES.md、改进计划、PPT 总结、本文件
└─ data/                       权重、训练集、标定表、失败样本（见第 5 节）
```

---

## 2. 核心模块详解

### 2.1 `core/config.py` — 仿真参数

- `SimConfig`：桌面尺寸/高度、托架、趋近/抬升高度、步进数、夹爪/桌面/器械的摩擦与接触参数、
  相机/工具档位相关常量。全部可用 `SIM_*` 环境变量覆盖（完整表见 `docs/CONFIG.md`）。
- `_env_float(name, default)`：环境变量读取工具。

### 2.2 `core/camera.py` — 相机模型

- `load(path=None)`：读 `config/camera.json`（可用 `CAMERA_CONFIG` 指定），返回 `(CFG, SOURCE)`；缺省内置值 640×480。
- 模块级常量：`EYE / TARGET / UP / FOV_Y / WIDTH / HEIGHT / NEAR / FAR`。
- `focal(width, height)` / `intrinsics(width, height)`：由 FOV 与分辨率推内参。
- `undistort(rgb, depth=None)`：按配置的畸变系数去畸变。
- 注意：当前**没有真实相机驱动**，`capture()` 在 `perception.py` 中由 PyBullet 渲染实现。

### 2.3 `core/perception.py` — 感知主模块

| API | 作用 |
|---|---|
| `capture()` | 用 PyBullet 渲染一帧，返回 `rgb(uint8 HxWx3)`、`depth(float32 米)`；含相机基向量与视图矩阵 |
| `domain_randomize(rgb, depth, rng)` | 仿真域随机化：深度噪声/空洞、RGB 噪声、亮度/对比度/伽马/色温、径向畸变、金属高光斑（`SIM_DOMAIN_RAND=1` 开启） |
| `project(points)` / `backproject(uu, vv, zz)` | 世界↔像素互转（用 `camera.intrinsics`） |
| `set_robot(robot_id)` / `_robot_mask()` | 生成机械臂自身遮挡掩码，避免把夹爪当器械 |
| `detect_tools(source=None)` | **核心检测入口**。返回 `{tool_type: {pos, yaw, mask, conf, pixels...}}` |
| `_pose_from_mask(mask, depth, min_px)` | 掩码 → 3D 位姿（PCA 主轴 + 深度中值 + 平面投影） |
| `_z_gate(depth)` | 按高度带过滤（只保留桌面附近的点） |
| `_component_blobs(mask, min_area)` | 连通域拆分与面积过滤 |

`detect_tools` 的三条来源（`SEG_SOURCE`）：

1. `color`（仿真默认）：HSV 色标分割，按器械区分色分类，最稳。
2. `net`：`seg_net.infer_ensemble()` 输出类别图（0 背景/1 刀/2 钳/3 镊）。
3. `net-color`：网络为主、颜色兜底。

网络路径的后处理（本轮新增）：
- **多类粘连拆分**：连通域同时满足「长轴 >0.20 m / 多类各占 >15% 面积 / 面积 >300」时拆分；
  拆分后 `min_area=20`，类别投票阈值 0.10。
- **关节/掩码清理**：`_clean()` 形态学去噪，`_component_blobs()` 过滤小噪点。

### 2.4 `core/seg_net.py` — 分割网络

- `SegNet(width=16)`：3 次下采样 + 跳连上采样的 4 类 U-Net（4 通道输入 = RGB3 + 深度1）。
  `width=16` 与原版权重**逐层等价**；`width=32` 容量约 0.7M。
- `preprocess(rgb, depth)`：裁 256×256 区域（`CROP_X0/CROP_Y0` 来自抓取网络常量）+ 归一化。
- `infer(model, rgb, depth, with_conf=False)`：单模型推理，返回类别图（可选置信度）。
- `infer_ensemble(rgb, depth, with_conf=False, metal_weight=0.4)`：**默认权重与金属域权重 logits 加权融合**
  （默认:金属 = 6:4）；金属权重文件缺失时自动退化为单权重。
- `_cached_load(path)` / `_width_from_state(sd)`：权重缓存 + 从 `state_dict` 自动推断网络宽度（新旧权重都能加载）。
- `save_model` / `load_model`：保存/加载（默认路径 `data/seg_net/seg_net_b.pt`，可被 `SEG_MODEL_PATH` 覆盖）。

### 2.5 `core/grasp_net.py` — 抓取网络

- `GraspNet`：输入 256×256 深度（+可选掩码），输出抓取质量热图、抓取角、开度（`split_output(raw)` 拆分）。
- `preprocess_depth(depth_full)`：全图 → 网络输入（裁剪 + 归一化）。
- `to_net_pixel(u, v)` / `to_full_pixel(u, v)`：全图↔网络坐标。
- `image_yaw_to_world(u_full, v_full, phi, z_world, step=8.0)`：图像角 → 世界偏航角。
- `encode_targets(items)`：训练标签编码（质量图 + 角度 + 开度）。
- `infer_candidates(model, depth_full, mask_full=None, prior_fn=None, ...)`：推理出候选抓取点列表；
  `prior_fn` 可注入标定先验（`demo_grasp._make_calib_prior`）。
- `infer(...)`：取最佳候选的便捷封装。
- 常量：`MODEL_PATH`、`CROP_X0/CROP_Y0/NET_W/NET_H`（**抓取网络与分割网络共用同一裁剪常量**）。

> 重要耦合：抓取网络输入是固定 256 裁剪。改变相机分辨率或视野会同时改变两个网络的输入分布，
> 这也是「提高分割分辨率」方案被否决的原因。

### 2.6 `core/grasp_api.py` — 夹爪抽象（灵巧手接入点）

- `GraspParam`：7 维抓取参数 `(x, y, z, roll, pitch, yaw, width)`，**假设两指平行夹爪**（`width` 为两垫开度）。
- `Gripper(ABC)`：统一接口（开度命令、闭合、接触查询等）。
- `_RobotiqBase`：两指夹爪公共实现；`Robotiq85Gripper` / `Robotiq140Gripper` 为两个具体型号适配器。
- 140 的开度公式按 URDF 几何反推（`asin_scale=0.191`、`angle_max=0.70`），**未真机标定**。
- 灵巧手接入方式：**新增一个 Gripper 子类 + 扩展 GraspParam**，不需要改算法主体。

### 2.7 `core/robot.py` — 机械臂抽象

- `RobotBase`：UR5 关节控制（位置/速度）、简单 IK、夹爪命令转发；`_make_gripper(model)` 按型号创建 85/140。
- `UR5Robotiq85(RobotBase)`：UR5 + Robotiq 85 组合。
- `UR5Robotiq140(UR5Robotiq85)`：继承并覆盖夹爪参数、`joint_signs`（140 从动关节轴向与 85 相反）。
- 当前全部基于 PyBullet 仿真接口，**没有真机驱动（RTDE/ROS2）**。

### 2.8 `core/tool_model.py` — 器械模型

- 三类器械由「盒子/圆柱/胶囊」等部件拼成，每个部件有尺寸、局部位姿、颜色（或金属灰）。
- 关键函数：
  - `tool_bounds(spec)` / `tool_spans(spec)`：包围盒与长轴范围
  - `tool_center_local(spec)`：几何中心
  - **`tool_com_local(spec)`**：质量加权质心（按部件体积比例分配质量）
  - **`tool_com_norm(spec)`**：质心沿长轴归一化位置 s∈[0,1]（0=最小 x 端）
  - `random_metal_colors(spec, rng, ...)`：金属灰材质随机化（银色域训练用）
  - `create_body(spec, pos, yaw, colors)`：在 PyBullet 中创建刚体
  - `apply_dynamics(tid, lateral_friction, n_links)`：设置摩擦/接触参数
- 实测质心：手术刀 s=0.378、止血钳 0.456、镊子 0.472。
- 注意：**质心目前不参与抓取决策**；启用前需先解决器械 180° 方向歧义。

### 2.9 `core/safety.py` — 安全层

- `SafetyLimits`：夹持法向力上限（默认 40N）、异常接触力上限（80N）、关节角速度上限（6 rad/s）、末端最低高度（0.02m）。
- `SafetyMonitor`：软限幅（停止继续闭合）与硬停机（`FAIL_SAFETY`），由 `SAFETY_ENABLE` 总开关控制（默认关闭）。
- 真机时需要把输入源换成真实力矩/力传感器，并接入急停。

### 2.10 `core/real_data.py` — 真实数据格式（真机准备）

单帧 `.npz` 结构：

| 字段 | 类型/形状 | 说明 |
|---|---|---|
| `rgb` | `uint8 (H,W,3)` | 彩色图 |
| `depth` | `float32 (H,W)` | 米制深度，无效像素填 0，非负 |
| `mask` | `uint8 (H,W)` | 0 背景 / 1 手术刀 / 2 止血钳 / 3 镊子 |
| `pose`（可选） | `float32 (4,4)` | 器械在世界系的位姿 |
| `meta`（可选） | JSON 字符串 | 相机、时间戳、备注等 |

- `validate_frame(rgb, depth, mask, pose=None)`：强校验（dtype/尺寸/类别号/非负深度）
- `save_frame(path, ...)` / `load_frame(path)`

### 2.11 `demo_grasp.py` — 主程序

两种模式：
- **GUI 模式**：`InputDialog` 键盘控制（选择器械、触发抓取、调整参数）
- **无头模式**：`AUTO_GRASP=1` + `TARGET_TOOL=scalpel|hemostat|forceps`，全自动

关键函数（按流程）：

| 阶段 | 函数 |
|---|---|
| 场景 | `create_tool`、`rest_position`、`spawn_random_tools`、`find_tool_by_name` |
| 感知 | `perceive_scene(tools)` → `perception.detect_tools()` |
| 抓取点 | `predict_grasp_params(tool_id, tool_type, source, perceived)`；网络路径用 `_grasp_net()`、`_make_calib_prior()`、`_refine_network_candidate()` |
| 运动 | `ik_solve_simple`、`step_to_joints`、`move_to_joints` |
| 夹持 | `grip_position_control`、`grip_safety_limited`、`opening_to_grip_len` |
| 验收 | `contact_report`、`descent_contact_debug`、抬升过程中采样角速度（输出「抬升倾角/峰值角速度」） |
| 重试 | `retry_alt_points`（备用抓取点）、`GRASP_RETRY_ON_DROP`（掉落重抓） |
| 安全 | `safety_gate`、`SafetyStop` |
| 学习 | `_record_failure` → `data/fail_buffer`（配合 `scripts/online_learn.py` 微调） |

验收结论：`PASS` / `FAIL_SLIP`（打滑）/ `FAIL_DROP`（掉落）/ `FAIL_SAFETY` / `FAIL_VISION` / `FAIL_IK`。
验收必须 `GRASP_ALLOW_CONSTRAINT=0`（禁止兜底约束救回，纯物理判定）。

---

## 3. 数据流（一次抓取）

```text
detect_tools() ──► 目标器械 pos/yaw/mask
        │
        ├─ SEG_SOURCE=color → HSV 色标
        └─ SEG_SOURCE=net  → seg_net.infer_ensemble(默认:金属=6:4) → 类别图 → 连通域/拆分 → 位姿
        │
predict_grasp_params()
        ├─ GRASP_SOURCE=network     → grasp_net.infer_candidates(+标定先验) → 候选 (u,v,yaw,width,score)
        ├─ GRASP_SOURCE=perception  → 由检测掩码/深度推抓取点
        └─ GRASP_SOURCE=geometry-rule → 端部限位规则
        │
ik_solve_simple() → move_to_joints() 趋近/下降 → 闭合夹爪 → 抬升 → contact_report() 验收
        │
失败 → _record_failure() 存 fail_buffer；可选 GRASP_RETRY_ON_DROP / retry_alt_points
```

---

## 4. 训练与数据管线

```text
collect_seg_data.py  → data/seg_net_b (600 帧) / data/seg_net_b_metal (400 帧)  # 每帧 rgb/depth/mask 256×256
        ↓ train_seg_net.py（Dice + CE，类别权重）→ data/seg_net/seg_net_b.pt
collect_grasp_data.py → data/grasp_net_region(_b) (各 300 帧)
        ↓ train_grasp_net.py（质量图 + 角度 + 开度回归）→ data/grasp_net/grasp_net_b.pt
calibrate_grasp_quality.py（物理试抓扫描）→ data/grasp_quality_calib_b.json（标定先验）
online_learn.py（读取 fail_buffer 微调）→ 新权重（默认另存，不覆盖）
```

标签来源是**仿真真值**（几何/物理计算），属于**监督学习**，不是强化学习或示教。

---

## 5. 数据与权重清单（`data/`）

| 路径 | 内容 |
|---|---|
| `data/grasp_net/grasp_net.pt` | A 档抓取网络权重 |
| `data/grasp_net/grasp_net_b.pt` | **B 档默认**抓取网络权重 |
| `data/seg_net/seg_net.pt` | A 档分割网络权重 |
| `data/seg_net/seg_net_b.pt` | **B 档默认**分割权重（含 demo 自适应训练成果） |
| `data/seg_net/seg_net_b_metal.pt` | 金属域分割权重（ensemble 的第二分支） |
| `data/seg_net/seg_net_b_w32.pt` | 容量翻倍（w=32）实验权重，**已训练产出、尚未评估** |
| `data/seg_net/*.npz` | 800 帧分割训练数据 |
| `data/seg_net_b/*.npz` | 600 帧（B 档配色域） |
| `data/seg_net_b_metal/*.npz` | 400 帧（金属灰域） |
| `data/grasp_net_region*/*.npz` | 抓取网络训练数据（各 300 帧） |
| `data/grasp_quality_calib_a.json` / `_b.json` | 物理试抓标定表（A/B 档） |
| `data/fail_buffer/*.npz` | 失败抓取样本（当前 56 条，历史保留，勿污染） |

---

## 6. 脚本清单（`scripts/`）

| 脚本 | 作用 |
|---|---|
| `collect_seg_data.py` | 采集分割训练数据；`build_env / spawn_tools / project_tool_mask / labels_for` 也可被评测脚本复用 |
| `train_seg_net.py` | 训练分割网络；`--data/--extra/--epochs/--width/--init/--out/--force` |
| `eval_seg_net.py` | 评估分割：IoU/分类率/定位误差；`--metal-tools` 切金属域 |
| `collect_grasp_data.py` | 采集抓取训练数据（可行性/质量标签） |
| `train_grasp_net.py` | 训练抓取网络；`--force` 保护 |
| `eval_grasp_net.py` | 评估抓取网络（角度/开度误差） |
| `calibrate_grasp_quality.py` | 物理试抓扫描生成质量标定表；`--force` 保护 |
| `online_learn.py` | 用 `fail_buffer` 微调抓取网络（默认另存不覆盖） |
| `diag_deploy.py` | 部署场景下的感知缺检率诊断（当前 6.7%） |
| `diag_e2e.py` | 端到端多器械/多来源回归（子进程跑 `demo_grasp.py`，分类失败原因） |
| `diag_safety.py` | 安全层三用例（默认关闭/异常接触硬停机/夹持力软限幅） |
| `offline_infer.py` | 对**真实 RGB-D 文件**做离线推理（验证真机数据格式） |

所有脚本统一在文件头做 `sys.path` 注入，可直接 `python scripts/xxx.py` 运行。

---

## 7. 环境变量总表（常用）

### 运行模式
`TOOL_MODEL`(b/a)、`GRIPPER_MODEL`(85/140)、`AUTO_GRASP`、`DEMO_DIRECT`、`TARGET_TOOL`、
`GRASP_SOURCE`(network/perception/geometry-rule)、`SEG_SOURCE`(color/net/net-color)、
`GRASP_SEED`、`GRASP_ALLOW_CONSTRAINT`（验收用 0）、`GRASP_RETRY_ON_DROP`、
`FORCE_CLOSE_MIN`、`GRASP_CLOSE_SCALE`、`ONLINE_LEARN`

### 模型与数据路径
`GRASP_MODEL_PATH`、`SEG_MODEL_PATH`、`CAMERA_CONFIG`

### 域随机化
`SIM_DOMAIN_RAND`、`SIM_DOMAIN_SEED`、`SIM_METAL_TOOLS`

### 安全
`SAFETY_ENABLE`、`SAFETY_MAX_GRIP_FORCE`、`SAFETY_MAX_CONTACT_FORCE`、
`SAFETY_MAX_JOINT_SPEED`、`SAFETY_Z_MIN`

### 仿真空间/物性
`SIM_TABLE_*`、`SIM_REST_*`、`SIM_APPROACH_HEIGHT`、`SIM_LIFT_HEIGHT`、`SIM_GRASP_STEPS`、
`SIM_PAD_CLEARANCE`、`SIM_FINGER_*`、`SIM_TOOL_*`（完整表见 `docs/CONFIG.md`）

### 默认值
`SEG_SOURCE=color`、`GRASP_SOURCE=network`、`TOOL_MODEL=b`、`GRIPPER_MODEL=85`、`SAFETY_ENABLE=0`

---

## 8. 测试与回归现状

| 项目 | 结果 |
|---|---|
| `tests/test_smoke.py`（21 项） | **21/21 通过** |
| `diag_e2e --pure-only --seed-base 1`（3 器械） | **3/3 纯物理成功** |
| `diag_e2e --pure-only --repeat 2`（随机摆放 6 次） | **6/6 成功** |
| `diag_deploy --scenes 20`（部署场景） | 缺检 **6.7%**；手术刀 100%、止血钳 100%、镊子 80% |
| 金属域分割（单独跑） | IoU 0.881、检出 90%、分类 85%、定位均值 32mm（不可投产） |

---

## 9. 代码约定与易踩坑

1. **本机 OpenBLAS 崩溃**：避免对 float32 用 `np.cov` / `@` 矩阵乘；本项目现有代码用逐元素点积。
   新代码若需 PCA/矩阵运算，先转 float64 或手写解析解。
2. **默认行为不能破坏**：新功能默认关闭或仅记录，不改变 PASS/FAIL 判定。
3. **训练/标定默认拒绝覆盖** `data/` 下活跃权重，必须 `--force`（会先备份 `.bak`）。
4. **验收必须纯物理**：`GRASP_ALLOW_CONSTRAINT=0`，禁止兜底约束把失败救成成功。
5. **权重复用**：分割网络权重宽度从 `state_dict` 自动推断，新增更宽模型不需要改加载代码。
6. **相机与裁剪耦合**：抓取/分割共用 256 裁剪常量，改分辨率会同时影响两个网络。
7. **GUI 在无显示环境不可用**：沙箱用 `DIRECT` 模式逐帧渲染；URDF 的 "No inertial data" 警告无害。
8. **临时产物必须清理**；`data/fail_buffer` 只增历史样本，不要写入验证噪声。

---

## 10. 已知限制（事实，不是待办）

- 全合成数据，存在仿真-真机域差距；无真实相机驱动、无手眼标定代码。
- 银色器械：分割网络不可投产（定位 32mm），镊子检出 80%。
- 无 180° 方向判别，无法区分器械头/柄端，因此质心先验未启用。
- 抓取点是「网络质量图 + 物理标定 + 端部限位」，**不是**按质心算。
- 训练为仿真监督学习，不是 RL/示教。
- 灵巧手结构上不支持：仅两指适配器，`GraspParam` 为 7 维平行夹爪参数。
- Robotiq 140 参数由 URDF 反推，未真机标定；10mm 细件偶发打滑。
- 无真机驱动（RTDE/ROS2）、无边运动规划/避障、无力控闭环。
- 无文本指令解析层，只能通过环境变量/键盘指定目标。

---

## 11. 已记录的待确认问题（暂不提问）

1. 手眼关系：eye-in-hand（相机装腕部）还是 eye-to-hand（固定相机）？
2. “实时手眼标定”指每次启动标定一次，还是运行中持续补偿（需 marker / 视觉伺服）？
3. 灵巧手型号与 SDK？是否已有 URDF、驱动、触觉？
4. 文本指令是键盘输入、语音转文本，还是要 OCR 读取纸面/屏幕文字？
5. 真机 UR5 控制方式：RTDE 直连还是 ROS2/MoveIt？

---

## 12. 建议阅读顺序（给外部模型）

1. `docs/CONFIG.md`（参数全貌）→ 2. `core/config.py` → 3. `core/perception.py`
→ 4. `core/tool_model.py` → 5. `core/seg_net.py` / `core/grasp_net.py`
→ 6. `core/grasp_api.py` / `core/robot.py` → 7. `demo_grasp.py`
→ 8. `scripts/diag_deploy.py` / `scripts/diag_e2e.py`（如何验证）
